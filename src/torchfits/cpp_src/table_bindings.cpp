/**
 * Table read/write/mutation bindings for the _C module.
 */

#include <string>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <list>
#include <mutex>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>
#include <fitsio.h>

#include "native_tensor.h"
#include "native_py.h"
#include "logical_nulls.h"
#include "fits_rw.h"
#include "fits_detail.h"
#include "fits_handle.h"
#include "hardware.h"
#include "nb_ndarray_utils.h"
#include "table_types.h"
#include "table_reader.h"
#include "table_ops.h"

namespace nb = nanobind;
namespace native = torchfits::native;

namespace {

// One spelling per file for the reader cache: './x.fits', 'x.fits', a
// symlink and the absolute path name the same file, and a writer evicts by
// whichever spelling it was given. Readers also open the resolved path:
// CFITSIO resolves a handle's relative name against the *current* directory
// when it checks for an already-open file, so a reader cached as 'x.fits'
// blocked writes to another directory's x.fits after a chdir. Names
// realpath() cannot resolve (extended syntax, URLs) are kept as given.
std::string canonical_reader_path(const std::string& filename) {
    std::string resolved;
    if (torchfits::detail::resolve_existing_local_path(filename, &resolved)) {
        return resolved;
    }
    return filename;
}

struct ReaderCacheKey {
    std::string filename;
    int hdu_num = 0;
    bool operator==(const ReaderCacheKey& o) const {
        return filename == o.filename && hdu_num == o.hdu_num;
    }
};

struct ReaderCacheKeyHash {
    size_t operator()(const ReaderCacheKey& k) const noexcept {
        size_t h = std::hash<std::string>()(k.filename);
        return h ^ ((size_t)k.hdu_num * 0x9e3779b97f4a7c15ULL);
    }
};

// Thread-local LRU of owned TableReader handles. Repeated cold table reads of
// the same (file, hdu) reuse the CFITSIO handle, the ~16 MiB row scratch
// buffer and the pread fd, so steady-state reads stop re-opening the file,
// re-parsing the header and re-faulting ~24 MiB of anonymous memory per call
// (mirrors fitsio's persistent-handle behavior).
//
// Every cache registers in a process-wide registry so writers can evict the
// file's readers from ALL threads: a cached reader holds a CFITSIO handle
// open READONLY, and CFITSIO refuses to reopen a file READWRITE in the same
// process while such a handle is registered (status 104 in fits_already_open).
// Cache entries are only ever inserted/removed by their owning thread, but
// evict() from another thread may destroy an idle cached reader, so map_/lru_
// are mutex-guarded.
// Generation of a path's SharedReadMeta (its uid). The uid is minted anew
// whenever the meta is invalidated (erased and recreated) or its stat check
// rotates it on an out-of-band change, so a cache entry stamped with an older
// generation knows its reader predates the invalidation even when the file's
// stat identity did not change (r8b / R7-CPP2).
uint64_t shared_meta_generation(const std::string& filename) {
    return torchfits::detail::get_shared_meta_for_path(filename)
        ->uid.load(std::memory_order_relaxed);
}

// A TableReader handed out by the cache together with the SharedReadMeta
// generation it was validated against. release() stamps that generation —
// never a fresher one — so an invalidation landing during the read still
// drops the handle at the next acquire.
struct AcquiredReader {
    std::unique_ptr<torchfits::TableReader> reader;
    uint64_t generation = 0;
};

struct ThreadLocalReaderCache {
    struct Entry {
        std::unique_ptr<torchfits::TableReader> reader;
        std::list<ReaderCacheKey>::iterator lru_it;
        uint64_t meta_uid = 0;
    };

    ThreadLocalReaderCache() {
        std::lock_guard<std::mutex> g(g_registry_mu);
        g_registry.push_back(this);
    }

    ~ThreadLocalReaderCache() {
        std::lock_guard<std::mutex> g(g_registry_mu);
        auto it = std::find(g_registry.begin(), g_registry.end(), this);
        if (it != g_registry.end()) {
            g_registry.erase(it);
        }
    }

    std::mutex mu_;
    std::unordered_map<ReaderCacheKey, Entry, ReaderCacheKeyHash> map_;
    std::list<ReaderCacheKey> lru_;
    static constexpr size_t kCapacity = 8;

    AcquiredReader acquire(const ReaderCacheKey& key) {
        const uint64_t generation = shared_meta_generation(key.filename);
        AcquiredReader slot;
        slot.generation = generation;
        std::lock_guard<std::mutex> l(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            return slot;
        }
        const uint64_t entry_generation = it->second.meta_uid;
        // The entry is consumed here and re-added by release(); dropping its
        // LRU node keeps lru_ 1:1 with map_. Splicing it to the back instead
        // left a ghost node per acquire: unbounded list growth, and capacity
        // eviction could then destroy live entries through stale keys.
        lru_.erase(it->second.lru_it);
        auto reader = std::move(it->second.reader);
        map_.erase(it);
        if (generation != entry_generation || !reader->file_unchanged()) {
            // Stale handle: either shared-meta invalidation minted a new
            // generation for this path (the file was rewritten or replaced and
            // the caches were told), or the file was replaced behind the
            // caches' back (e.g. a writer on another thread whose eviction
            // raced this thread's release). The handle, cached offsets and
            // pread fd belong to the previous generation — drop it and let
            // the caller open fresh.
            return slot;
        }
        slot.reader = std::move(reader);
        return slot;
    }

    void release(const ReaderCacheKey& key, AcquiredReader slot) {
        if (!slot.reader) {
            return;
        }
        std::lock_guard<std::mutex> l(mu_);
        if (map_.size() >= kCapacity) {
            const ReaderCacheKey victim = lru_.front();
            lru_.pop_front();
            map_.erase(victim);
        }
        lru_.push_back(key);
        map_[key] = Entry{std::move(slot.reader), std::prev(lru_.end()), slot.generation};
    }

    // Drop any cached reader for `filename` from this cache. A reader is only
    // destroyed here while idle (not acquired), so a concurrent read on the
    // owning thread never touches an evicted reader.
    void evict(const std::string& filename, const std::string& canonical) {
        std::lock_guard<std::mutex> l(mu_);
        for (auto it = map_.begin(); it != map_.end();) {
            if (it->first.filename == filename || it->first.filename == canonical) {
                lru_.erase(it->second.lru_it);
                it = map_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Drop every idle cached reader (and its two descriptors) in this cache.
    void evict_all() {
        std::lock_guard<std::mutex> l(mu_);
        map_.clear();
        lru_.clear();
    }

    static void evict_all_everywhere() {
        std::lock_guard<std::mutex> g(g_registry_mu);
        for (ThreadLocalReaderCache* cache : g_registry) {
            cache->evict_all();
        }
    }

    static void evict_everywhere(const std::string& filename) {
        const std::string canonical = canonical_reader_path(filename);
        std::lock_guard<std::mutex> g(g_registry_mu);
        for (ThreadLocalReaderCache* cache : g_registry) {
            cache->evict(filename, canonical);
        }
    }

private:
    static std::mutex g_registry_mu;
    static std::vector<ThreadLocalReaderCache*> g_registry;
};

std::mutex ThreadLocalReaderCache::g_registry_mu;
std::vector<ThreadLocalReaderCache*> ThreadLocalReaderCache::g_registry;

static thread_local ThreadLocalReaderCache g_reader_cache;

nb::dict tensor_map_to_python(
    const std::vector<std::pair<std::string, native::Tensor>>& result_map
) {
    // Must be called with the GIL held: wraps each C++ tensor as a Python
    // object. The heavy read work itself happens GIL-free in the callers.
    // Input order (file/request column order) is preserved in the dict.
    // A repeated TTYPE keeps the first column: name lookup and row updates
    // use that same first match, so a full read must not surface the later one.
    nb::dict result_dict;
    std::unordered_set<std::string> seen;
    for (auto& [key, tensor] : result_map) {
        if (!seen.insert(key).second) {
            continue;
        }
        result_dict[key.c_str()] = tensor_to_python(tensor);
    }
    return result_dict;
}

const char* tensor_dtype_name(native::ScalarType dtype) {
    switch (dtype) {
        case native::kBool: return "bool";
        case native::kUInt8: return "uint8";
        case native::kInt8: return "int8";
        case native::kInt16: return "int16";
        case native::kInt32: return "int32";
        case native::kInt64: return "int64";
        case native::kFloat16: return "float16";
        case native::kFloat32: return "float32";
        case native::kFloat64: return "float64";
        case native::kBFloat16: return "bfloat16";
        case native::kUInt16: return "uint16";
        case native::kUInt32: return "uint32";
        case native::kUInt64: return "uint64";
        case native::kComplexFloat: return "complex64";
        case native::kComplexDouble: return "complex128";
        default: return nullptr;
    }
}

nb::list tensor_shape_to_python(const native::Tensor& tensor) {
    nb::list shape;
    for (const auto dim : tensor.sizes()) {
        shape.append(static_cast<int64_t>(dim));
    }
    return shape;
}

// ---------------------------------------------------------------------------
// Zero-copy column transport.
//
// The reader decodes a column into a native::Tensor. Arrow callers must consume
// that memory without (a) wrapping it as a Python tensor, which loads the torch
// runtime, or (b) copying it into a Python bytearray. `TensorBuffer` is a
// minimal read-only 1-D buffer exporter; it owns a capsule that holds the
// tensor, so the storage outlives the memoryview and any pa.Buffer that keeps
// the memoryview alive. Nothing here touches torch.
// ---------------------------------------------------------------------------
struct TensorBuffer {
    PyObject_HEAD
    PyObject* owner;  // capsule holding a heap-allocated native::Tensor
    char* data;
    Py_ssize_t len;
    Py_ssize_t shape[1];
    Py_ssize_t strides[1];
};

constexpr const char* kTensorCapsuleName = "torchfits.tensor_storage";

void tensor_buffer_dealloc(PyObject* self) {
    auto* buffer = reinterpret_cast<TensorBuffer*>(self);
    Py_XDECREF(buffer->owner);
    // Stable-ABI spelling of Py_TYPE(self)->tp_free(self). Instances of a heap
    // type own a reference to the type, released last.
    PyTypeObject* type = Py_TYPE(self);
    auto tp_free = reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free));
    tp_free(self);
    Py_DECREF(type);
}

int tensor_buffer_getbuffer(PyObject* self, Py_buffer* view, int flags) {
    auto* buffer = reinterpret_cast<TensorBuffer*>(self);
    if (view == nullptr) {
        PyErr_SetString(PyExc_BufferError, "cannot create a buffer view");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        view->obj = nullptr;
        PyErr_SetString(PyExc_BufferError, "table column buffers are read-only");
        return -1;
    }
    view->obj = self;
    Py_INCREF(self);
    view->buf = buffer->data;
    view->len = buffer->len;
    view->readonly = 1;
    view->itemsize = 1;
    view->format = (flags & PyBUF_FORMAT) ? const_cast<char*>("B") : nullptr;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? buffer->shape : nullptr;
    view->strides = (flags & PyBUF_STRIDES) ? buffer->strides : nullptr;
    view->suboffsets = nullptr;
    view->internal = nullptr;
    return 0;
}

PyType_Slot tensor_buffer_slots[] = {
    {Py_tp_dealloc, reinterpret_cast<void*>(tensor_buffer_dealloc)},
    {Py_bf_getbuffer, reinterpret_cast<void*>(tensor_buffer_getbuffer)},
    {0, nullptr},
};

PyType_Spec tensor_buffer_spec = {
    "torchfits._TensorBuffer",
    sizeof(TensorBuffer),
    0,
    Py_TPFLAGS_DEFAULT,
    tensor_buffer_slots,
};

PyTypeObject* tensor_buffer_type = nullptr;

// Expose a decoded column as a zero-copy read-only memoryview.
nb::object tensor_buffer_to_python(const native::Tensor& tensor) {
    if (!tensor.defined()) {
        throw std::runtime_error("cannot transport an undefined table tensor");
    }
    if (!tensor.device().is_cpu()) {
        throw std::runtime_error("raw table transport requires a CPU tensor");
    }
    const native::Tensor contiguous = tensor.contiguous();
    const size_t nbytes = static_cast<size_t>(contiguous.numel()) *
                          static_cast<size_t>(contiguous.element_size());
    if (nbytes > static_cast<size_t>(std::numeric_limits<Py_ssize_t>::max())) {
        throw std::runtime_error("table column buffer exceeds Python addressable size");
    }

    if (tensor_buffer_type == nullptr) {
        tensor_buffer_type = reinterpret_cast<PyTypeObject*>(
            PyType_FromSpec(&tensor_buffer_spec));
        if (tensor_buffer_type == nullptr) {
            throw nb::python_error();
        }
    }

    auto* holder = new native::Tensor(contiguous);
    PyObject* capsule = PyCapsule_New(
        holder,
        kTensorCapsuleName,
        [](PyObject* cap) {
            delete static_cast<native::Tensor*>(
                PyCapsule_GetPointer(cap, kTensorCapsuleName));
        });
    if (capsule == nullptr) {
        delete holder;
        throw nb::python_error();
    }

    PyObject* buffer = PyType_GenericAlloc(tensor_buffer_type, 0);
    if (buffer == nullptr) {
        Py_DECREF(capsule);
        throw nb::python_error();
    }
    auto* fields = reinterpret_cast<TensorBuffer*>(buffer);
    fields->owner = capsule;  // steals the reference
    // An empty column still needs a non-null buffer pointer for the protocol.
    static char empty_byte = 0;
    fields->data = nbytes == 0
        ? &empty_byte
        : static_cast<char*>(contiguous.data_ptr());
    fields->len = static_cast<Py_ssize_t>(nbytes);
    fields->shape[0] = fields->len;
    fields->strides[0] = 1;

    PyObject* view = PyMemoryView_FromObject(buffer);
    Py_DECREF(buffer);
    if (view == nullptr) {
        throw nb::python_error();
    }
    return nb::steal(view);
}

nb::dict raw_fixed_column_to_python(const native::Tensor& tensor) {
    const char* dtype = tensor_dtype_name(tensor.scalar_type());
    if (dtype == nullptr) {
        throw std::runtime_error("unsupported tensor dtype in raw table transport");
    }
    nb::dict result;
    result["kind"] = "fixed";
    result["dtype"] = dtype;
    result["shape"] = tensor_shape_to_python(tensor);
    result["data"] = tensor_buffer_to_python(tensor);
    return result;
}

nb::dict raw_vla_column_to_python(
    const torchfits::TableReader::ColumnData& col_data
) {
    if (col_data.fixed_data.defined() && col_data.vla_offsets.defined()) {
        const char* dtype_name = tensor_dtype_name(col_data.fixed_data.scalar_type());
        if (dtype_name == nullptr) {
            throw std::runtime_error("unsupported dtype in raw VLA table transport");
        }
        nb::dict result;
        result["kind"] = "vla";
        result["dtype"] = dtype_name;
        nb::list shape;
        shape.append(static_cast<int64_t>(col_data.vla_offsets.size(0) - 1));
        result["shape"] = shape;
        result["data"] = tensor_buffer_to_python(col_data.fixed_data);
        result["offsets"] = tensor_buffer_to_python(col_data.vla_offsets);
        return result;
    }

    // Compatibility fallback for any reader mode that still produces one
    // tensor per VLA row. Normalize it here to the same flat values+offsets
    // representation instead of leaking a list of tensor wrappers to Python.
    if (col_data.vla_data.empty()) {
        throw std::runtime_error("VLA table column has neither flat buffers nor row data");
    }
    const auto dtype = col_data.vla_data.front().scalar_type();
    const char* dtype_name = tensor_dtype_name(dtype);
    if (dtype_name == nullptr) {
        throw std::runtime_error("unsupported dtype in raw VLA table transport");
    }
    size_t total_values = 0;
    for (const auto& row : col_data.vla_data) {
        if (row.scalar_type() != dtype) {
            throw std::runtime_error("inconsistent dtypes in raw VLA table column");
        }
        total_values += static_cast<size_t>(row.numel());
    }
    const size_t value_bytes = total_values *
                               static_cast<size_t>(col_data.vla_data.front().element_size());
    if (value_bytes > static_cast<size_t>(std::numeric_limits<Py_ssize_t>::max())) {
        throw std::runtime_error("VLA table values exceed Python addressable size");
    }

    PyObject* values_owner = PyByteArray_FromStringAndSize(
        nullptr, static_cast<Py_ssize_t>(value_bytes));
    if (!values_owner) {
        throw nb::python_error();
    }
    std::vector<int64_t> offsets;
    offsets.reserve(col_data.vla_data.size() + 1);
    offsets.push_back(0);
    size_t cursor = 0;
    for (const auto& row : col_data.vla_data) {
        const size_t row_bytes = static_cast<size_t>(row.numel()) *
                                 static_cast<size_t>(row.element_size());
        if (row_bytes != 0) {
            std::memcpy(
                static_cast<char*>(PyByteArray_AsString(values_owner)) + cursor,
                row.const_data_ptr(),
                row_bytes);
        }
        cursor += row_bytes;
        offsets.push_back(static_cast<int64_t>(cursor / row.element_size()));
    }

    const size_t offset_bytes = offsets.size() * sizeof(int64_t);
    if (offset_bytes > static_cast<size_t>(std::numeric_limits<Py_ssize_t>::max())) {
        Py_DECREF(values_owner);
        throw std::runtime_error("VLA table offsets exceed Python addressable size");
    }
    PyObject* offsets_owner = PyByteArray_FromStringAndSize(
        reinterpret_cast<const char*>(offsets.data()),
        static_cast<Py_ssize_t>(offset_bytes));
    if (!offsets_owner) {
        Py_DECREF(values_owner);
        throw nb::python_error();
    }
    PyObject* values_view = PyMemoryView_FromObject(values_owner);
    Py_DECREF(values_owner);
    if (!values_view) {
        Py_DECREF(offsets_owner);
        throw nb::python_error();
    }
    // Both branches of this function must return a memoryview: the Python
    // conversion layer unwraps offsets with np.frombuffer and rejects bytes.
    PyObject* offsets_view = PyMemoryView_FromObject(offsets_owner);
    Py_DECREF(offsets_owner);
    if (!offsets_view) {
        Py_DECREF(values_view);
        throw nb::python_error();
    }

    nb::dict result;
    result["kind"] = "vla";
    result["dtype"] = dtype_name;
    nb::list shape;
    shape.append(static_cast<int64_t>(col_data.vla_data.size()));
    result["shape"] = shape;
    result["data"] = nb::steal(values_view);
    result["offsets"] = nb::steal(offsets_view);
    return result;
}

nb::dict table_result_to_raw_python(
    const std::vector<std::pair<std::string, torchfits::TableReader::ColumnData>>& result_map
) {
    nb::dict result;
    // A repeated TTYPE keeps the first column, matching tensor_map_to_python
    // and table_result_to_python: name lookup and row updates both resolve a
    // repeated TTYPE to the first card, so a read must agree with them.
    std::unordered_set<std::string> seen;
    for (const auto& [key, column] : result_map) {
        if (!seen.insert(key).second) {
            continue;
        }
        result[key.c_str()] = column.is_vla
            ? raw_vla_column_to_python(column)
            : raw_fixed_column_to_python(column.fixed_data);
    }
    return result;
}

nb::dict tensor_map_to_raw_python(
    const std::vector<std::pair<std::string, native::Tensor>>& result_map
) {
    nb::dict result;
    // First TTYPE wins here too; see table_result_to_raw_python.
    std::unordered_set<std::string> seen;
    for (const auto& [key, tensor] : result_map) {
        if (!seen.insert(key).second) {
            continue;
        }
        result[key.c_str()] = raw_fixed_column_to_python(tensor);
    }
    return result;
}

// A VLA column as a list of torch row views of `values` (row i is
// values[offsets[i]:offsets[i + 1]]).
nb::list vla_rows_to_python(const native::Tensor& values, const native::Tensor& offsets) {
    const int64_t* op = offsets.data_ptr<int64_t>();
    const long n = static_cast<long>(offsets.size(0)) - 1;
    if (n <= 0) {
        return nb::list();
    }
    // Row i of `values` starts at op[i] - op[0] (a window's offsets start at 0).
    PyObject* sizes = PyList_New(static_cast<Py_ssize_t>(n));
    if (sizes == nullptr) {
        throw nb::python_error();
    }
    for (long i = 0; i < n; ++i) {
        PyObject* item = PyLong_FromLongLong(static_cast<long long>(op[i + 1] - op[i]));
        if (item == nullptr) {
            Py_DECREF(sizes);
            throw nb::python_error();
        }
        PyList_SetItem(sizes, static_cast<Py_ssize_t>(i), item);  // steals item
    }
    nb::object size_list = nb::steal(sizes);
    nb::object flat = tensor_to_python(values.slice(0, op[0], op[n]));
    nb::object parts = flat.attr("split")(size_list);
    PyObject* rows = PySequence_List(parts.ptr());
    if (rows == nullptr) {
        throw nb::python_error();
    }
    return nb::steal<nb::list>(rows);
}

nb::dict table_result_to_python(
    const std::vector<std::pair<std::string, torchfits::TableReader::ColumnData>>& result_map,
    bool as_numpy
) {
    nb::dict result_dict;
    std::unordered_set<std::string> seen;
    for (auto& [key, col_data] : result_map) {
        if (!seen.insert(key).second) {
            continue;
        }
        if (col_data.is_vla) {
            if (col_data.vla_offsets.defined() && col_data.fixed_data.defined()) {
                if (as_numpy) {
                    result_dict[key.c_str()] = nb::make_tuple(
                        tensor_to_numpy_object(col_data.fixed_data),
                        tensor_to_numpy_object(col_data.vla_offsets)
                    );
                    continue;
                }
                // One flat buffer → list of row views: the values cross to
                // torch once and torch splits them (one storage shared by
                // every row view, no per-row DLPack export).
                result_dict[key.c_str()] = vla_rows_to_python(
                    col_data.fixed_data, col_data.vla_offsets);
                continue;
            }
            nb::list vla_list;
            for (const auto& tensor : col_data.vla_data) {
                vla_list.append(as_numpy ? tensor_to_numpy_object(tensor) : tensor_to_python(tensor));
            }
            result_dict[key.c_str()] = vla_list;
        } else {
            result_dict[key.c_str()] = as_numpy ? tensor_to_numpy_object(col_data.fixed_data)
                                                : tensor_to_python(col_data.fixed_data);
        }
    }
    return result_dict;
}

using TableColumns =
    std::vector<std::pair<std::string, torchfits::TableReader::ColumnData>>;

// Name stamped on the open_fits_mmap_reader capsule; any other capsule must be
// refused before its pointer is cast to TableReader*.
constexpr const char* kTableReaderCapsuleName = "torchfits.TableReader";

torchfits::TableReader* table_reader_from_capsule(const nb::capsule& cap) {
    if (!PyCapsule_IsValid(cap.ptr(), kTableReaderCapsuleName)) {
        throw nb::type_error(
            "reader must be a capsule returned by open_fits_mmap_reader");
    }
    return static_cast<torchfits::TableReader*>(cap.data());
}

// Parse the (column, op, literal) triples of a native filtered read. Literal
// contract: float/int only (no bool, no string); the Python planner keeps
// every other predicate on the Arrow evaluator.
std::vector<torchfits::TableFilter> parse_table_filters(const nb::list& filters_py) {
    std::vector<torchfits::TableFilter> filters;
    for (auto handle : filters_py) {
        nb::tuple item = nb::cast<nb::tuple>(handle);
        if (item.size() != 3) throw std::runtime_error("Filter must be (col, op, val)");

        torchfits::TableFilter f;
        f.col_name = nb::cast<std::string>(item[0]);
        std::string op = nb::cast<std::string>(item[1]);

        if (op == "==" || op == "eq") f.op = torchfits::FilterOp::EQ;
        else if (op == "!=" || op == "ne") f.op = torchfits::FilterOp::NE;
        else if (op == ">" || op == "gt") f.op = torchfits::FilterOp::GT;
        else if (op == "<" || op == "lt") f.op = torchfits::FilterOp::LT;
        else if (op == ">=" || op == "ge") f.op = torchfits::FilterOp::GE;
        else if (op == "<=" || op == "le") f.op = torchfits::FilterOp::LE;
        else throw std::runtime_error("Unknown operator: " + op);

        // Literal contract: float/int. Python bool is an int subclass but
        // is not a filter value, and older NumPy releases give np.bool_ an
        // __index__ (NumPy 2 does not), so bool is rejected by type name.
        // NumPy integer scalars convert through __index__, so this branch
        // can never truncate a float.
        nb::handle val = item[2];
        const std::string type_name = torchfits::internal::python_type_name(val);
        if (nb::isinstance<bool>(val) ||
            type_name == "numpy.bool" ||
            type_name == "numpy.bool_") {
            throw std::runtime_error("Unsupported filter value type (only float/int)");
        }
        if (PyIndex_Check(val.ptr())) {
            // __index__ is a type-level slot, so a 0-d array also lands
            // here. Only an int64-convertible value is an integer literal;
            // anything else (out of range, array) is rejected below.
            if (nb::try_cast<int64_t>(val, f.val_i)) {
                f.val_d = (double)f.val_i;
            } else if (nb::try_cast<uint64_t>(val, f.val_u)) {
                // [2^63, 2^64): exact for uint64 columns, a constant
                // predicate for every other integer column.
                f.has_u64 = true;
                f.out_of_int64 = 1;
                f.val_i = std::numeric_limits<int64_t>::max();
                f.val_d = (double)f.val_u;
            } else {
                throw std::runtime_error(
                    "Unsupported filter value type (only float/int)");
            }
            f.type_idx = 1;
        } else {
            // NumPy floating scalars are not Python float subclasses
            // (except float64), so isinstance<float> misses float32/16.
            const bool numpy_float =
                type_name == "numpy.float16" ||
                type_name == "numpy.float32" ||
                type_name == "numpy.float64" ||
                type_name == "numpy.longdouble";
            // PyFloat_Check, not nb::isinstance<float>: nanobind tests
            // convertibility to C++ float (32-bit) losslessly, so a Python
            // float such as 0.2 failed it and never reached the scan.
            if (!PyFloat_Check(val.ptr()) && !numpy_float) {
                throw std::runtime_error(
                    "Unsupported filter value type (only float/int)");
            }
            f.val_d = nb::cast<double>(val);
            if (!std::isfinite(f.val_d)) {
                throw std::runtime_error("Filter float literal must be finite");
            }
            // The integer scan branch compares against this proxy; C++
            // float-to-int conversion is undefined outside int64, so clamp.
            // Outside int64 the proxy is wrong by design; out_of_int64
            // (and val_u for [2^63, 2^64)) tells the scan the real bound.
            constexpr double two63 = 9223372036854775808.0;
            if (f.val_d >= two63) {
                f.val_i = std::numeric_limits<int64_t>::max();
                f.out_of_int64 = 1;
                if (f.val_d < 2.0 * two63) {
                    f.has_u64 = true;
                    f.val_u = static_cast<uint64_t>(f.val_d);
                }
            } else if (f.val_d < -two63) {
                f.val_i = std::numeric_limits<int64_t>::min();
                f.out_of_int64 = -1;
            } else {
                f.val_i = (int64_t)f.val_d;
            }
            f.type_idx = 0;
        }
        filters.push_back(f);
    }

    return filters;
}

// Shared by both filtered bindings: one windowed native predicate scan +
// gather on a cached reader (the GIL must already be released). A windowed
// scan calls this once per window, so reusing the open reader keeps it from
// re-opening the file and re-parsing the header per chunk.
std::vector<std::pair<std::string, native::Tensor>> read_filtered_columns(
    const std::string& filename, int hdu_num,
    const std::vector<std::string>& column_names,
    const std::vector<torchfits::TableFilter>& filters,
    long start_row, long num_rows) {
    ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
    AcquiredReader handle = g_reader_cache.acquire(key);
    if (!handle.reader) {
        handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
    }
    std::vector<std::pair<std::string, native::Tensor>> result;
    try {
        result = handle.reader->read_columns_mmap_filtered(
            column_names, filters, start_row, num_rows);
    } catch (...) {
        // An unsupported request (scaled column, compressed file) leaves the
        // reader intact; keep it cached for the fallback read that follows.
        g_reader_cache.release(key, std::move(handle));
        throw;
    }
    g_reader_cache.release(key, std::move(handle));
    return result;
}

} // anonymous namespace

namespace torchfits {

void evict_cached_reader(const std::string& filename) {
    ThreadLocalReaderCache::evict_everywhere(filename);
}

void evict_all_cached_readers() {
    ThreadLocalReaderCache::evict_all_everywhere();
}

}  // namespace torchfits

// Forward declare invalidation (defined in fits_bindings.cpp).
namespace torchfits {
void invalidate_shared_meta(const std::string& filepath);
}

namespace {

// Drops a path's native caches before a write and again once it is done. The
// mutation writers run their IO without the GIL, so another thread can read
// the path meanwhile and re-cache its old metadata under the old stat
// identity, which the validation window would keep serving.
struct InvalidateAround {
    const std::string& path;
    explicit InvalidateAround(const std::string& p) : path(p) { drop(); }
    ~InvalidateAround() {
        try {
            drop();
        } catch (...) {
        }
    }
    void drop() const {
        torchfits::invalidate_shared_meta(path);
        torchfits::evict_cached_reader(path);
    }
};

// Identity check for the data fd of a TableReader borrowing file's handle
// (TableReader::open_data_fd): the descriptor must be the file it opened.
torchfits::TableReader::FileIdentityCheck same_file_as(const torchfits::FITSFile* file) {
    return [file](const struct stat& st) { return file->names_open_file(st); };
}

// One read through a TableReader on a Python FITSFile's handle, under the
// handle's I/O lock and replaced-file check (with_locked_fptr_from_python_object).
template <class F>
void with_handle_table_reader(nb::object file_obj, int hdu_num, F&& fn) {
    const torchfits::FITSFile* file = &nb::cast<torchfits::FITSFile&>(file_obj);
    torchfits::with_locked_fptr_from_python_object(file_obj, [&](fitsfile* fptr) {
        torchfits::TableReader reader(fptr, hdu_num, same_file_as(file));
        fn(reader);
    });
}

}  // namespace

void bind_table(nb::module_& m) {
    nb::exception<torchfits::TableReaderUnsupported>(
        m, "TableReaderUnsupportedError", PyExc_RuntimeError);
    nb::class_<torchfits::TableReader>(m, "TableReader")
        .def("__init__", [](torchfits::TableReader* self, const std::string& filename, int hdu_num) {
            new (self) torchfits::TableReader(filename, hdu_num);
        }, nb::arg("filename"), nb::arg("hdu_num") = 1)
        .def("__init__", [](torchfits::TableReader* self, nb::object file_obj, int hdu_num) {
            // The reader borrows the handle's fitsfile*, whose single CFITSIO
            // cursor every other borrower also drives, and pins one data fd
            // (vetted against the handle's open identity) for its raw reads.
            // Construction and every read run under the handle's I/O lock and
            // are refused once the path names a different file -- the guard
            // with_locked_fptr_from_python_object applies to the *_from_handle
            // bindings. The pinned fd already keeps raw reads on the handle's
            // file across an atomic replace; the refusal also covers a rewrite
            // in place, which changes the bytes behind both. keep_alive<1, 2> keeps the FITSFile (and
            // so its lock) alive as long as the reader; the lock does not need
            // the handle open, so a reader that outlives close() still works.
            torchfits::FITSFile* file = &nb::cast<torchfits::FITSFile&>(file_obj);
            auto owner = torchfits::share_fptr_from_python_object(file_obj);
            torchfits::TableReader::IoGuard guard =
                [file](const std::function<void()>& fn) {
                    file->with_io_lock([&] {
                        static const char* kReplaced =
                            "FITS file was replaced on disk after this handle was "
                            "opened; reopen it to read the current file";
                        if (!file->path_names_open_file()) {
                            throw std::runtime_error(kReplaced);
                        }
                        fn();
                        if (!file->path_names_open_file()) {
                            throw std::runtime_error(kReplaced);
                        }
                    });
                };
            {
                nb::gil_scoped_release release;
                guard([&] {
                    new (self) torchfits::TableReader(owner.get(), hdu_num, same_file_as(file));
                });
            }
            // Keep the fitsfile open for this reader even if the FITSFile is
            // closed first.
            self->hold_fptr_owner(std::move(owner));
            self->set_io_guard(std::move(guard));
        }, nb::arg("file_obj"), nb::arg("hdu_num") = 1, nb::keep_alive<1, 2>())
        .def_prop_ro("num_rows", &torchfits::TableReader::get_num_rows)
        .def("read_rows", [](torchfits::TableReader& self,
                             const std::vector<std::string>& column_names,
                             long start_row, long num_rows) -> nb::object {
            TableColumns result_map;
            {
                nb::gil_scoped_release release;
                self.run_io([&] {
                    result_map = self.read_columns(column_names, start_row, num_rows, true);
                });
            }
            return table_result_to_python(result_map, false);
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1)
        .def("read_rows_numpy", [](torchfits::TableReader& self,
                                   const std::vector<std::string>& column_names,
                                   long start_row, long num_rows) -> nb::object {
            TableColumns result_map;
            {
                nb::gil_scoped_release release;
                self.run_io([&] {
                    result_map = self.read_columns(column_names, start_row, num_rows, true);
                });
            }
            return table_result_to_python(result_map, true);
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1)
        .def("read_rows_raw", [](torchfits::TableReader& self,
                                 const std::vector<std::string>& column_names,
                                 long start_row, long num_rows) -> nb::dict {
            TableColumns result_map;
            {
                nb::gil_scoped_release release;
                self.run_io([&] {
                    result_map = self.read_columns(column_names, start_row, num_rows, true);
                });
            }
            return table_result_to_raw_python(result_map);
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1)
        .def_prop_ro("num_cols", &torchfits::TableReader::get_num_cols);

    m.def("evict_cached_reader", &torchfits::evict_cached_reader, nb::arg("path"));

    // logical_nulls: {column: bool null mask} for boolean columns holding FITS
    // logical nulls (the column itself holds False there); every table writer
    // below takes it.
    m.def("write_fits_table", [](const std::string& filename, nb::dict tensor_dict, nb::dict header, bool overwrite,
                                 nb::object schema, const std::string& table_type, nb::object cards,
                                 bool checksum, nb::object logical_nulls) {
        // Converts the payload with the GIL, writes the file without it.
        InvalidateAround invalidate_around(filename);
        write_fits_table(filename.c_str(), torchfits::fold_logical_nulls(tensor_dict, logical_nulls),
                         header, overwrite, schema, table_type, cards, checksum);
    }, nb::arg("filename"), nb::arg("tensor_dict"), nb::arg("header"), nb::arg("overwrite"),
       nb::arg("schema") = nb::none(), nb::arg("table_type") = "binary",
       nb::arg("cards") = nb::none(), nb::arg("checksum") = false,
       nb::arg("logical_nulls") = nb::none());

    // append/insert/update: False (file untouched) when the payload needs the
    // table's 'P' descriptors widened to 'Q' and widen_in_place is False; the
    // Python mutators then redo the call on a temp copy and publish it.
    m.def("append_fits_table_rows", [](const std::string& filename, int hdu_num, nb::dict tensor_dict,
                                       bool widen_in_place, nb::object logical_nulls,
                                       const std::vector<std::string>& stored_columns) {
        // The payload is converted with the GIL; the IO runs without it.
        InvalidateAround invalidate_around(filename);
        return append_rows(filename.c_str(), hdu_num,
                           torchfits::fold_logical_nulls(tensor_dict, logical_nulls),
                           widen_in_place, stored_columns);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("tensor_dict"),
       nb::arg("widen_in_place") = true, nb::arg("logical_nulls") = nb::none(),
       nb::arg("stored_columns") = std::vector<std::string>());

    // Incremental writer behind torchfits.table.writer(): one open handle per
    // stream, so a batch costs its column writes rather than an open/close.
    struct StreamWriterBusy {
        TableStreamWriter& writer;
        explicit StreamWriterBusy(TableStreamWriter& w) : writer(w) {
            if (writer.closed()) {
                throw std::runtime_error("TableStreamWriter is closed");
            }
            if (writer.busy()) {
                throw std::runtime_error("TableStreamWriter is in use by another thread");
            }
            writer.set_busy(true);
        }
        ~StreamWriterBusy() { writer.set_busy(false); }
    };
    nb::class_<TableStreamWriter>(m, "TableStreamWriter")
        .def("__init__", [](TableStreamWriter* self, const std::string& filename, int hdu_num) {
            torchfits::invalidate_shared_meta(filename);
            torchfits::evict_cached_reader(filename);
            nb::gil_scoped_release release;
            new (self) TableStreamWriter(filename, hdu_num);
        }, nb::arg("filename"), nb::arg("hdu_num") = 1)
        .def("write_rows", [](TableStreamWriter& self, nb::dict tensor_dict,
                              nb::object logical_nulls) {
            self.write_rows(torchfits::fold_logical_nulls(tensor_dict, logical_nulls));
        }, nb::arg("tensor_dict"), nb::arg("logical_nulls") = nb::none())
        .def("write_raw_rows", [](TableStreamWriter& self, nb::object rows_obj) {
            StreamWriterBusy busy(self);
            // Read-only input is fine (np.frombuffer views); taking an object
            // keeps the generated stub a plain annotation.
            nb::ndarray<nb::ro> rows = nb::cast<nb::ndarray<nb::ro>>(rows_obj);
            const nb::dlpack::dtype dt = rows.dtype();
            const bool c_contig = rows.ndim() == 2 &&
                (rows.shape(0) <= 1 || rows.stride(0) == static_cast<int64_t>(rows.shape(1))) &&
                (rows.shape(1) <= 1 || rows.stride(1) == 1);
            if (rows.device_type() != nb::device::cpu::value || !c_contig ||
                dt.code != (uint8_t)nb::dlpack::dtype_code::UInt || dt.bits != 8) {
                throw std::invalid_argument(
                    "write_raw_rows expects a C-contiguous 2-D uint8 CPU array");
            }
            if (rows.shape(0) > 0 && static_cast<long>(rows.shape(1)) != self.row_bytes()) {
                throw std::invalid_argument(
                    "write_raw_rows: rows are " + std::to_string(rows.shape(1)) +
                    " bytes wide, the table's are " + std::to_string(self.row_bytes()));
            }
            const uint8_t* data = static_cast<const uint8_t*>(rows.data());
            const long nrows = static_cast<long>(rows.shape(0));
            nb::gil_scoped_release release;
            self.write_raw_rows(data, nrows);
        }, nb::arg("rows"))
        .def("close", [](TableStreamWriter& self) {
            if (self.closed()) {
                return;
            }
            // The close writes NAXIS2 (and flushes the rows): a read during
            // the stream cached the old row count, which the stat validation
            // window would keep serving after close returned.
            InvalidateAround invalidate_around(self.filename());
            {
                StreamWriterBusy busy(self);
                nb::gil_scoped_release release;
                self.close();
            }
        })
        .def_prop_ro("num_rows", &TableStreamWriter::num_rows)
        .def_prop_ro("row_bytes", &TableStreamWriter::row_bytes)
        .def_prop_ro("closed", &TableStreamWriter::closed);

    m.def("insert_fits_table_rows", [](const std::string& filename, int hdu_num, nb::dict tensor_dict,
                                       long start_row, bool widen_in_place, nb::object logical_nulls,
                                       const std::vector<std::string>& stored_columns) {
        InvalidateAround invalidate_around(filename);
        return insert_rows(filename.c_str(), hdu_num,
                           torchfits::fold_logical_nulls(tensor_dict, logical_nulls), start_row,
                           widen_in_place, stored_columns);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("tensor_dict"), nb::arg("start_row"),
       nb::arg("widen_in_place") = true, nb::arg("logical_nulls") = nb::none(),
       nb::arg("stored_columns") = std::vector<std::string>());

    m.def("update_fits_table_rows", [](const std::string& filename, int hdu_num, nb::dict tensor_dict,
                                       long start_row, long num_rows, bool widen_in_place,
                                       nb::object logical_nulls,
                                       const std::vector<std::string>& stored_columns) {
        InvalidateAround invalidate_around(filename);
        return update_rows(filename.c_str(), hdu_num,
                           torchfits::fold_logical_nulls(tensor_dict, logical_nulls), start_row,
                           num_rows, widen_in_place, stored_columns);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("tensor_dict"), nb::arg("start_row"),
       nb::arg("num_rows"), nb::arg("widen_in_place") = true, nb::arg("logical_nulls") = nb::none(),
       nb::arg("stored_columns") = std::vector<std::string>());

    m.def("update_fits_table_rows_mmap", [](const std::string& filename, int hdu_num, nb::dict tensor_dict,
                                            long start_row, long num_rows, nb::object logical_nulls) {
        torchfits::invalidate_shared_meta(filename);
        torchfits::evict_cached_reader(filename);
        update_rows_mmap(filename.c_str(), hdu_num,
                         torchfits::fold_logical_nulls(tensor_dict, logical_nulls), start_row,
                         num_rows);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("tensor_dict"), nb::arg("start_row"),
       nb::arg("num_rows"), nb::arg("logical_nulls") = nb::none());

    m.def("rename_fits_table_columns", [](const std::string& filename, int hdu_num, nb::dict mapping) {
        std::vector<std::pair<std::string, std::string>> renames;
        renames.reserve(mapping.size());
        for (auto item : mapping) {
            renames.emplace_back(nb::cast<std::string>(item.first),
                                 nb::cast<std::string>(item.second));
        }
        nb::gil_scoped_release release;
        InvalidateAround invalidate_around(filename);
        rename_columns(filename.c_str(), hdu_num, renames);
    });

    m.def("drop_fits_table_columns", [](const std::string& filename, int hdu_num, nb::list columns) {
        std::vector<std::string> names;
        names.reserve(columns.size());
        for (auto name : columns) {
            names.push_back(nb::cast<std::string>(name));
        }
        // CFITSIO rewrites every row per dropped column: no GIL for that.
        nb::gil_scoped_release release;
        InvalidateAround invalidate_around(filename);
        drop_columns(filename.c_str(), hdu_num, names);
    });

    m.def("delete_fits_table_rows", [](const std::string& filename, int hdu_num, long start_row,
                                       long num_rows) {
        // Takes no Python input, so the whole rewrite (CFITSIO shifts every
        // row after the deleted range) runs without the GIL. Other threads can
        // then read the path while it is rewritten and re-cache its old row
        // count under the old stat identity, which the validation window would
        // keep serving: invalidate again once the write is done.
        nb::gil_scoped_release release;
        InvalidateAround invalidate_around(filename);
        delete_rows(filename.c_str(), hdu_num, start_row, num_rows);
    });

    m.def("read_fits_table", [](const std::string& filename, int hdu_num) -> nb::object {
        nb::gil_scoped_release release;
        torchfits::TableReader reader(filename, hdu_num);
        auto result_map = reader.read_columns({}, 1, -1, true);
        nb::gil_scoped_acquire acquire;
        // table_result_to_python handles both flat (values+offsets) and
        // per-row VLA layouts; reading vla_data here unconditionally
        // returned [] for flat results.
        return table_result_to_python(result_map, false);
    });

    // The *_from_handle readers drive the caller's shared FITSFile handle, so
    // they run under its I/O lock (with_locked_fptr_from_python_object): two
    // threads reading different HDUs through one handle would otherwise move
    // its single CFITSIO cursor under each other.
    m.def("read_fits_table_from_handle", [](nb::object file_obj, int hdu_num) -> nb::object {
        TableColumns result_map;
        with_handle_table_reader(file_obj, hdu_num, [&](torchfits::TableReader& reader) {
            result_map = reader.read_columns({}, 1, -1, true);
        });
        return table_result_to_python(result_map, false);
    });

    m.def("read_fits_table_rows_from_handle", [](nb::object file_obj, int hdu_num,
                                                 const std::vector<std::string>& column_names,
                                                 long start_row, long num_rows) -> nb::object {
        TableColumns result_map;
        with_handle_table_reader(file_obj, hdu_num, [&](torchfits::TableReader& reader) {
            result_map = reader.read_columns(column_names, start_row, num_rows, true);
        });
        return table_result_to_python(result_map, false);
    }, nb::arg("file"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    m.def("read_fits_table_rows_raw_from_handle", [](nb::object file_obj, int hdu_num,
                                                     const std::vector<std::string>& column_names,
                                                     long start_row, long num_rows) -> nb::dict {
        TableColumns result_map;
        with_handle_table_reader(file_obj, hdu_num, [&](torchfits::TableReader& reader) {
            result_map = reader.read_columns(column_names, start_row, num_rows, true);
        });
        return table_result_to_raw_python(result_map);
    }, nb::arg("file"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    m.def("read_fits_table_raw", [](const std::string& filename, int hdu_num, const std::vector<std::string>& column_names, bool mmap) -> nb::dict {
        nb::gil_scoped_release release;
        ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
        AcquiredReader handle = g_reader_cache.acquire(key);
        if (!handle.reader) {
            handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
        }
        if (mmap) {
            auto result = handle.reader->read_columns_mmap(column_names);
            nb::gil_scoped_acquire acquire;
            nb::dict out = tensor_map_to_raw_python(result);
            g_reader_cache.release(key, std::move(handle));
            return out;
        }
        auto result = handle.reader->read_columns(column_names, 1, -1, true);
        g_reader_cache.release(key, std::move(handle));
        nb::gil_scoped_acquire acquire;
        return table_result_to_raw_python(result);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(), nb::arg("mmap") = false);

    m.def("read_fits_table", [](const std::string& filename, int hdu_num, const std::vector<std::string>& column_names, bool mmap) -> nb::object {
        nb::gil_scoped_release release;
        ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
        AcquiredReader handle = g_reader_cache.acquire(key);
        if (!handle.reader) {
            handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
        }
        if (mmap) {
            auto result = handle.reader->read_columns_mmap(column_names);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            return tensor_map_to_python(result);
        } else {
            auto result_map = handle.reader->read_columns(column_names, 1, -1, true);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            nb::object out = nb::object(table_result_to_python(result_map, false));
            return out;
        }
    }, nb::arg("filename"), nb::arg("hdu_num") = 1, nb::arg("column_names") = std::vector<std::string>(), nb::arg("mmap") = false);

    m.def("read_fits_table_rows", [](const std::string& filename, int hdu_num,
                                     const std::vector<std::string>& column_names,
                                     long start_row, long num_rows, bool mmap) -> nb::object {
        nb::gil_scoped_release release;
        ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
        AcquiredReader handle = g_reader_cache.acquire(key);
        if (!handle.reader) {
            handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
        }
        if (mmap) {
            auto result = handle.reader->read_columns_mmap(column_names, start_row, num_rows);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            return tensor_map_to_python(result);
        } else {
            auto result_map = handle.reader->read_columns(column_names, start_row, num_rows, true);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            nb::object out = table_result_to_python(result_map, false);
            return out;
        }
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_rows_raw", [](const std::string& filename, int hdu_num,
                                         const std::vector<std::string>& column_names,
                                         long start_row, long num_rows, bool mmap) -> nb::dict {
        nb::gil_scoped_release release;
        ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
        AcquiredReader handle = g_reader_cache.acquire(key);
        if (!handle.reader) {
            handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
        }
        if (mmap) {
            auto result = handle.reader->read_columns_mmap(column_names, start_row, num_rows);
            nb::gil_scoped_acquire acquire;
            nb::dict out = tensor_map_to_raw_python(result);
            g_reader_cache.release(key, std::move(handle));
            return out;
        }
        auto result = handle.reader->read_columns(column_names, start_row, num_rows, true);
        g_reader_cache.release(key, std::move(handle));
        nb::gil_scoped_acquire acquire;
        return table_result_to_raw_python(result);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_rows_numpy_from_handle", [](nb::object file_obj, int hdu_num,
                                                       const std::vector<std::string>& column_names,
                                                       long start_row, long num_rows) -> nb::object {
        TableColumns result_map;
        with_handle_table_reader(file_obj, hdu_num, [&](torchfits::TableReader& reader) {
            result_map = reader.read_columns(column_names, start_row, num_rows, true);
        });
        return table_result_to_python(result_map, true);
    }, nb::arg("file"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    m.def("read_fits_table_rows_numpy", [](const std::string& filename, int hdu_num,
                                           const std::vector<std::string>& column_names,
                                           long start_row, long num_rows, bool mmap) -> nb::object {
        nb::gil_scoped_release release;
        ReaderCacheKey key{canonical_reader_path(filename), hdu_num};
        AcquiredReader handle = g_reader_cache.acquire(key);
        if (!handle.reader) {
            handle.reader = std::make_unique<torchfits::TableReader>(key.filename, hdu_num);
        }
        if (mmap) {
            auto result_map = handle.reader->read_columns_mmap(column_names, start_row, num_rows);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            nb::dict mapped = tensor_map_to_python(result_map);
            nb::dict numpy_result;
            for (auto item : mapped) {
                nb::handle key_h = item.first;
                nb::handle value = item.second;
                if (PyObject_HasAttrString(value.ptr(), "numpy")) {
                    PyObject* np_obj = PyObject_CallMethod(value.ptr(), "numpy", nullptr);
                    if (!np_obj) {
                        throw nb::python_error();
                    }
                    numpy_result[key_h] = nb::steal(np_obj);
                } else {
                    numpy_result[key_h] = nb::borrow(value);
                }
            }
            return nb::object(numpy_result);
        } else {
            auto result_map = handle.reader->read_columns(column_names, start_row, num_rows, true);
            g_reader_cache.release(key, std::move(handle));
            nb::gil_scoped_acquire acquire;
            nb::object out = table_result_to_python(result_map, true);
            return out;
        }
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("open_fits_mmap_reader", [](const std::string& path, int hdu_num) -> nb::capsule {
        // Persistent TableReader for batch mmap scans: opens + parses the
        // header once; each read_rows call maps/unmaps per batch but never
        // re-opens the file.
        torchfits::TableReader* reader = nullptr;
        {
            // Opening inflates a .gz file / fetches a URL: no GIL needed.
            nb::gil_scoped_release release;
            reader = new torchfits::TableReader(path, hdu_num);
        }
        return nb::capsule(reader, kTableReaderCapsuleName, [](void* p) noexcept {
            delete static_cast<torchfits::TableReader*>(p);
        });
    }, nb::arg("path"), nb::arg("hdu_num") = 1);

    m.def("read_fits_table_rows_mmap_from_reader", [](nb::capsule reader_cap,
                                                      const std::vector<std::string>& column_names,
                                                      long start_row, long num_rows) -> nb::object {
        auto* reader = table_reader_from_capsule(reader_cap);
        nb::gil_scoped_release release;
        // A persistent capsule reader can be shared across threads (e.g.
        // DataLoader workers); serialize access to its CFITSIO cursor.
        std::lock_guard<std::mutex> io_lock(reader->io_mutex_);
        auto result = reader->read_columns_mmap(column_names, start_row, num_rows);
        nb::gil_scoped_acquire acquire;
        return tensor_map_to_python(result);
    }, nb::arg("reader"), nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    m.def("read_fits_table_rows_mmap_from_reader_raw", [](nb::capsule reader_cap,
                                                          const std::vector<std::string>& column_names,
                                                          long start_row, long num_rows) -> nb::dict {
        auto* reader = table_reader_from_capsule(reader_cap);
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> io_lock(reader->io_mutex_);
        auto result = reader->read_columns_mmap(column_names, start_row, num_rows);
        nb::gil_scoped_acquire acquire;
        return tensor_map_to_raw_python(result);
    }, nb::arg("reader"), nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    m.def("read_fits_table_filtered", [](const std::string& filename, int hdu_num,
                                         const std::vector<std::string>& column_names,
                                         nb::list filters_py, long start_row,
                                         long num_rows) -> nb::object {
        auto filters = parse_table_filters(filters_py);
        nb::gil_scoped_release release;
        auto result_map = read_filtered_columns(
            filename, hdu_num, column_names, filters, start_row, num_rows);
        nb::gil_scoped_acquire acquire;

        nb::dict result;
        for (auto& [key, val] : result_map) {
             result[key.c_str()] = tensor_to_python(val);
        }
        return result;
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("filters"), nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    // Torch-free twin of read_fits_table_filtered: the same windowed native
    // predicate scan, returned as raw NumPy/Arrow-ready buffers
    // (tensor_map_to_raw_python), so an Arrow where= read never loads torch.
    m.def("read_fits_table_filtered_raw", [](const std::string& filename, int hdu_num,
                                             const std::vector<std::string>& column_names,
                                             nb::list filters_py, long start_row,
                                             long num_rows) -> nb::dict {
        auto filters = parse_table_filters(filters_py);
        nb::gil_scoped_release release;
        auto result_map = read_filtered_columns(
            filename, hdu_num, column_names, filters, start_row, num_rows);
        nb::gil_scoped_acquire acquire;
        return tensor_map_to_raw_python(result_map);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("filters"), nb::arg("start_row") = 1, nb::arg("num_rows") = -1);
}
