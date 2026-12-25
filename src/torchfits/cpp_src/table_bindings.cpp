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
#include <memory>
#include <mutex>
#include <optional>
#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <pthread.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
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

// The absolute path of a file on disk, which is the same for all its names. A reader has to keep that one, because the
// current directory can change.
std::string absolute_name(const std::string& filename) {
    std::string file;
    const std::string name = filename.substr(torchfits::open_prefix_length(filename));
    return torchfits::detail::resolve_existing_local_path(name, &file) ? file : filename;
}

using ReaderPtr = std::unique_ptr<torchfits::TableReader>;

// The readers that nobody uses now, for the next read from the same table: to open a file and to understand a header
// with many columns takes longer than to read a few rows. A write lets those of its file go.
//
// Readers are opened and closed without the lock. The child of a process that forks can go on with them, because
// nobody was reading from them, and rawlight does not use the position of a descriptor.
class IdleReaders {
public:
    IdleReaders();

    // One that is as good as a new one, or null.
    ReaderPtr take(const std::string& filename, int hdu) {
        std::list<Idle> taken;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto is_wanted = [&](const Idle& idle) { return idle.hdu == hdu && idle.filename == filename; };
            const auto found = std::find_if(idle_.begin(), idle_.end(), is_wanted);
            if (found == idle_.end()) return nullptr;
            taken.splice(taken.end(), idle_, found);
        }
        return taken.front().reader->is_current() ? std::move(taken.front().reader) : nullptr;
    }

    void put(const std::string& filename, int hdu, ReaderPtr reader) {
        std::list<Idle> gone;
        gone.push_back({filename, hdu, std::move(reader)});
        std::lock_guard<std::mutex> lock(mutex_);
        idle_.splice(idle_.end(), gone, gone.begin());
        if (idle_.size() > kMost) gone.splice(gone.end(), idle_, idle_.begin());
    }

    // Without a name, all of them.
    void forget(const std::optional<std::string>& filename = std::nullopt) {
        std::list<Idle> gone;
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto next = idle_.begin(); next != idle_.end();) {
            const auto idle = next++;
            if (!filename || idle->filename == *filename) gone.splice(gone.end(), idle_, idle);
        }
    }

private:
    struct Idle {
        std::string filename;
        int hdu;
        ReaderPtr reader;
    };
    // Each has a file open.
    static constexpr size_t kMost = 32;

    std::mutex mutex_;
    std::list<Idle> idle_;  // the one that was used last comes last
};

// They stay until the process has ended, because other threads may run until then.
IdleReaders& g_idle_readers = *new IdleReaders;

IdleReaders::IdleReaders() {
    ::pthread_atfork([] { g_idle_readers.mutex_.lock(); }, [] { g_idle_readers.mutex_.unlock(); },
                     [] { g_idle_readers.mutex_.unlock(); });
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
    nb::dict result;
    result["kind"] = "fixed";
    result["dtype"] = native::dtype_name(tensor.scalar_type());
    result["shape"] = tensor_shape_to_python(tensor);
    result["data"] = tensor_buffer_to_python(tensor);
    return result;
}

nb::dict raw_vla_column_to_python(const torchfits::TableReader::ColumnData& column) {
    nb::dict result = raw_fixed_column_to_python(column.values);
    result["kind"] = "vla";
    nb::list shape;
    shape.append(static_cast<int64_t>(column.offsets.size(0) - 1));
    result["shape"] = shape;
    result["offsets"] = tensor_buffer_to_python(column.offsets);
    return result;
}

using TableColumns =
    std::vector<std::pair<std::string, torchfits::TableReader::ColumnData>>;

// A repeated TTYPE keeps its first column in both forms of a result, because
// that is the one that the name means everywhere else.
nb::dict table_result_to_raw_python(const TableColumns& columns) {
    nb::dict result;
    for (const auto& [name, column] : columns) {
        if (!result.contains(name.c_str())) {
            result[name.c_str()] = column.is_vla() ? raw_vla_column_to_python(column)
                                                   : raw_fixed_column_to_python(column.values);
        }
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

nb::dict table_result_to_python(const TableColumns& columns, bool as_numpy) {
    nb::dict result;
    for (const auto& [name, column] : columns) {
        if (result.contains(name.c_str())) {
            continue;
        }
        nb::object value;
        if (!column.is_vla()) {
            value = as_numpy ? tensor_to_numpy_object(column.values) : tensor_to_python(column.values);
        } else if (as_numpy) {
            value = nb::make_tuple(tensor_to_numpy_object(column.values),
                                   tensor_to_numpy_object(column.offsets));
        } else {
            value = vla_rows_to_python(column.values, column.offsets);
        }
        result[name.c_str()] = value;
    }
    return result;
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
            // here. Only what fits 64 bits is an integer literal.
            int64_t with_sign = 0;
            uint64_t without_sign = 0;
            if (nb::try_cast<int64_t>(val, with_sign)) {
                f.floor = with_sign;
            } else if (nb::try_cast<uint64_t>(val, without_sign)) {
                f.floor = without_sign;
            } else {
                throw std::runtime_error(
                    "Unsupported filter value type (only float/int)");
            }
            f.ceil = f.floor;
            f.number = static_cast<double>(f.floor);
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
            f.number = nb::cast<double>(val);
            if (!std::isfinite(f.number)) {
                throw std::runtime_error("Filter float literal must be finite");
            }
            // 2^100 is beyond every column of integers, as larger numbers are.
            const double number = std::clamp(f.number, -0x1p100, 0x1p100);
            f.floor = static_cast<torchfits::Integer>(std::floor(number));
            f.ceil = static_cast<torchfits::Integer>(std::ceil(number));
        }
        filters.push_back(f);
    }

    return filters;
}

// A table that is open, for any number of reads from one and the same file, also when somebody replaces it meanwhile.
// It takes an idle reader if there is one, and leaves its own one behind.
class OpenTable {
public:
    OpenTable(const std::string& filename, int hdu)
        : filename_(absolute_name(filename)), hdu_(hdu), reader_(g_idle_readers.take(filename_, hdu)) {
        if (!reader_) reader_ = std::make_unique<torchfits::TableReader>(filename_, hdu);
    }
    ~OpenTable() {
        if (!has_failed_) g_idle_readers.put(filename_, hdu_, std::move(reader_));
    }
    OpenTable(const OpenTable&) = delete;
    OpenTable& operator=(const OpenTable&) = delete;

    torchfits::TableReader& reader() { return *reader_; }

    template <class Read>
    TableColumns read(Read&& read) {
        try {
            TableColumns result;
            reader_->run_io([&] { result = read(*reader_); });
            return result;
        } catch (...) {
            has_failed_ = true;
            throw;
        }
    }

private:
    std::string filename_;
    int hdu_;
    ReaderPtr reader_;
    std::atomic<bool> has_failed_{false};
};

// Where rows come from: the file that has a name now, or a table that is open, and then the HDU is the one of that.
using Source = std::variant<std::string, OpenTable*>;

template <class Read>
TableColumns read_from(const Source& source, int hdu_num, Read&& read) {
    nb::gil_scoped_release release;
    if (auto* const* open = std::get_if<OpenTable*>(&source)) return (*open)->read(read);
    return OpenTable(std::get<std::string>(source), hdu_num).read(read);
}

TableColumns read_columns(const Source& source, int hdu_num, const std::vector<std::string>& column_names,
                          long start_row, long num_rows, bool mmap) {
    return read_from(source, hdu_num, [&](torchfits::TableReader& reader) {
        return reader.read_columns(column_names, start_row, num_rows, mmap);
    });
}

TableColumns read_filtered(const Source& source, int hdu_num, const std::vector<std::string>& column_names,
                           const std::vector<torchfits::TableFilter>& filters, long start_row, long num_rows) {
    return read_from(source, hdu_num, [&](torchfits::TableReader& reader) {
        return reader.read_columns_mmap_filtered(column_names, filters, start_row, num_rows);
    });
}

} // anonymous namespace

namespace torchfits {

void evict_cached_reader(const std::string& filename) { g_idle_readers.forget(absolute_name(filename)); }

void evict_all_cached_readers() { g_idle_readers.forget(); }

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

// One read of a reader that stays open.
TableColumns read_open(torchfits::TableReader& reader, const std::vector<std::string>& column_names,
                       long start_row, long num_rows, bool mmap) {
    nb::gil_scoped_release release;
    TableColumns result;
    reader.run_io([&] { result = reader.read_columns(column_names, start_row, num_rows, mmap); });
    return result;
}

// A reader on the handle of a Python FITSFile lets it run whatever it does.
torchfits::TableReader::IoGuard guard_of(torchfits::FITSFile& file) {
    return [&file](const std::function<void()>& fn) { file.with_unchanged_file(fn); };
}

TableColumns read_from_handle(nb::object file_obj, int hdu_num,
                              const std::vector<std::string>& column_names,
                              long start_row, long num_rows, bool mmap) {
    auto& file = nb::cast<torchfits::FITSFile&>(file_obj);
    auto handle = file.share_fptr();
    nb::gil_scoped_release release;
    torchfits::TableReader reader(std::move(handle), hdu_num, guard_of(file));
    TableColumns result;
    reader.run_io([&] { result = reader.read_columns(column_names, start_row, num_rows, mmap); });
    return result;
}

}  // namespace

void bind_table(nb::module_& m) {
    // A cut table raises torchfits.TruncatedFITSError, as a cut image or
    // header does (_hdu_lookup.format_error). Every table reader (read,
    // scan, where=, rows=, ...) meets this check, so callers catch one type
    // for a cut file; so does every edit made in place of a cut data unit
    // (refuse_cut_data_unit, fits_handle.h). The translator is global to the
    // module. RuntimeError if the error class cannot be imported.
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const torchfits::DataUnitTruncated& e) {
            try {
                nb::object cls =
                    nb::module_::import_("torchfits._errors").attr("TruncatedFITSError");
                nb::object err = cls.attr("for_path")(
                    e.path,
                    "is truncated (HDU " + std::to_string(e.hdu) + ": " + e.what() +
                        "): it is shorter than its headers declare, usually an "
                        "interrupted download or copy; fetch or copy it again");
                err.attr("hdu") = e.hdu;
                PyErr_SetObject(cls.ptr(), err.ptr());
            } catch (const nb::python_error&) {
                PyErr_SetString(PyExc_RuntimeError, e.what());
            }
        }
    });
    nb::class_<torchfits::TableReader>(m, "TableReader")
        .def("__init__", [](torchfits::TableReader* self, const std::string& filename, int hdu_num) {
            nb::gil_scoped_release release;
            new (self) torchfits::TableReader(filename, hdu_num);
        }, nb::arg("filename"), nb::arg("hdu_num") = 1)
        .def("__init__", [](torchfits::TableReader* self, nb::object file_obj, int hdu_num) {
            // The reader works after the FITSFile was closed, but needs its lock.
            auto& file = nb::cast<torchfits::FITSFile&>(file_obj);
            auto handle = file.share_fptr();
            nb::gil_scoped_release release;
            new (self) torchfits::TableReader(std::move(handle), hdu_num, guard_of(file));
        }, nb::arg("file_obj"), nb::arg("hdu_num") = 1, nb::keep_alive<1, 2>())
        .def_prop_ro("num_rows", [](torchfits::TableReader& self) {
            nb::gil_scoped_release release;
            long rows = 0;
            self.run_io([&] { rows = self.get_num_rows(); });
            return rows;
        })
        .def("read_rows", [](torchfits::TableReader& self,
                             const std::vector<std::string>& column_names,
                             long start_row, long num_rows, bool mmap) -> nb::object {
            return table_result_to_python(
                read_open(self, column_names, start_row, num_rows, mmap), false);
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false)
        .def("read_rows_numpy", [](torchfits::TableReader& self,
                                   const std::vector<std::string>& column_names,
                                   long start_row, long num_rows, bool mmap) -> nb::object {
            return table_result_to_python(
                read_open(self, column_names, start_row, num_rows, mmap), true);
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false)
        .def("read_rows_raw", [](torchfits::TableReader& self,
                                 const std::vector<std::string>& column_names,
                                 long start_row, long num_rows, bool mmap) -> nb::dict {
            return table_result_to_raw_python(
                read_open(self, column_names, start_row, num_rows, mmap));
        }, nb::arg("column_names") = std::vector<std::string>(),
           nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false)
        .def_prop_ro("num_cols", [](torchfits::TableReader& self) {
            nb::gil_scoped_release release;
            int cols = 0;
            self.run_io([&] { cols = self.get_num_cols(); });
            return cols;
        });

    // The functions below take one instead of the name of a file.
    nb::class_<OpenTable>(m, "OpenTable")
        .def(nb::init<const std::string&, int>(), nb::arg("filename"), nb::arg("hdu_num"),
             nb::call_guard<nb::gil_scoped_release>())
        // Which file it is, and as it was when, as in handle_file_version.
        .def_prop_ro("version", [](OpenTable& self) {
            nb::gil_scoped_release release;
            return torchfits::detail::version_tuple(self.reader().version());
        })
        // The text of its header, and the version that this is from.
        .def("header", [](OpenTable& self) {
            nb::gil_scoped_release release;
            const auto [text, version] = self.reader().header();
            return std::pair(text, torchfits::detail::version_tuple(version));
        })
        .def_prop_ro("num_rows", [](OpenTable& self) {
            nb::gil_scoped_release release;
            long rows = 0;
            self.reader().run_io([&] { rows = self.reader().get_num_rows(); });
            return rows;
        });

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
            const TableStreamWriter::Call call(self);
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
                const TableStreamWriter::Call call(self);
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
        // Every row is rewritten per dropped column: no GIL for that.
        nb::gil_scoped_release release;
        InvalidateAround invalidate_around(filename);
        drop_columns(filename.c_str(), hdu_num, names);
    });

    m.def("delete_fits_table_rows", [](const std::string& filename, int hdu_num, long start_row,
                                       long num_rows) {
        // Takes no Python input, so the whole rewrite (every row after the
        // deleted range moves) runs without the GIL. Other threads can
        // then read the path while it is rewritten and re-cache its old row
        // count under the old stat identity, which the validation window would
        // keep serving: invalidate again once the write is done.
        nb::gil_scoped_release release;
        InvalidateAround invalidate_around(filename);
        delete_rows(filename.c_str(), hdu_num, start_row, num_rows);
    });

    m.def("read_fits_table_from_handle", [](nb::object file_obj, int hdu_num) -> nb::object {
        return table_result_to_python(read_from_handle(file_obj, hdu_num, {}, 1, -1, false), false);
    });

    m.def("read_fits_table_rows_from_handle", [](nb::object file_obj, int hdu_num,
                                                 const std::vector<std::string>& column_names,
                                                 long start_row, long num_rows, bool mmap) -> nb::object {
        return table_result_to_python(
            read_from_handle(file_obj, hdu_num, column_names, start_row, num_rows, mmap), false);
    }, nb::arg("file"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_rows_numpy_from_handle", [](nb::object file_obj, int hdu_num,
                                                       const std::vector<std::string>& column_names,
                                                       long start_row, long num_rows, bool mmap) -> nb::object {
        return table_result_to_python(
            read_from_handle(file_obj, hdu_num, column_names, start_row, num_rows, mmap), true);
    }, nb::arg("file"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table", [](const std::string& filename, int hdu_num,
                                const std::vector<std::string>& column_names,
                                bool mmap) -> nb::object {
        return table_result_to_python(
            read_columns(filename, hdu_num, column_names, 1, -1, mmap), false);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(), nb::arg("mmap") = false);

    m.def("read_fits_table_rows", [](const Source& filename, int hdu_num,
                                     const std::vector<std::string>& column_names,
                                     long start_row, long num_rows, bool mmap) -> nb::object {
        return table_result_to_python(
            read_columns(filename, hdu_num, column_names, start_row, num_rows, mmap), false);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_rows_raw", [](const Source& filename, int hdu_num,
                                         const std::vector<std::string>& column_names,
                                         long start_row, long num_rows, bool mmap) -> nb::dict {
        return table_result_to_raw_python(
            read_columns(filename, hdu_num, column_names, start_row, num_rows, mmap));
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_rows_numpy", [](const Source& filename, int hdu_num,
                                           const std::vector<std::string>& column_names,
                                           long start_row, long num_rows, bool mmap) -> nb::object {
        return table_result_to_python(
            read_columns(filename, hdu_num, column_names, start_row, num_rows, mmap), true);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("start_row") = 1, nb::arg("num_rows") = -1, nb::arg("mmap") = false);

    m.def("read_fits_table_filtered", [](const Source& filename, int hdu_num,
                                         const std::vector<std::string>& column_names,
                                         nb::list filters, long start_row,
                                         long num_rows) -> nb::object {
        return table_result_to_python(
            read_filtered(filename, hdu_num, column_names, parse_table_filters(filters),
                                  start_row, num_rows),
            false);
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("filters"), nb::arg("start_row") = 1, nb::arg("num_rows") = -1);

    // The same without tensors of torch, so that an Arrow read with where= does
    // not load torch.
    m.def("read_fits_table_filtered_raw", [](const Source& filename, int hdu_num,
                                             const std::vector<std::string>& column_names,
                                             nb::list filters, long start_row,
                                             long num_rows) -> nb::dict {
        return table_result_to_raw_python(
            read_filtered(filename, hdu_num, column_names, parse_table_filters(filters),
                                  start_row, num_rows));
    }, nb::arg("filename"), nb::arg("hdu_num") = 1,
       nb::arg("column_names") = std::vector<std::string>(),
       nb::arg("filters"), nb::arg("start_row") = 1, nb::arg("num_rows") = -1);
}
