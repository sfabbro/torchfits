#include "image_read.h"

#include <algorithm>
#include <array>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "core/parallel.h"
#include "native_py.h"
#include "security.h"

namespace torchfits {

namespace {

native::ScalarType dtype_of(int32_t type) {
    switch (type) {
        case RL_U8: return native::kUInt8;
        case RL_I8: return native::kInt8;
        case RL_U16: return native::kUInt16;
        case RL_I16: return native::kInt16;
        case RL_U32: return native::kUInt32;
        case RL_I32: return native::kInt32;
        case RL_U64: return native::kUInt64;
        case RL_I64: return native::kInt64;
        case RL_F32: return native::kFloat32;
        case RL_F64: return native::kFloat64;
        default: throw std::runtime_error("Unsupported BITPIX");
    }
}

std::optional<detail::FileVersion> version_of(const std::string& name) {
    struct stat about {};
    if (name.empty() || ::stat(name.c_str(), &about) != 0) return std::nullopt;
    return detail::file_version_of(about);
}

}  // namespace

native::Tensor read_image(const detail::Image& image, bool raw, int threads) {
    const rl_about& about = image.about();
    const int32_t type = raw ? about.stored : about.values;
    const std::array<int64_t, 9> start{};
    auto tensor = native::Tensor::empty({about.shape, about.shape + about.axes}, dtype_of(type));
    image.read(type, raw, start.data(), 1, about.shape, threads, tensor.data_ptr());
    return tensor;
}

native::Tensor read_window(const detail::Image& image, long x1, long y1, long x2, long y2) {
    const rl_about& about = image.about();
    const int axes = about.axes;
    std::array<int64_t, 9> start{};
    std::vector<int64_t> shape(about.shape, about.shape + axes);
    const auto cut = [&](int axis, int64_t first, int64_t last) {
        start[axis] = std::max<int64_t>(first, 0);
        shape[axis] = std::max<int64_t>(std::min(last, shape[axis]) - start[axis], 0);
    };
    cut(axes - 1, x1, x2);
    if (axes > 1) {
        cut(axes - 2, y1, y2);
    } else if (y1 > 0 || y2 < 1) {
        shape[0] = 0;
    }
    auto tensor = native::Tensor::empty(shape, dtype_of(about.values));
    if (tensor.numel() > 0) {
        image.read(about.values, false, start.data(), 1, shape.data(), core::available_threads(), tensor.data_ptr());
    }
    return tensor;
}

// ---------------------------------------------------------------------------
// ImageFile
// ---------------------------------------------------------------------------
ImageFile::ImageFile(const std::string& path) : path_(path) {
    check_fits_filename_security(path_);
    meta_ = detail::get_shared_meta_for_path(path_);
}

ImagePtr ImageFile::open(int hdu, bool copies) {
    // The place of an HDU is known when a handle has been there before, and the first two are found at once.
    if (!handle_ && hdu >= 0 && !has_url_scheme(path_) && !has_cfitsio_extended_filename_syntax(path_)) {
        const std::string name = cfitsio_stat_path(path_);
        const auto version = version_of(name);
        const int64_t header = hdu > 0 && version ? detail::known_hdu_start(meta_, hdu, *version) : -1;
        const int file = hdu <= 1 || header >= 0 ? detail::open_readonly_fd(name) : -1;
        if (file >= 0) {
            auto image = detail::Image::open(file, hdu, header, copies);
            ::close(file);
            if (image && (header < 0 || image->version() == version)) return image;
        }
    }
    // The handle also knows best what is wrong with a file.
    if (!handle_) handle_.emplace(path_.c_str(), 0);
    return handle_->image(hdu, copies);
}

ImagePtr ImageFile::image(int hdu, bool is_cutout) {
    const std::string name = cfitsio_stat_path(path_);
    auto version = version_of(name);
    uint64_t generation = meta_->uid.load(std::memory_order_relaxed);
    ImagePtr image = version ? detail::kept_image(generation, hdu, *version) : nullptr;
    if (!image) {
        int64_t now = 0;
        const bool is_clock_right = detail::trusted_wall_clock_now(&now);
        image = open(hdu, false);
        // One that was unpacked into memory has the version that the file had before and after.
        const bool is_in_memory = !image->version();
        if (!is_in_memory) {
            version = image->version();
        } else if (version_of(name) != version) {
            version.reset();
        }
        if (!version || !detail::sync_meta_to_version(meta_, *version, &generation)) {
            generation = 0;
        } else if ((is_cutout || !is_in_memory) && is_clock_right && detail::is_settled(*version, now, name)) {
            detail::keep_image(generation, hdu, *version, image);
        }
    }
    generation_ = generation_.value_or(generation) == generation ? generation : 0;
    return image;
}

// ---------------------------------------------------------------------------
// SubsetReader
// ---------------------------------------------------------------------------
namespace {

ImagePtr with_two_axes(ImagePtr image) {
    if (image->about().axes < 2) throw std::runtime_error("SubsetReader requires at least 2D image HDU");
    return image;
}

}  // namespace

SubsetReader::SubsetReader(const std::string& path, int hdu)
    : path_(path), hdu_(hdu), image_(with_two_axes(ImageFile(path).open(hdu, true))) {
    const rl_about& about = image_->about();
    width_ = about.shape[about.axes - 1];
    height_ = about.shape[about.axes - 2];
}

ImagePtr SubsetReader::image() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!image_) throw std::runtime_error("SubsetReader is closed");
    auto image = detail::Image::now(image_);
    if (!image) {
        throw std::runtime_error("SubsetReader: " + path_ + " was truncated or changed after it was opened: " +
                                 rl_error());
    }
    return image_ = std::move(image);
}

void SubsetReader::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    image_.reset();
}

// ---------------------------------------------------------------------------
// Bindings
// ---------------------------------------------------------------------------
namespace {

// See last_read_generation in bind_image_reads.
thread_local uint64_t tl_last_read_generation = 0;

// The first column and row of each cutout.
using Corners = nb::ndarray<const int64_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using Output = nb::ndarray<nb::c_contig, nb::device::cpu>;

// Where the boxes of rl_read start. Throws when one of the cutouts reaches outside of the image.
std::vector<int64_t> starts_of(const Corners& corners, int64_t width, int64_t height, const rl_about& about) {
    const int64_t wide = about.shape[about.axes - 1], high = about.shape[about.axes - 2];
    std::vector<int64_t> starts(corners.shape(0) * about.axes);
    for (size_t i = 0; i < corners.shape(0); ++i) {
        const int64_t x = corners.data()[2 * i], y = corners.data()[2 * i + 1];
        if (x < 0 || y < 0 || x > wide - width || y > high - height) {
            throw std::invalid_argument("cutout " + std::to_string(i) + " with " + std::to_string(width) + " x " +
                                        std::to_string(height) + " pixels at x = " + std::to_string(x) + ", y = " +
                                        std::to_string(y) + " reaches outside of the image with " +
                                        std::to_string(wide) + " x " + std::to_string(high) +
                                        " pixels; pass fill= to give the pixels outside a value");
        }
        int64_t* const start = starts.data() + (i + 1) * about.axes;
        start[-2] = y;
        start[-1] = x;
    }
    return starts;
}

std::string text_of(const std::vector<int64_t>& shape) {
    std::string text;
    for (const int64_t side : shape) text += (text.empty() ? "(" : ", ") + std::to_string(side);
    return text + ")";
}

// Reads n cutouts of one size into `out`, and returns None, or into a new tensor (n, ..., height, width), also when
// `out` has a type that the pixels have to be cast to.
template <typename Open>
nb::object read_cutouts(const Open& open, const Corners& corners, int64_t width, int64_t height,
                        const std::optional<Output>& out, int threads) {
    native::Tensor tensor;
    bool is_direct = false;
    {
        nb::gil_scoped_release release;
        const ImagePtr image = with_two_axes(open());
        const rl_about& about = image->about();
        if (width < 0 || height < 0) throw std::invalid_argument("the size of a cutout cannot be negative");
        const auto starts = starts_of(corners, width, height, about);
        std::vector<int64_t> shape{static_cast<int64_t>(corners.shape(0))};
        shape.insert(shape.end(), about.shape, about.shape + about.axes);
        shape[about.axes - 1] = height;
        shape[about.axes] = width;
        int32_t type = about.values;
        if (out) {
            const std::vector<int64_t> given(out->shape_ptr(), out->shape_ptr() + out->ndim());
            if (given != shape) {
                throw std::invalid_argument("out has the shape " + text_of(given) + ", but the cutouts have " +
                                            text_of(shape));
            }
            for (const int32_t other : {about.values, int32_t{RL_F32}, int32_t{RL_F64}}) {
                if (is_direct || out->dtype() != native::dlpack_dtype(dtype_of(other))) continue;
                type = other;
                is_direct = true;
            }
        }
        if (!is_direct) tensor = native::Tensor::empty(shape, dtype_of(type));
        image->read(type, false, starts.data(), shape[0], shape.data() + 1,
                    threads > 0 ? threads : core::available_threads(), is_direct ? out->data() : tensor.data_ptr());
    }
    return is_direct ? nb::none() : tensor_to_python(tensor);
}

// The text of the exception that is being handled.
std::string reason() {
    try {
        throw;
    } catch (const std::exception& error) {
        if (error.what()[0] != '\0') return error.what();
    } catch (...) {
    }
    return "unknown error";
}

std::vector<native::Tensor> read_images_batch(const std::vector<std::string>& paths, int hdu) {
    std::vector<native::Tensor> tensors(paths.size());
    std::vector<std::string> errors(paths.size());
    const auto n = static_cast<int64_t>(paths.size());
    // With fewer files than threads, all threads read one file after the other.
    const int threads = core::available_threads();
    const bool is_shared = n < threads;
    auto read = [&](int64_t first, int64_t last) {
        for (int64_t i = first; i < last; ++i) {
            try {
                tensors[i] = read_image(*ImageFile(paths[i]).image(hdu), false, is_shared ? threads : 1);
            } catch (...) {
                errors[i] = reason();
            }
        }
    };
    if (is_shared) {
        read(0, n);
    } else {
        core::parallel_for(0, n, 1, read);
    }
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!errors[i].empty()) throw std::runtime_error("Error reading " + paths[i] + ": " + errors[i]);
    }
    return tensors;
}

std::vector<native::Tensor> read_hdus_batch(const std::string& path, const std::vector<int>& hdus) {
    tl_last_read_generation = 0;
    ImageFile file(path);
    std::vector<native::Tensor> tensors;
    for (const int hdu : hdus) {
        try {
            tensors.push_back(read_image(*file.image(hdu), false, core::available_threads()));
        } catch (...) {
            throw std::runtime_error("Error reading " + path + " HDU " + std::to_string(hdu) + ": " + reason());
        }
    }
    tl_last_read_generation = file.generation();
    return tensors;
}

nb::object to_python(const std::vector<native::Tensor>& tensors) {
    nb::list out;
    for (const auto& tensor : tensors) out.append(tensor_to_python(tensor));
    return out;
}

// Runs `read` without the GIL.
template <typename Read>
auto unlocked(const Read& read) {
    nb::gil_scoped_release release;
    return read();
}

}  // namespace

void bind_image_reads(nb::module_& m) {
    nb::class_<SubsetReader>(m, "SubsetReader")
        .def(nb::init<const std::string&, int>(), nb::arg("filename"), nb::arg("hdu_num") = 0,
             nb::call_guard<nb::gil_scoped_release>())
        .def("read", [](SubsetReader& self, long x1, long y1, long x2, long y2) {
            return tensor_to_python(unlocked([&] { return read_window(*self.image(), x1, y1, x2, y2); }));
        }, nb::arg("x1"), nb::arg("y1"), nb::arg("x2"), nb::arg("y2"))
        .def("read_cutouts", [](SubsetReader& self, const Corners& corners, int64_t width, int64_t height,
                                const std::optional<Output>& out, int threads) {
            return read_cutouts([&] { return self.image(); }, corners, width, height, out, threads);
        }, nb::arg("corners"), nb::arg("width"), nb::arg("height"), nb::arg("out").noconvert() = nb::none(),
           nb::arg("threads") = 0,
           nb::sig("def read_cutouts(self, corners: torch.Tensor, width: int, height: int, "
                   "out: torch.Tensor | None = None, threads: int = 0) -> torch.Tensor | None"))
        .def("close", &SubsetReader::close, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("width", &SubsetReader::width)
        .def_prop_ro("height", &SubsetReader::height)
        .def_prop_ro("hdu", &SubsetReader::hdu);

    m.def("read_full", [](const std::string& filename, int hdu_num, bool raw) {
        return tensor_to_python(unlocked([&] {
            tl_last_read_generation = 0;
            ImageFile file(filename);
            auto tensor = read_image(*file.image(hdu_num), raw, core::available_threads());
            tl_last_read_generation = file.generation();
            return tensor;
        }));
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::kw_only(), nb::arg("raw") = false);

    m.def("read_subset", [](const std::string& filename, int hdu_num, long x1, long y1, long x2, long y2) {
        return tensor_to_python(unlocked([&] {
            return read_window(*with_two_axes(ImageFile(filename).image(hdu_num, true)), x1, y1, x2, y2);
        }));
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("x1"), nb::arg("y1"), nb::arg("x2"), nb::arg("y2"));

    m.def("read_cutouts", [](const std::string& filename, int hdu_num, const Corners& corners, int64_t width,
                             int64_t height, const std::optional<Output>& out, int threads) {
        return read_cutouts([&] { return ImageFile(filename).image(hdu_num, true); }, corners, width, height, out,
                            threads);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("corners"), nb::arg("width"), nb::arg("height"),
       nb::arg("out").noconvert() = nb::none(), nb::arg("threads") = 0,
       nb::sig("def read_cutouts(filename: str, hdu_num: int, corners: torch.Tensor, width: int, height: int, "
               "out: torch.Tensor | None = None, threads: int = 0) -> torch.Tensor | None"));

    m.def("read_images_batch", [](const std::vector<std::string>& paths, int hdu_num) {
        return to_python(unlocked([&] { return read_images_batch(paths, hdu_num); }));
    }, nb::arg("paths"), nb::arg("hdu_num"));

    m.def("read_hdus_batch", [](const std::string& path, const std::vector<int>& hdus) {
        return to_python(unlocked([&] { return read_hdus_batch(path, hdus); }));
    }, nb::arg("path"), nb::arg("hdus"));

    // What the last read_full or read_hdus_batch of a path on this thread can
    // vouch for: the SharedReadMeta generation whose caches describe the file
    // version it read, or 0. A cached Python read plan (io.py) is used only
    // while the read went to the generation it was planned under.
    m.def("last_read_generation", []() { return tl_last_read_generation; });
}

}  // namespace torchfits
