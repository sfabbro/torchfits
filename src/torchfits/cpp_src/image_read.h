#pragma once

// Images as tensors: the whole of one, a window, or many cutouts of one size.
//
//   a file name, or an open FITSFile -> detail::Image -> the type and shape of the tensor -> its pixels
//
// Everything runs without the GIL, and reading pixels needs no lock.

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>

#include "core/image.h"
#include "fits_file.h"
#include "native_tensor.h"

namespace torchfits {

using ImagePtr = std::shared_ptr<const detail::Image>;

// All pixels, with their values or, when `raw`, as the file stores them.
native::Tensor read_image(const detail::Image& image, bool raw, int threads);

// The pixels in the columns [x1, x2) and rows [y1, y2), as far as they are in the image, of all its planes. An image
// with one axis is a single row.
native::Tensor read_window(const detail::Image& image, long x1, long y1, long x2, long y2);

// The images in one file, by its name.
class ImageFile {
public:
    explicit ImageFile(const std::string& path);
    // HDUs count from the one that the name opens. An image that is still open from an earlier call is as good as a new
    // one, as long as nobody changed the file. A cutout is worth it to keep an image that was unpacked into memory.
    ImagePtr image(int hdu, bool is_cutout = false);
    // The same, without a look at what other calls have opened. When it `copies`, see detail::Image::open.
    ImagePtr open(int hdu, bool copies);
    // The generation of the file's SharedReadMeta that describes every image so far, or 0.
    uint64_t generation() const { return generation_.value_or(0); }

private:
    std::string path_;
    std::shared_ptr<detail::SharedReadMeta> meta_;
    std::optional<uint64_t> generation_;
    // For what takes more than to open the file: a name with an extension, a packed file, an HDU far back.
    std::optional<FITSFile> handle_;
};

// An image that stays open for many cutouts, and keeps reading the file that it opened.
class SubsetReader {
public:
    SubsetReader(const std::string& path, int hdu);
    ImagePtr image();
    void close();
    long width() const { return width_; }
    long height() const { return height_; }
    int hdu() const { return hdu_; }

private:
    std::string path_;
    int hdu_;
    long width_;
    long height_;
    std::mutex mutex_;
    ImagePtr image_;
};

void bind_image_reads(nanobind::module_& m);

}  // namespace torchfits
