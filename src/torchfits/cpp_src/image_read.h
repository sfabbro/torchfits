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
    ImagePtr image(const detail::HduKey& hdu, bool is_cutout = false);
    // The same, and the number of its HDU, without a look at what other calls have opened. When it `copies`, see
    // detail::Image::open.
    std::pair<int, ImagePtr> open(const detail::HduKey& hdu, bool copies);
    // Whether all images so far are surely from one version of the file, which somebody can replace at any time. If
    // not, `stay` lets those that follow come from the version that the name leads to now.
    bool is_one_version() const { return is_one_version_; }
    void stay();
    // After `stay`: the text of the header of an HDU, and the version of the file.
    std::string header(const detail::HduKey& hdu);
    std::optional<detail::FileVersion> version() const { return handle_.value().version(); }
    // The number of an HDU in one version of the file, if it is known.
    std::optional<int> number(const detail::HduKey& hdu, const std::optional<detail::FileVersion>& version) const;

private:
    std::string path_;
    std::shared_ptr<detail::SharedReadMeta> meta_;
    std::optional<detail::FileVersion> version_;  // of the first image
    bool is_one_version_ = true;
    bool stays_ = false;
    // For what takes more than to open the file: a name with an extension, a packed file, an HDU far back.
    std::optional<FITSFile> handle_;
};

// An image that stays open for many cutouts, and keeps reading the file that it opened.
class SubsetReader {
public:
    // When it `shares`, it takes an image that is still open from other calls, and leaves one open for them.
    SubsetReader(const std::string& path, const detail::HduKey& hdu, bool shares);
    ImagePtr image();
    void close();
    long width() const { return width_; }
    long height() const { return height_; }
    // From 0, or -1 if a shared image was asked for by a name whose number nobody knows.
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
