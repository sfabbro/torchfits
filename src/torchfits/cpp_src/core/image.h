#pragma once

// Pixels of images, which rawlight reads (rawlight_core.h).
//
// An Image is an HDU that is open for reading, wherever its bytes are. It says which type and shape a tensor needs, and
// fills it. Any number of threads may use it at the same time.
//
// To open one, rawlight reads the header and, for a compressed image, the table of its tiles. While somebody reads
// from it, it also learns where decoding can start inside of the tiles, and then a cutout takes a tenth of the time
// of the first one. That is why the images that were read last by the names of their files stay open.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <fitsio.h>
#include <rawlight_core.h>

#include "core/core_export.h"
#include "core/fits_core.h"

namespace torchfits {
namespace detail {

class TORCHFITS_CORE_API Image {
public:
    // The image in HDU `hdu` of a file, counted from 0. Its header starts at byte `header`, or -1 if nobody knows. The
    // descriptor stays with the caller. Null when that fails, and rl_error() says why.
    //
    // When it `copies`, the image takes its compressed bytes into memory once that pays off. Otherwise it only maps
    // the file, and only when the page cache has it.
    static std::shared_ptr<const Image> open(int file, int hdu, int64_t header, bool copies);
    // The image in the HDU on which a handle is.
    static std::shared_ptr<const Image> open(const std::shared_ptr<fitsfile>& handle, bool copies);
    // The image as its file has it now: the same one, unless somebody changed the file. Null as above.
    static std::shared_ptr<const Image> now(const std::shared_ptr<const Image>& image);

    ~Image();
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    // Its type and shape.
    const rl_about& about() const { return about_; }
    // Which file it is, and as it was when, or nothing for a file in memory.
    const std::optional<FileVersion>& version() const { return version_; }
    // About how many bytes of memory it takes.
    int64_t memory() const;

    // Fill `out` with `n` boxes, on up to `threads` threads, as rl_read does. Throws std::runtime_error.
    void read(int32_t type, bool raw, const int64_t* starts, int64_t n, const int64_t* shape, int threads,
              void* out) const;

private:
    Image(rl_image* image, std::shared_ptr<fitsfile> memory, bool copies);

    rl_image* image_;
    rl_about about_;
    std::optional<FileVersion> version_;
    // The handle that has the bytes, if they are only in memory.
    std::shared_ptr<fitsfile> memory_;
    bool copies_;
};

// The images that stay open, by the generation of the SharedReadMeta of their file and by HDU. There are
// up to TORCHFITS_MAX_CACHED_FDS of them, and fewer when they take much memory. Whoever takes one has to make sure that
// the file still has the version for which it was kept.
TORCHFITS_CORE_API std::shared_ptr<const Image> kept_image(uint64_t generation, int hdu, const FileVersion& version);
TORCHFITS_CORE_API void keep_image(uint64_t generation, int hdu, const FileVersion& version,
                                   std::shared_ptr<const Image> image);
void forget_images(uint64_t generation);
void forget_all_images();
// For a process that forks (fits_core.cpp). The child starts without images: a thread that it does not have may have
// been reading from one of them, and then nobody could ever use that one again.
void lock_images();
void unlock_images();
void unlock_images_in_child();

}  // namespace detail
}  // namespace torchfits
