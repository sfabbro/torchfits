#include "core/image.h"

#include <climits>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include <pthread.h>
#include <sys/stat.h>

#include "internal_utils.h"

namespace torchfits {
namespace detail {

namespace {

rl_options options_for(int64_t hdu, int64_t header, bool copies) {
    rl_options options{};
    options.hdu = hdu;
    options.header = header;
    options.keep = copies ? 1 : 2;
    options.gap = -1;
    // Whoever keeps an image looks at the file before the next read, see now() and kept_image().
    options.checked = 1;
    return options;
}

}  // namespace

Image::Image(rl_image* image, std::shared_ptr<fitsfile> memory, bool copies)
    : image_(image), memory_(std::move(memory)), copies_(copies) {
    rl_describe(image_, &about_);
    struct stat about {};
    if (!memory_ && ::fstat(rl_descriptor(image_), &about) == 0) version_ = file_version_of(about);
}

Image::~Image() { rl_close(image_); }

std::shared_ptr<const Image> Image::open(int file, int hdu, int64_t header, bool copies) {
    const rl_options options = options_for(hdu, header, copies);
    rl_image* image = nullptr;
    if (rl_open_file(file, &options, &image) != RL_OK) return nullptr;
    return std::shared_ptr<const Image>(new Image(image, nullptr, copies));
}

std::shared_ptr<const Image> Image::open(const std::shared_ptr<fitsfile>& handle, bool copies) {
    int number = 1;
    fits_get_hdu_num(handle.get(), &number);
    const LONGLONG header = handle->Fptr->headstart[number - 1];
    LONGLONG size = 0;
    const unsigned char* bytes = fits_get_memory(handle.get(), &size);
    if (bytes == nullptr) return open(fits_get_diskfile_fd(handle.get()), number - 1, header, copies);
    const rl_options options = options_for(number - 1, header, copies);
    rl_image* image = nullptr;
    if (rl_open_memory(bytes, size, &options, &image) != RL_OK) return nullptr;
    return std::shared_ptr<const Image>(new Image(image, handle, copies));
}

std::shared_ptr<const Image> Image::now(const std::shared_ptr<const Image>& image) {
    if (!image->version_) return image;
    const int file = rl_descriptor(image->image_);
    struct stat about {};
    if (::fstat(file, &about) == 0 && file_version_of(about) == *image->version_) return image;
    return open(file, static_cast<int>(image->about_.hdu), -1, image->copies_);
}

int64_t Image::memory() const {
    LONGLONG size = 0;
    if (memory_) fits_get_memory(memory_.get(), &size);
    return size + rl_memory(image_);
}

void Image::read(int32_t type, bool raw, const int64_t* starts, int64_t n, const int64_t* shape, int threads,
                 void* out) const {
    if (rl_read(image_, type, raw, starts, n, shape, threads, out) == RL_OK) return;
    throw std::runtime_error(std::string("Error reading image data: ") +
                             (about_.is_compressed ? "compressed tile data is truncated or corrupt: " : "") +
                             rl_error());
}

namespace {

// Every image has a descriptor of its own, which other libraries in the process need as well. 0 stands for any number.
const size_t kMostImages = static_cast<size_t>(internal::env_nonnegative_int("TORCHFITS_MAX_CACHED_FDS", 32));
// The index of a large image can take 48 MB, and every worker of a data loader has images of its own.
constexpr int64_t kMostMemory = int64_t{128} << 20;
// It takes longer to add up the memory of all images than to read a small one. So that happens when one with more than
// this comes, and otherwise after so many reads, because the images grow meanwhile.
constexpr int64_t kLittleMemory = int64_t{1} << 20;
constexpr unsigned kReadsPerCount = 64;

struct Kept {
    uint64_t generation;
    int hdu;
    FileVersion version;
    std::shared_ptr<const Image> image;
};

std::mutex g_kept_mutex;
// The image that was used last comes last.
std::list<Kept>& g_kept = *new std::list<Kept>;
std::map<std::pair<uint64_t, int>, std::list<Kept>::iterator>& g_places =
    *new std::map<std::pair<uint64_t, int>, std::list<Kept>::iterator>;
unsigned g_reads = 0;

// A child process starts without images. A thread that does not exist there may have been reading from one of them, and
// then nobody could ever use it again.
[[maybe_unused]] const int g_forks = pthread_atfork([] { g_kept_mutex.lock(); }, [] { g_kept_mutex.unlock(); },
                                                    [] {
                                                        g_places.clear();
                                                        g_kept.clear();
                                                        g_kept_mutex.unlock();
                                                    });

// Move the first image into `gone`, for the caller to drop without the lock.
void let_go(std::list<Kept>& gone) {
    g_places.erase({g_kept.front().generation, g_kept.front().hdu});
    gone.splice(gone.end(), g_kept, g_kept.begin());
}

void limit_memory(std::list<Kept>& gone) {
    int64_t memory = 0;
    for (const Kept& kept : g_kept) memory += kept.image->memory();
    while (memory > kMostMemory) {
        memory -= g_kept.front().image->memory();
        let_go(gone);
    }
}

}  // namespace

std::shared_ptr<const Image> kept_image(uint64_t generation, int hdu, const FileVersion& version) {
    std::list<Kept> gone;
    std::lock_guard<std::mutex> lock(g_kept_mutex);
    const auto place = g_places.find({generation, hdu});
    if (place == g_places.end() || place->second->version != version) return nullptr;
    g_kept.splice(g_kept.end(), g_kept, place->second);
    auto image = place->second->image;
    if (++g_reads % kReadsPerCount == 0) limit_memory(gone);
    return image;
}

void keep_image(uint64_t generation, int hdu, const FileVersion& version, std::shared_ptr<const Image> image) {
    const bool is_large = image->memory() > kLittleMemory;
    std::list<Kept> gone;
    std::lock_guard<std::mutex> lock(g_kept_mutex);
    const auto place = g_places.find({generation, hdu});
    if (place != g_places.end()) {
        gone.splice(gone.end(), g_kept, place->second);
        g_places.erase(place);
    }
    g_places[{generation, hdu}] = g_kept.insert(g_kept.end(), Kept{generation, hdu, version, std::move(image)});
    if (kMostImages != 0 && g_kept.size() > kMostImages) let_go(gone);
    if (is_large || ++g_reads % kReadsPerCount == 0) limit_memory(gone);
}

void forget_images(uint64_t generation) {
    std::list<Kept> gone;
    std::lock_guard<std::mutex> lock(g_kept_mutex);
    const auto first = g_places.lower_bound({generation, INT_MIN});
    const auto last = g_places.upper_bound({generation, INT_MAX});
    for (auto place = first; place != last; ++place) gone.splice(gone.end(), g_kept, place->second);
    g_places.erase(first, last);
}

void forget_all_images() {
    std::list<Kept> gone;
    std::lock_guard<std::mutex> lock(g_kept_mutex);
    g_places.clear();
    gone.swap(g_kept);
}

}  // namespace detail
}  // namespace torchfits
