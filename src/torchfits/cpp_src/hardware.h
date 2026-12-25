#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <sys/mman.h>

#include "internal_utils.h"

namespace torchfits {

inline bool host_is_little_endian() {
    const uint16_t x = 1;
    return *reinterpret_cast<const uint8_t*>(&x) == 1;
}

// A mapping of a file for reading, which ends with this object.
class MMapHandle {
public:
    MMapHandle() = default;
    // Stays empty when the system cannot map the file.
    MMapHandle(int fd, size_t size) : size_(size) {
        void* address = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (address != MAP_FAILED) data_ = static_cast<const uint8_t*>(address);
    }
    MMapHandle(MMapHandle&& other) noexcept { *this = std::move(other); }
    MMapHandle& operator=(MMapHandle&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        return *this;
    }
    ~MMapHandle() {
        if (data_ != nullptr) ::munmap(const_cast<uint8_t*>(data_), size_);
    }
    const uint8_t* data() const { return data_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

// Convenience wrappers that accept signed integer types commonly used in
// torchfits table/image code. Delegates to the canonical unsigned helpers
// in internal_utils.h.
inline int16_t bswap_16(int16_t x) { return static_cast<int16_t>(internal::bswap_16(static_cast<uint16_t>(x))); }
inline int32_t bswap_32(int32_t x) { return static_cast<int32_t>(internal::bswap_32(static_cast<uint32_t>(x))); }
inline int64_t bswap_64(int64_t x) { return static_cast<int64_t>(internal::bswap_64(static_cast<uint64_t>(x))); }

// Re-export the unsigned overloads from internal_utils.h so callers with
// uintXX_t arguments (e.g. from raw memory byte-swaps) get the canonical
// helpers directly without implicit signed/unsigned conversions.
using internal::bswap_16;
using internal::bswap_32;
using internal::bswap_64;

}  // namespace torchfits
