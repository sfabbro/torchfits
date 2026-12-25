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

}  // namespace torchfits
