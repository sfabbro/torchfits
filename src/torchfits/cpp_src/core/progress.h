#pragma once

// Progress of one caller's native work (the CLI's --progress). A caller makes
// a slot current on its thread around the calls it watches; a tile-compressed
// image write adds the tiles it plans and stores to it (from whichever thread
// stores them), and checksum verification the bytes it sums. Each caller
// thread has its own slot, so concurrent writes (-J workers) never mix, and a
// poller reads `done` / `planned` while the work runs.

#include <atomic>
#include <cstdint>

#include "core/core_export.h"

namespace torchfits {
namespace detail {

struct ProgressSlot {
    std::atomic<uint64_t> done{0};
    std::atomic<uint64_t> planned{0};
};
TORCHFITS_CORE_API ProgressSlot* current_progress_slot();
TORCHFITS_CORE_API void set_current_progress_slot(ProgressSlot* slot);

}  // namespace detail
}  // namespace torchfits
