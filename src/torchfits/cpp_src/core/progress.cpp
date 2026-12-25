#include "core/progress.h"

namespace torchfits {
namespace detail {
namespace {

thread_local ProgressSlot* t_progress_slot = nullptr;

}  // namespace

ProgressSlot* current_progress_slot() { return t_progress_slot; }

void set_current_progress_slot(ProgressSlot* slot) { t_progress_slot = slot; }

}  // namespace detail
}  // namespace torchfits
