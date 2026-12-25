#include <nanobind/nanobind.h>

#include "image_read.h"
#include "native_py.h"

namespace nb = nanobind;

#ifndef TORCHFITS_CORE_BUILD_ID
#define TORCHFITS_CORE_BUILD_ID "unknown"
#endif

void bind_fits(nb::module_& m);
void bind_table(nb::module_& m);
void bind_ztable(nb::module_& m);

// The extension includes and links no libtorch: tensors leave it as DLPack
// capsules adopted by torch's Python API (native_py.h). Importing it therefore
// never loads torch; the first tensor result does.
NB_MODULE(_C, m) {
    // libtorchfits_core owns the metadata cache; _C calls into it.
    // torchfits/__init__.py compares this against torchfits._core.__build_id__
    // so a stale core next to a fresh extension fails at import, not later.
    m.attr("__core_build_id__") = TORCHFITS_CORE_BUILD_ID;
    // Private: torchfits._native_arrays.numpy_export() wraps it.
    m.def(
        "set_numpy_export",
        [](bool enabled) {
            const bool previous = torchfits::native::tl_numpy_export;
            torchfits::native::tl_numpy_export = enabled;
            return previous;
        },
        nb::arg("enabled"),
        "Return results on this thread as numpy arrays (True) or torch tensors "
        "(False); returns the previous setting.");
    bind_fits(m);
    torchfits::bind_image_reads(m);
    bind_table(m);
    bind_ztable(m);
}
