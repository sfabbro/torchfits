"""Just enough of the CUDA driver API to run compiled kernels from Python. It needs the NVIDIA driver and NumPy.

Every call goes to libcuda.so.1 through ctypes, which lets other Python threads run in the meantime.
"""

import ctypes
import os
import re
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p

import numpy as np

SIGNATURES = {
    "cuInit": [c_uint],
    "cuDriverGetVersion": [POINTER(c_int)],
    "cuDeviceGetCount": [POINTER(c_int)],
    "cuDeviceGet": [POINTER(c_int), c_int],
    "cuDeviceGetName": [c_char_p, c_int, c_int],
    "cuDeviceGetAttribute": [POINTER(c_int), c_int, c_int],
    "cuDevicePrimaryCtxSetFlags_v2": [c_int, c_uint],
    "cuDevicePrimaryCtxRetain": [POINTER(c_void_p), c_int],
    "cuCtxSetCurrent": [c_void_p],
    "cuCtxSynchronize": [],
    "cuModuleLoadDataEx": [POINTER(c_void_p), c_char_p, c_uint, POINTER(c_int), POINTER(c_void_p)],
    "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
    "cuMemGetInfo_v2": [POINTER(c_size_t), POINTER(c_size_t)],
    "cuMemAlloc_v2": [POINTER(c_uint64), c_size_t],
    "cuMemFree_v2": [c_uint64],
    "cuMemHostAlloc": [POINTER(c_void_p), c_size_t, c_uint],
    "cuMemFreeHost": [c_void_p],
    "cuMemHostGetDevicePointer_v2": [POINTER(c_uint64), c_void_p, c_uint],
    "cuMemcpyHtoDAsync_v2": [c_uint64, c_void_p, c_size_t, c_void_p],
    "cuMemcpyDtoHAsync_v2": [c_void_p, c_uint64, c_size_t, c_void_p],
    "cuStreamCreate": [POINTER(c_void_p), c_uint],
    "cuStreamWaitEvent": [c_void_p, c_void_p, c_uint],
    "cuEventCreate": [POINTER(c_void_p), c_uint],
    "cuEventDestroy_v2": [c_void_p],
    "cuEventRecord": [c_void_p, c_void_p],
    "cuEventSynchronize": [c_void_p],
    "cuEventElapsedTime": [POINTER(c_float), c_void_p, c_void_p],
    "cuLaunchKernel": [c_void_p, *[c_uint] * 7, c_void_p, POINTER(c_void_p), c_void_p],
}

BLOCKING_WAITS = 4  # threads sleep while they wait, because there are few CPU cores
TYPES = {".u64": c_uint64, ".u32": c_uint, ".f32": c_float}  # of kernel parameters, as PTX names them


def declared_types(ptx):
    """The types of the parameters of every kernel in a PTX file."""
    found = re.findall(r"\.entry (\w+)\((.*?)\)", ptx.decode(), re.DOTALL)
    return {name: [TYPES[t] for t in re.findall(r"\.param (\.\w+)", text)] for name, text in found}


class DriverError(RuntimeError):
    """What the NVIDIA driver complains about, or that there is none."""


class GPU:
    """The first GPU that is visible, or a slice of one. torch uses the same context, so both can share memory."""

    def __init__(self):
        path = os.environ.get("TORCHFITS_LIBCUDA", "libcuda.so.1")
        try:
            self._lib = ctypes.CDLL(path)
        except OSError as problem:
            raise DriverError(f"cannot load the NVIDIA driver, {path}: {problem}") from None
        for name, types in SIGNATURES.items():
            getattr(self._lib, name).argtypes = types
        n = c_int()
        code = self._lib.cuInit(0) or self._lib.cuDeviceGetCount(byref(n))
        if code or not n.value:
            raise DriverError(f"the NVIDIA driver finds no GPU ({self._name(code) if code else 'it counts none'})")
        self.device, self.context = c_int(), c_void_p()
        self.call("cuDeviceGet", byref(self.device), 0)
        self.call("cuDevicePrimaryCtxSetFlags_v2", self.device, BLOCKING_WAITS)
        self.call("cuDevicePrimaryCtxRetain", byref(self.context), self.device)
        self.use()

    def _name(self, code):
        text = c_char_p()
        self._lib.cuGetErrorName(code, byref(text))
        return text.value.decode()

    def call(self, name, *arguments):
        code = getattr(self._lib, name)(*arguments)
        if code:
            raise DriverError(f"{name}: {self._name(code)}")

    def use(self):
        """Every thread that talks to the GPU must call this once."""
        self.call("cuCtxSetCurrent", self.context)

    # ---- facts --------------------------------------------------------------------------------------------------

    def name(self):
        text = ctypes.create_string_buffer(100)
        self.call("cuDeviceGetName", text, 99, self.device)
        return text.value.decode()

    def driver_version(self):
        n = c_int()
        self.call("cuDriverGetVersion", byref(n))
        return n.value

    def attribute(self, number):
        n = c_int()
        self.call("cuDeviceGetAttribute", byref(n), number, self.device)
        return n.value

    def memory(self):
        """(free, total) in bytes."""
        left, total = c_size_t(), c_size_t()
        self.call("cuMemGetInfo_v2", byref(left), byref(total))
        return left.value, total.value

    # ---- kernels ------------------------------------------------------------------------------------------------

    def load(self, images, ptx):
        """Load the first of `images` that fits this GPU: machine code, or PTX that the driver compiles now.

        `ptx` is the text of any version. It says which parameters the kernels take. Returns the number of the image.
        """
        self.types, self._kernels, problems = declared_types(ptx), {}, []
        for i, image in enumerate(images):
            module, log = c_void_p(), ctypes.create_string_buffer(8192)
            options = (c_int * 2)(5, 6)  # the buffer for error messages and its size
            values = (c_void_p * 2)(ctypes.addressof(log), len(log))
            code = self._lib.cuModuleLoadDataEx(byref(module), image + b"\0", 2, options, values)
            if not code:
                for name in self.types:
                    self._kernels[name] = c_void_p()
                    self.call("cuModuleGetFunction", byref(self._kernels[name]), module, name.encode())
                return i
            problems.append(f"{self._name(code)} {log.value.decode(errors='replace')}".strip())
        raise DriverError("no version of the kernels fits this GPU: " + "; ".join(problems))

    def launch(self, kernel, grid, block, *arguments, stream=None):
        """Run a kernel. grid and block are pairs, or numbers when there is one dimension."""
        types = self.types[kernel]
        assert len(arguments) == len(types), kernel
        values = [t(a) for t, a in zip(types, arguments)]
        pointers = (c_void_p * len(values))(*map(ctypes.addressof, values))
        gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
        bx, by = block if isinstance(block, tuple) else (block, 1)
        self.call("cuLaunchKernel", self._kernels[kernel], gx, gy, 1, bx, by, 1, 0, stream, pointers, None)

    # ---- memory -------------------------------------------------------------------------------------------------

    def allocate(self, n_bytes):
        """The address of new memory on the GPU. The size is rounded up, so that zero is allowed."""
        p = c_uint64()
        self.call("cuMemAlloc_v2", byref(p), max(int(n_bytes), 16))
        return p.value

    def free(self, *addresses):
        for p in addresses:
            self.call("cuMemFree_v2", p)

    def pinned(self, n, dtype=np.uint8):
        """An array in host memory that the GPU can reach by itself. Give it back with free_pinned."""
        p, dtype = c_void_p(), np.dtype(dtype)
        n_bytes = max(int(n) * dtype.itemsize, 16)
        self.call("cuMemHostAlloc", byref(p), n_bytes, 2)  # 2: with an address on the GPU's side
        return np.frombuffer((ctypes.c_uint8 * n_bytes).from_address(p.value), dtype, int(n))

    def free_pinned(self, *arrays):
        for a in arrays:
            self.call("cuMemFreeHost", a.ctypes.data)

    def address(self, pinned):
        """Where the GPU finds a pinned array."""
        p = c_uint64()
        self.call("cuMemHostGetDevicePointer_v2", byref(p), pinned.ctypes.data, 0)
        return p.value

    def copy_in(self, to, array, stream=None):
        """Host to device. Pinned memory is read later, so it must not change until the stream gets there."""
        if array.nbytes:
            self.call("cuMemcpyHtoDAsync_v2", to, array.ctypes.data, array.nbytes, stream)

    def copy_out(self, array, address, stream=None):
        if array.nbytes:
            self.call("cuMemcpyDtoHAsync_v2", array.ctypes.data, address, array.nbytes, stream)

    def upload(self, array):
        """New device memory with the contents of an array."""
        p = self.allocate(array.nbytes)
        self.copy_in(p, array)
        self.wait()
        return p

    def download(self, address, n, dtype):
        out = np.empty(n, dtype)
        self.copy_out(out, address)
        self.wait()
        return out

    # ---- order --------------------------------------------------------------------------------------------------

    def stream(self):
        """A queue of work. Streams run side by side, and None is a stream too."""
        s = c_void_p()
        self.call("cuStreamCreate", byref(s), 1)  # 1: independent of the stream None
        return s

    def event(self):
        e = c_void_p()
        self.call("cuEventCreate", byref(e), 1)  # 1: sleep while waiting
        return e

    def drop(self, *events):
        for e in events:
            self.call("cuEventDestroy_v2", e)

    def record(self, event, stream=None):
        self.call("cuEventRecord", event, stream)

    def wait(self, event=None):
        """Until the GPU has reached an event, or done everything. An event that was never recorded has passed."""
        self.call("cuEventSynchronize", event) if event else self.call("cuCtxSynchronize")

    def follow(self, stream, event):
        """Let a stream wait for an event of another stream, without the CPU."""
        self.call("cuStreamWaitEvent", stream, event, 0)

    def seconds(self, first, second):
        """Between two events that have passed."""
        ms = c_float()
        self.call("cuEventElapsedTime", byref(ms), first, second)
        return ms.value / 1000
