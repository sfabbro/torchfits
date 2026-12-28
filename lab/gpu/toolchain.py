"""Compiles everything that the package contains. This happens here, so the machine with the GPU needs no compiler.

NVRTC, NVIDIA's compiler as a library, comes from PyPI and works without a GPU: pip install nvidia-cuda-nvrtc-cu12.
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import translate

HERE = Path(__file__).resolve().parent
INCLUDE = HERE.parents[1] / "rust/tiles/include"
BUILD = HERE / "build"

# NVRTC has no system headers. This is all that the kernels need of <stdint.h>.
STDINT = """
typedef signed char int8_t; typedef unsigned char uint8_t; typedef short int16_t; typedef unsigned short uint16_t;
typedef int int32_t; typedef unsigned int uint32_t; typedef long long int64_t; typedef unsigned long long uint64_t;
"""

# Every x86 processor of the last ten years runs the first one, and the second needs AVX-512.
CPU_BUILDS = {
    "avx2": ["gcc", "-march=x86-64-v3"],
    "avx512": ["gcc", "-march=x86-64-v4", "-mprefer-vector-width=512"],
    "aarch64": ["aarch64-linux-gnu-gcc"],
}


class NoCompiler(RuntimeError):
    """NVRTC is not installed here."""


def nvrtc():
    """The NVRTC library, from $NVRTC, from the running Python, or from an environment in gpu/.venv."""
    folders = [*map(Path, sys.path), *HERE.glob(".venv/lib/python*/site-packages")]
    found = [p for f in folders for p in sorted(f.glob("nvidia/cuda_nvrtc/lib*/libnvrtc.so.*"))]
    path = os.environ.get("NVRTC") or next(iter(found), None)
    if path is None:
        raise NoCompiler("NVRTC not found. Install it with: pip install nvidia-cuda-nvrtc-cu12==12.1.105")
    return ctypes.CDLL(str(path))


def compile_kernels(architecture, *options):
    """kernels.cu as (PTX, machine code). For a virtual architecture like compute_70 there is no machine code."""
    lib, program, size = nvrtc(), ctypes.c_void_p(), ctypes.c_size_t()
    headers = {
        "tables.h": (HERE / "tables.h").read_text(),
        "kernels.h": (INCLUDE / "kernels.h").read_text(),
        "stdint.h": STDINT,
    }

    def strings(values):
        return (ctypes.c_char_p * len(values))(*[v.encode() for v in values])

    def output(name):
        if getattr(lib, f"nvrtcGet{name}Size")(program, ctypes.byref(size)) or not size.value:
            return None
        text = ctypes.create_string_buffer(size.value)
        getattr(lib, f"nvrtcGet{name}")(program, text)
        return text.raw

    source = (HERE / "kernels.cu").read_text().encode()
    lib.nvrtcCreateProgram(
        ctypes.byref(program), source, b"kernels.cu", len(headers), strings(headers.values()), strings(headers)
    )
    # Without --fmad=false the compiler fuses multiplications and additions, which breaks the contract.
    options = strings([f"--gpu-architecture={architecture}", "-std=c++17", "--fmad=false", *options])
    failed = lib.nvrtcCompileProgram(program, len(options), options)
    log = (output("ProgramLog") or b"").rstrip(b"\0\n").decode()
    if failed or log:
        raise RuntimeError(f"kernels.cu does not compile cleanly for {architecture}:\n{log}")
    return output("PTX").rstrip(b"\0"), None if architecture.startswith("compute") else output("CUBIN")


def _run(command):
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(" ".join(map(str, command)) + "\n" + done.stderr)


def cpu_library(name):
    """cells.c, the planner and the CPU route, for one kind of processor."""
    BUILD.mkdir(exist_ok=True)
    out = BUILD / f"cells-{name}.so"
    flags = "-std=c17 -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra -Werror -fPIC -shared".split()
    _run([*CPU_BUILDS[name], *flags, f"-I{INCLUDE}", "-o", out, HERE / "cells.c"])
    return out


def emulator(checked=False, compiled=False):
    """emulate.cpp, a stand-in for the NVIDIA driver that runs the kernels on the CPU.

    `checked` adds a memory checker. `compiled` runs what NVRTC makes of the kernels, and not their source.
    """
    BUILD.mkdir(exist_ok=True)
    out = BUILD / f"libcuda-emulated{'-compiled' * compiled}{'-checked' * checked}.so"
    flags = "-std=c++17 -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared -fvisibility=hidden".split()
    flags += "-g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all".split() if checked else ["-O2"]
    if compiled:
        source = out.with_suffix(".inc")
        source.write_text(translate.translate(compile_kernels("sm_90")[0]))
        flags += ["-fwrapv", f'-DKERNELS="{source}"']
    _run(["g++", *flags, f"-I{INCLUDE}", "-o", out, HERE / "emulate.cpp"])
    return out
