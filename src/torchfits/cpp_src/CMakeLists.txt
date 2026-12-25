cmake_minimum_required(VERSION 3.21)
project(torchfits_cpp)

# The native sources include no torch/ATen header (tensors cross the Python
# boundary as DLPack capsules), so the language level is the project's own.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler optimization
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# Source coverage — opt-in via CMake option.
#   CMAKE_ARGS="-DTORCHFITS_COVERAGE=ON" pip install --no-build-isolation .
# Instruments the extension and the torch-free core. -O0 keeps line counts
# meaningful: gcov attributes every statement the optimiser kept, and inlining
# merges lines silently.
# ---------------------------------------------------------------------------
option(TORCHFITS_COVERAGE "Instrument C/C++ sources and link the gcov runtime" OFF)
set(_TORCHFITS_COVERAGE_COMPILE_OPTIONS "")
set(_TORCHFITS_COVERAGE_LINK_OPTIONS "")
if(TORCHFITS_COVERAGE)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR
            "TORCHFITS_COVERAGE needs GCC or Clang (gcov/llvm-cov); "
            "found ${CMAKE_C_COMPILER_ID}")
    endif()
    # Applied per target below, not directory-wide: the bundled nanobind-static
    # is third-party code and would otherwise flood every gcov report.
    # -fprofile-update=atomic: the pool and tile-parallel code bump the same
    # counters from several threads; without it the counts race (gcovr then
    # reads negative or absurd hit values and aborts the report).
    set(_TORCHFITS_COVERAGE_COMPILE_OPTIONS --coverage -fprofile-update=atomic -O0 -g)
    set(_TORCHFITS_COVERAGE_LINK_OPTIONS --coverage)
    message(STATUS
        "Coverage: C/C++ instrumented with --coverage (optimisation pinned to -O0)")
endif()

# Enable IPO/LTO when available (portable opt-in)
include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT IPO_ERROR)
if(IPO_SUPPORTED AND NOT TORCHFITS_COVERAGE)
    # LTO runs after instrumentation and folds away counters; gcov data from an
    # LTO build under-reports badly, so coverage always builds without it.
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
elseif(IPO_SUPPORTED)
    message(STATUS "IPO/LTO disabled for coverage instrumentation")
else()
    message(STATUS "IPO/LTO not supported: ${IPO_ERROR}")
endif()

# ---------------------------------------------------------------------------
# Profile-Guided Optimization (PGO) — opt-in via CMake option.
# Two-step build:
#   1. cmake -DTORCHFITS_PGO=generate ... && make  (run representative workload)
#   2. cmake -DTORCHFITS_PGO=use ...    && make  (rebuild with profile data)
# ---------------------------------------------------------------------------
set(TORCHFITS_PGO "off" CACHE STRING "PGO mode: off, generate, or use")
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    if(TORCHFITS_PGO STREQUAL "generate")
        add_compile_options(-fprofile-generate)
        message(STATUS "PGO: generating profile data")
    elseif(TORCHFITS_PGO STREQUAL "use")
        add_compile_options(-fprofile-use -fprofile-correction)
        message(STATUS "PGO: using profile data")
    endif()
endif()

# ---------------------------------------------------------------------------
# Finite-math-only — opt-in via CMake option.
# Assumes no NaN/Inf, enabling more aggressive vectorization and FMA fusion.
# UNSAFE for code that relies on NaN sentinel semantics (e.g., FITS null values).
# Only enable for benchmarks or when you know your codepath is NaN-free.
# ---------------------------------------------------------------------------
option(TORCHFITS_FINITE_MATH_ONLY "Assume no NaN/Inf (UNSAFE with null sentinels)" OFF)
if(TORCHFITS_FINITE_MATH_ONLY AND NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    add_compile_options(-ffinite-math-only)
    message(STATUS "WARNING: -ffinite-math-only enabled — NaN sentinel codepaths will break")
endif()

# Enable SIMD optimizations for all native targets
# Note: For wheels, avoid -march=native. Using reasonable baselines.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    # SSSE3 (pshufb) backs the SIMD byte-swap of big-endian image and table
    # data (internal_utils.h). Every x86_64 build therefore requires an SSSE3
    # CPU, which is also what modern PyTorch wheels assume.
    add_compile_options(-mssse3)
    message(STATUS "Enabled x86_64 optimizations (SSSE3)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    # ARM64 implies NEON, -O3 handles vectorization well.
    # On Apple Silicon, -mcpu=native ensures correct scheduling for M-series.
    # This assumes building on M1+ for M1+ target (standard for macOS wheels).
    if(APPLE)
       message(STATUS "Enabled Native Apple Silicon optimizations")
    else()
       message(STATUS "Enabled ARM64 optimizations")
    endif()
endif()


# Add environment prefix to search path (important for pixi/conda)
if(DEFINED ENV{PREFIX})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{PREFIX}")
    message(STATUS "Added environment prefix to CMAKE_PREFIX_PATH: $ENV{PREFIX}")
endif()

# Find required packages
# In pixi/conda packaging builds, ensure Python comes from the host prefix.
if(DEFINED ENV{PREFIX} AND EXISTS "$ENV{PREFIX}/bin/python")
    set(Python_ROOT_DIR "$ENV{PREFIX}" CACHE PATH "Python root directory" FORCE)
    set(Python_EXECUTABLE "$ENV{PREFIX}/bin/python" CACHE FILEPATH "Python executable" FORCE)
endif()
set(Python_FIND_STRATEGY LOCATION)
# SKBUILD_SABI_COMPONENT is Development.SABIModule when wheel.py-api asks for
# the stable ABI (CPython >= 3.12): the extensions are then abi3 and one wheel
# per platform serves every later CPython.
find_package(Python COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)

# Find nanobind
# Detect the installed nanobind package and import it into CMake
# For pixi builds, nanobind is in the build environment, not host environment
if(DEFINED ENV{BUILD_PREFIX})
    # In pixi build environment, use build prefix python for nanobind detection
    set(NANOBIND_PYTHON_EXECUTABLE "$ENV{BUILD_PREFIX}/bin/python")
    message(STATUS "Using build environment Python for nanobind: ${NANOBIND_PYTHON_EXECUTABLE}")
else()
    # Normal development environment
    set(NANOBIND_PYTHON_EXECUTABLE "${Python_EXECUTABLE}")
endif()

execute_process(
  COMMAND "${NANOBIND_PYTHON_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
  ERROR_QUIET
)

if(nanobind_ROOT)
    message(STATUS "Found nanobind cmake directory: ${nanobind_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH ${nanobind_ROOT})
else()
    # Fallback: try to find nanobind via Python import in build environment
    execute_process(
        COMMAND "${NANOBIND_PYTHON_EXECUTABLE}" -c "import nanobind; print(nanobind.cmake_dir())"
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
        ERROR_QUIET
    )
    if(nanobind_ROOT)
        message(STATUS "Found nanobind via Python import: ${nanobind_ROOT}")
        list(APPEND CMAKE_PREFIX_PATH ${nanobind_ROOT})
    endif()
endif()

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('purelib'))"
    OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(nanobind CONFIG REQUIRED)

message(DEBUG "torchfits: Python_EXECUTABLE=${Python_EXECUTABLE}")
message(DEBUG "torchfits: Python_VERSION=${Python_VERSION}")
message(DEBUG "torchfits: NANOBIND_PYTHON_EXECUTABLE=${NANOBIND_PYTHON_EXECUTABLE}")
message(DEBUG "torchfits: nanobind_DIR=${nanobind_DIR}")
message(DEBUG "torchfits: nanobind_ROOT=${nanobind_ROOT}")

# Identity of the torch-free core, stamped into the core, into _core, and into
# _C. The three must agree at runtime: a wheel built by a half-finished build
# can leave a stale libtorchfits_core beside a fresh _C, and the failure mode
# for that is a segfault deep inside the core rather than an import error.
string(TIMESTAMP _TORCHFITS_BUILD_STAMP "%Y-%m-%dT%H:%M:%SZ" UTC)
string(REPLACE ";" ":" _TORCHFITS_BUILD_DIR "${CMAKE_BINARY_DIR}")
set(TORCHFITS_CORE_BUILD_ID
    "torchfits-core/1 build=${_TORCHFITS_BUILD_STAMP} type=${CMAKE_BUILD_TYPE} dir=${_TORCHFITS_BUILD_DIR}")
message(STATUS "torchfits: core build id = ${TORCHFITS_CORE_BUILD_ID}")

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# rawlight reads and writes the files. It is written in Rust, and has the
# functions of CFITSIO that the sources here call (compat/README.md in it).
# cargo builds it into one shared library, which exports these functions and
# nothing else, and which all native targets link.
# ---------------------------------------------------------------------------
get_filename_component(TORCHFITS_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(RAWLIGHT_SOURCE_DIR "${TORCHFITS_REPO_ROOT}/extern/rawlight")
# An sdist has the source of rawlight, and never needs the network.
if(EXISTS "${TORCHFITS_REPO_ROOT}/.git")
    execute_process(COMMAND bash "${TORCHFITS_REPO_ROOT}/extern/vendor.sh" COMMAND_ERROR_IS_FATAL ANY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TORCHFITS_REPO_ROOT}/extern/VERSIONS.txt")
endif()
if(NOT EXISTS "${RAWLIGHT_SOURCE_DIR}/compat/Cargo.toml")
    message(FATAL_ERROR
        "There is no source of rawlight in ${RAWLIGHT_SOURCE_DIR}. Use a git checkout or a release sdist of torchfits")
endif()
find_program(CARGO_EXECUTABLE cargo PATHS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(_rawlight_dir "${CMAKE_BINARY_DIR}/rawlight")
# The compilers of conda set this variable. cargo then puts the results into a folder with the name of the target.
if(DEFINED ENV{CARGO_BUILD_TARGET})
    string(APPEND _rawlight_dir "/$ENV{CARGO_BUILD_TARGET}")
endif()
set(_rawlight_library
    "${_rawlight_dir}/release/${CMAKE_SHARED_LIBRARY_PREFIX}rawlight_compat${CMAKE_SHARED_LIBRARY_SUFFIX}")
# This runs at every build, because only cargo knows whether something changed. The folder in which it runs tells cargo
# where the crates are.
add_custom_target(rawlight_build
    COMMAND "${CARGO_EXECUTABLE}" build --release --locked --package rawlight-compat --lib
            --target-dir "${CMAKE_BINARY_DIR}/rawlight"
    WORKING_DIRECTORY "${RAWLIGHT_SOURCE_DIR}"
    BYPRODUCTS "${_rawlight_library}"
    USES_TERMINAL
    VERBATIM
)
add_library(rawlight SHARED IMPORTED)
set_target_properties(rawlight PROPERTIES
    IMPORTED_LOCATION "${_rawlight_library}"
    INTERFACE_INCLUDE_DIRECTORIES "${RAWLIGHT_SOURCE_DIR}/compat/include;${RAWLIGHT_SOURCE_DIR}/include"
)
add_dependencies(rawlight rawlight_build)

# Source files
set(SOURCES
    bindings.cpp
    fits_bindings.cpp
    fits_file.cpp
    image_read.cpp
    table_bindings.cpp
    table_ops.cpp
    table_reader_ascii.cpp
    table_reader_rows.cpp
    table_reader_filter.cpp
    table_reader_layout.cpp
    table_reader_read.cpp
    table_reader_vla.cpp
    ztable.cpp
)

# A dlopen'd Python extension is an MH_BUNDLE, and dyld does not expand
# $ORIGIN in a bundle's LC_RPATH. @loader_path is the token that resolves
# against the image carrying the dependency; on ELF the equivalent is $ORIGIN.
if(APPLE)
    set(TORCHFITS_SIBLING_RPATH "@loader_path")
else()
    set(TORCHFITS_SIBLING_RPATH "\$ORIGIN")
endif()

# A source build in a conda or pixi environment whose C++ compiler comes from
# outside it (a cluster's gcc module, the system compiler) links that
# compiler's libstdc++. The loader looks for libstdc++.so.6 beside the
# extension, then in the system directories, so a metadata call (which loads
# the core without importing torch) found an older system copy and failed with
# "GLIBCXX_3.4.30 not found" (narval, gcc 12.3, 2026-12-13). The environment's
# own libstdc++ is the one torch loads and is at least as new as any compiler
# it ships with: search its directory after the extension's own.
if(NOT APPLE AND NOT WIN32 AND DEFINED ENV{CONDA_PREFIX})
    set(_torchfits_env "$ENV{CONDA_PREFIX}")
    set(_torchfits_env_lib "${_torchfits_env}/lib")
    cmake_path(IS_PREFIX _torchfits_env "${CMAKE_CXX_COMPILER}" NORMALIZE
        _torchfits_compiler_in_env)
    if(EXISTS "${_torchfits_env_lib}/libstdc++.so.6" AND NOT _torchfits_compiler_in_env)
        string(APPEND TORCHFITS_SIBLING_RPATH ";${_torchfits_env_lib}")
        message(STATUS "C++ compiler outside $CONDA_PREFIX: libstdc++ from "
            "${_torchfits_env_lib} (RUNPATH)")
    endif()
endif()

# ---------------------------------------------------------------------------
# libtorchfits_core -- inspection, the metadata cache, and the thread pool,
# shared by both modules, so that there is one cache and one pool in a process.
# _core loads without torch, _C needs it.
#
# No native target links a Torch target or includes an ATen/torch header; the
# guard after the _C target turns that from a convention into a build error.
# ---------------------------------------------------------------------------
add_library(torchfits_core SHARED
    core/fits_core.cpp
    core/image.cpp
    core/metadata_api.cpp
    core/parallel.cpp
    core/progress.cpp
)

target_include_directories(torchfits_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(torchfits_core PUBLIC rawlight PRIVATE Threads::Threads)
target_compile_definitions(torchfits_core PRIVATE
    TORCHFITS_CORE_BUILDING=1
    TORCHFITS_CORE_BUILD_ID="${TORCHFITS_CORE_BUILD_ID}"
)
target_compile_features(torchfits_core PRIVATE cxx_std_20)

# IPO/LTO is deliberately off here. LTO is free to internalize a symbol the
# extension still needs to bind against, and the failure would only show up as
# an import-time "undefined symbol". The core does almost no arithmetic, so
# there is nothing for it to lose.
set_target_properties(torchfits_core PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    CXX_VISIBILITY_PRESET default
    MACOSX_RPATH ON
    INSTALL_RPATH "${TORCHFITS_SIBLING_RPATH}"
    BUILD_WITH_INSTALL_RPATH ON
)

# The _core module: the same library with nanobind/Python on top. No ATen.
nanobind_add_module(_core STABLE_ABI NB_STATIC core/core_bindings.cpp)
target_link_libraries(_core PRIVATE torchfits_core)
target_compile_features(_core PRIVATE cxx_std_20)
target_compile_definitions(_core PRIVATE TORCHFITS_CORE_BUILD_ID="${TORCHFITS_CORE_BUILD_ID}")
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    target_compile_options(_core PRIVATE -O3 -fno-semantic-interposition)
endif()
set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    MACOSX_RPATH ON
    INSTALL_RPATH "${TORCHFITS_SIBLING_RPATH}"
    BUILD_WITH_INSTALL_RPATH ON
)

# Create python binding module. Like the core, it includes no torch/ATen header
# and links no Torch target: decoded buffers leave as DLPack capsules that
# torch's Python API adopts (native_py.h), so the extension is independent of
# the installed PyTorch's C++ ABI.
nanobind_add_module(_C STABLE_ABI NB_STATIC ${SOURCES})

if(CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    # nanobind defaults its module sources to -Os. Keep these options after
    # nanobind_add_module so the final effective _C optimization remains -O3.
    target_compile_options(_C PRIVATE -O3 -fno-semantic-interposition -fvisibility=hidden)
endif()

set_target_properties(_C PROPERTIES
    MACOSX_RPATH ON
    INSTALL_RPATH "${TORCHFITS_SIBLING_RPATH}"
    BUILD_WITH_INSTALL_RPATH ON
)

target_link_libraries(_C PRIVATE torchfits_core)

# No Torch target may appear in any native target's link interface. Without
# this check a future `target_link_libraries(... torch)` would silently tie the
# wheel to one PyTorch C++ ABI again (and make `import torchfits._core` load
# libtorch).
foreach(_torchfits_target IN ITEMS torchfits_core _core _C)
    get_target_property(_TARGET_LINK_LIBS ${_torchfits_target} LINK_LIBRARIES)
    foreach(_lib IN LISTS _TARGET_LINK_LIBS)
        if(_lib MATCHES "^(torch|torch_python|torch_cpu|c10|caffe2)$|^(Torch|torch|caffe2)::|(^|/)lib(torch|torch_python|torch_cpu|c10)\\.")
            message(FATAL_ERROR
                "${_torchfits_target} must stay torch-free, but it links '${_lib}'")
        endif()
    endforeach()
endforeach()

# Compiler flags
target_compile_definitions(_C PRIVATE VERSION_INFO="")
target_compile_features(_C PRIVATE cxx_std_20)

# Build identity. _C records the core's id so a mismatched pair fails loudly at
# import (torchfits/__init__.py) instead of crossing an ABI boundary quietly.
target_compile_definitions(_C PRIVATE TORCHFITS_CORE_BUILD_ID="${TORCHFITS_CORE_BUILD_ID}")

# Install the compiled module
if(SKBUILD)
    # scikit-build-core (wheels): install to the package directory
    install(TARGETS _C _core torchfits_core DESTINATION torchfits)
    install(PROGRAMS "${_rawlight_library}" DESTINATION torchfits)
else()
    # Bare-cmake installs (conda packages via pixi-build-cmake / rattler-build)
    # skip scikit-build-core, so mirror its wheel layout: the compiled
    # extension and the pure-Python package land in the active Python's
    # site-packages.
    set(_TORCHFITS_PYEXE "")
    if(EXISTS "${CMAKE_INSTALL_PREFIX}/bin/python")
        set(_TORCHFITS_PYEXE "${CMAKE_INSTALL_PREFIX}/bin/python")
    elseif(NANOBIND_PYTHON_EXECUTABLE)
        set(_TORCHFITS_PYEXE "${NANOBIND_PYTHON_EXECUTABLE}")
    endif()
    if(_TORCHFITS_PYEXE)
        execute_process(
            COMMAND "${_TORCHFITS_PYEXE}" -c
                    "import sysconfig; print(sysconfig.get_paths()['purelib'])"
            OUTPUT_VARIABLE _TORCHFITS_PURELIB
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(_TORCHFITS_PURELIB)
            install(TARGETS _C _core torchfits_core DESTINATION "${_TORCHFITS_PURELIB}/torchfits")
            install(PROGRAMS "${_rawlight_library}" DESTINATION "${_TORCHFITS_PURELIB}/torchfits")
            get_filename_component(_TORCHFITS_PKG_DIR
                "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
            install(
                DIRECTORY "${_TORCHFITS_PKG_DIR}"
                DESTINATION "${_TORCHFITS_PURELIB}"
                FILES_MATCHING
                PATTERN "*.py"
                PATTERN "py.typed"
                PATTERN "cpp_src" EXCLUDE
            )
            # Console script (wheels get it from scikit-build-core entry
            # points; bare-cmake conda installs need it written out).
            get_filename_component(_TORCHFITS_BINDIR
                "${_TORCHFITS_PURELIB}/../../../bin" ABSOLUTE)
            file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/torchfits-cli"
                "#!/bin/sh\nexec \"${_TORCHFITS_BINDIR}/python\" -c 'from torchfits.cli.main import main; main()' \"\$@\"\n")
            install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/torchfits-cli"
                DESTINATION "${_TORCHFITS_BINDIR}" RENAME torchfits)
            message(STATUS "torchfits: bare-cmake install into ${_TORCHFITS_PURELIB}")
        else()
            message(WARNING "torchfits: could not locate site-packages; extension only")
        endif()
    else()
        message(WARNING "torchfits: no Python executable found; extension only")
    endif()
endif()

# ---------------------------------------------------------------------------
# Coverage instrumentation for torchfits' own targets.
# Kept out of the directory scope so bundled third-party code (nanobind) stays
# uninstrumented.
# ---------------------------------------------------------------------------
if(TORCHFITS_COVERAGE)
    foreach(_torchfits_cov_target IN ITEMS torchfits_core _core _C)
        if(TARGET ${_torchfits_cov_target})
            target_compile_options(${_torchfits_cov_target} PRIVATE
                ${_TORCHFITS_COVERAGE_COMPILE_OPTIONS})
            target_link_options(${_torchfits_cov_target} PRIVATE
                ${_TORCHFITS_COVERAGE_LINK_OPTIONS})
        endif()
    endforeach()
endif()
