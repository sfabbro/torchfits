torchfits source distribution
=============================

This source archive includes rawlight, which reads and writes the files, and
the Rust crates that it needs. The build takes a C++20 compiler, a C compiler,
Rust 1.88 or later, and the build dependencies listed in pyproject.toml. The
build needs no PyTorch. The runtime requirements live in project.dependencies.
With the build dependencies installed locally, this needs no network:

    python -m pip wheel --no-index --no-deps --no-build-isolation \
      /path/to/torchfits-VERSION.tar.gz

PyPI distributes prebuilt wheels. The GitHub Release also carries this source
archive for packagers.
