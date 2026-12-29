"""The programs in examples/open_images and rust/examples run as their first lines say, and what they print is right."""

import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import torchfits

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES, RUST = ROOT / "examples/open_images", ROOT / "rust"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs a command in an empty folder, and gives what it prints."""
    here = [str(Path(torchfits.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, here)))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # Threads of PyTorch wait long for each other on a busy machine.

    def run(*command, fails=False, folder=tmp_path):
        limit = 1800 if command[0] == "cargo" else 300  # a first build on a busy machine
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=limit)
        assert (done.returncode != 0) == fails, done.stdout + done.stderr
        return done.stderr if fails else done.stdout

    return run


@pytest.fixture
def python(run):
    return lambda name, *arguments: run(sys.executable, EXAMPLES / name, *arguments)


def test_look_at_a_file(python):
    found = python("look_at_a_file.py")
    assert "HDU 1 is an image of shape (800, 800)\nand type float32." in found and "CRVAL1   150.0" in found
    found = python("look_at_a_file.py", "made-up-sky/field-0.fits", "MASK")
    assert "HDU 2 is an image of shape (800, 800)\nand type int32." in found
    assert found.endswith("The 64 x 64 pixels from (368, 368) on\nhave the median 0.\n")


def test_cutouts_for_a_catalog(python, tmp_path, monkeypatch):
    """Each cutout is what its row says, and each object that an image has got one, with the object in its middle."""
    fits = pytest.importorskip("astropy.io.fits")
    monkeypatch.syspath_prepend(EXAMPLES)
    import made_up_sky

    found = python("cutouts_for_a_catalog.py")
    assert found.startswith("cutouts.fits: 915 cutouts of 1500 objects.\n93 of them have missing pixels.\n")
    cutouts, table = fits.getdata(tmp_path / "cutouts.fits"), fits.getdata(tmp_path / "cutouts.fits", 1)
    with open(tmp_path / "made-up-sky/catalog.csv") as file:
        catalog = np.array([[float(row[name]) for name in ("ra", "dec", "label")] for row in csv.DictReader(file)])
    ra, dec, label = catalog.T
    assert (table["label"] == label[table["row"]]).all()
    has_it = np.zeros(len(ra), bool)
    for number, center in enumerate(made_up_sky.CENTERS):
        x, y = made_up_sky.pixels_of(ra, dec, center)
        has_it |= (np.minimum(x, y) > -0.5) & (np.maximum(x, y) < made_up_sky.SIDE - 0.5)
        path = f"made-up-sky/field-{number}.fits"
        here = table["image"] == path
        pixels = np.pad(fits.getdata(tmp_path / path, "SCI"), 32, constant_values=np.nan)
        for cutout, row in zip(cutouts[here], table[here]):
            assert np.array_equal(cutout, pixels[row["y"] :, row["x"] :][:64, :64], equal_nan=True)
            assert abs(row["y"] - y[row["row"]]) <= 0.5 >= abs(row["x"] - x[row["row"]])
    assert np.array_equal(table["row"], np.flatnonzero(has_it))


@pytest.mark.parametrize("start", ["fork", "spawn"])
def test_train(python, start):
    found = python("train.py", "--start", start, "--epochs", "2")
    right = re.findall(r"^epoch \d: (\d+)% of 208 objects are right$", found, re.M)
    assert len(right) == 2 and int(right[-1]) >= 90


def test_train_with_the_list_of_a_catalog(python, tmp_path):
    """From positions on the sky to a training, on images without masks, with the names that columns often have."""
    table = pytest.importorskip("astropy.table").Table
    python("made_up_sky.py")
    sky = table.read(tmp_path / "made-up-sky/catalog.csv")
    kind = np.array(["STAR", "GALAXY"])[sky["label"]]
    table({"RA": sky["ra"], "DEC": sky["dec"], "CLASS": kind}).write(tmp_path / "catalog.fits")
    options = *("--hdu", "SCI", "--ra", "RA", "--dec", "DEC", "--keep", "CLASS", "--out", "list.csv"), "catalog.fits"
    images = [f"made-up-sky/field-{number}.fits" for number in range(3)]
    assert python("cutouts_for_a_catalog.py", *options, *images) == "list.csv: 915 of 1500 objects\n"
    found = python("train.py", "list.csv", "--hdu", "SCI", "--label", "CLASS")
    right = re.findall(r": (\d+)% of 183 objects are right$", found, re.M)
    assert len(right) == 3 and int(right[-1]) >= 80


def test_whole_image(python, tmp_path, monkeypatch):
    """Its pieces fit together without seams, and nearly all stars of the image are in its table, at their places."""
    torch, fits = pytest.importorskip("torch"), pytest.importorskip("astropy.io.fits")
    monkeypatch.syspath_prepend(EXAMPLES)
    import made_up_sky
    import whole_image

    assert re.fullmatch(r"score\.fits: 800 x 800 pixels\nfound\.fits: \d+ rows\n", python("whole_image.py"))
    scores, found = fits.getdata(tmp_path / "score.fits"), fits.getdata(tmp_path / "found.fits")
    with torchfits.open_image(tmp_path / "made-up-sky/whole.fits.fz") as image, torch.no_grad():
        pixels = image.read()
        whole = whole_image.filter_for_stars()((pixels - pixels.median())[None, None])[0, 0].numpy()
    assert fits.getheader(tmp_path / "score.fits")["CRVAL2"] == 2.2
    inner = np.s_[whole_image.MARGIN : -whole_image.MARGIN, whole_image.MARGIN : -whole_image.MARGIN]
    ratios = (scores[inner] / whole[inner])[scores[inner] > 5]  # one over the noise of the image
    assert len(ratios) > 1000 and np.ptp(ratios) < 1e-3

    rng = np.random.default_rng(7)  # as in the example
    rng.normal(size=(800, 800))
    stars = rng.uniform(0, 800, (300, 2))
    places = np.stack(made_up_sky.pixels_of(found["ra"], found["dec"], made_up_sky.CENTERS[0]), axis=1)
    assert np.allclose(places, np.stack((found["x"], found["y"]), axis=1) - 1, atol=1e-3)
    distances = np.linalg.norm(places[:, None] - stars, axis=2)
    assert 280 <= len(found) <= 300 and np.mean(distances.min(axis=1) < 1) > 0.95


def test_numpy_only(python):
    found = python("numpy_only.py")
    assert found == "The mean of 2000 cutouts: 0.47 in the middle,\nand 0.02 of noise around it\n"


def test_jax_cutouts(python):
    pytest.importorskip("jax")
    found = re.fullmatch(r"225 stars, float64: the largest error is (.*)%\n", python("jax_cutouts.py"))
    assert float(found[1]) < 2


def test_many_cutouts_from_slow_storage(python):
    first, second = (python("many_cutouts_from_slow_storage.py") for _ in range(2))
    assert first.startswith("No index yet: ") and first.endswith(second)
    size, of_one = (
        int(re.search(text, second)[1].replace(",", "")) for text in (r"\n([\d,]+) b", r"pixels: ([\d,]+) b")
    )
    assert of_one < size / 20


# Those in C and in Rust


@pytest.fixture
def cargo(run):
    if shutil.which("cargo") is None:
        pytest.skip("there is no cargo")

    def cargo(command):
        """A command as the documents have it, in the folder rust/. Without `--release`, the compiler is done sooner."""
        assert command.startswith("cargo ") and "--release" in command
        return run(*command.replace("--release", "--quiet").split(), folder=RUST)

    return cargo


@pytest.fixture
def like_rust(tmp_path):
    """An empty folder that looks like rust/ after `cargo build --release`."""
    for name in "compat", "examples", "tiles":
        (tmp_path / name).symlink_to(RUST / name)
    (tmp_path / "target").mkdir()
    built = Path(os.environ.get("CARGO_TARGET_DIR", RUST / "target"))
    (tmp_path / "target/release").symlink_to(built / "debug")


@pytest.mark.skipif(shutil.which("cc") is None, reason="there is no C compiler")
def test_cutouts_in_c(cargo, run, like_rust):
    """The commands in its first lines build it."""
    text = (ROOT / "rust/examples/c/cutouts.c").read_text()
    library, build = re.findall(r"^ \*     (cargo .*|cc (?:.*\\\n)*.*)$", text, re.M)
    cargo(library)
    run("sh", "-c", re.sub(r"\\\n \*", "", build) + " -Wall -Wextra -Werror")
    lines = run("./cutouts").splitlines()
    assert lines[0] == "made-up.fits, HDU 0: 2 axes, not compressed"
    assert lines[1:] == [
        "cutout at (0, 0): 4096 pixels with the mean 63",
        "cutout at (100, 200): 4096 pixels with the mean 363",
        "cutout at (280, 380): 400 pixels with the mean 679",
    ]
    assert (
        run("./cutouts", "nothing.fits", fails=True) == "open: nothing.fits: No such file or directory (os error 2)\n"
    )


@pytest.mark.skipif(shutil.which("cc") is None, reason="there is no C compiler")
def test_the_program_of_from_c(cargo, python, run, like_rust, tmp_path):
    """With the commands of the page."""
    python("made_up_sky.py")
    text = (ROOT / "rust/docs/from-c.md").read_text()
    program, printed = (re.search(rf"^```{name}\n(.*?)^```$", text, re.M | re.S)[1] for name in ("c", "text"))
    (tmp_path / "first.c").write_text(program)
    library, build = re.findall(r"^    (cargo .*|cc .*)$", text, re.M)[:2]
    cargo(library)
    run("sh", "-c", f"{build} -Wall -Wextra -Werror")
    assert run("./first") == printed


def test_look_in_rust(cargo):
    assert cargo("cargo run --release -p look").splitlines() == [
        "0 : an image, NAXISn = [30, 20]",
        "  EXPTIME = 90.5",
        "1 CATALOG: a table with 4 rows and 3 columns",
        "pixels: int16 [20, 30], mean 299.500000",
        "column ra: float64 [4], mean 151.500000",
        "column dec: float64 [4], mean 2.500000",
        "column label: int32 [4], mean 1.500000",
    ]
