"""What the pages about open images say is so: their programs run and print what stands there, their tables and the
errors in them are right, and the reference has every function. The same for the documents of rust/ and lab/, whose links
nobody else checks."""

import gzip
import importlib.util
import lzma
import os
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

import torchfits
from torchfits import _native
from torchfits import image as images

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES, DOCS = ROOT / "examples/open_images", ROOT / "docs"
sys.path.insert(0, str(EXAMPLES))
import made_up_sky

NAMES = "open-images", "catalog-cutouts", "pixel-types", "slow-storage", "training-on-cutouts", "image-errors"
GUIDES = [DOCS / f"{name}.md" for name in NAMES]
NEXT = "=== the next program ===\n"
# Two pages read what these have made.
EXAMPLES_THAT_MAKE = {
    "cutouts_for_a_catalog.py": "cutouts.fits",
    "many_cutouts_from_slow_storage.py": "made-up-sky/one-tile.fits",
}


def blocks(page, language):
    """Each program of a page in this language, and what it prints, or None if the page does not say it."""
    found = re.findall(rf"^```{language}\n(.*?)^```$(?:\n\n^```text\n(.*?)^```$)?", page.read_text(), re.M | re.S)
    return [(program, printed or None) for program, printed in found]


def is_here(program):
    """Whether everything is installed that a program imports."""
    names = re.findall(r"^(?:from|import) (\w+)", program, re.M)
    return all(name in sys.modules or importlib.util.find_spec(name) for name in names)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """The files that the pages read, made as they say it."""
    folder = tmp_path_factory.mktemp("pages")
    made_up_sky.survey(folder / made_up_sky.FOLDER)
    return folder


@pytest.fixture
def run(folder, monkeypatch):
    here = [str(Path(torchfits.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, here)))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # Threads of PyTorch wait long for each other on a busy machine.
    monkeypatch.setenv("MPLBACKEND", "Agg")

    def run(*command):
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    return run


@pytest.mark.parametrize("page", [page for page in GUIDES if blocks(page, "python")], ids=lambda page: page.stem)
def test_the_programs_of_a_page(page, run, folder):
    """They run one after the other in one process, as somebody would copy them into one file."""
    pytest.importorskip("astropy")
    for example, makes in EXAMPLES_THAT_MAKE.items():
        if makes in page.read_text() and not (folder / makes).exists():
            run(sys.executable, EXAMPLES / example)
    programs = [(program, printed) for program, printed in blocks(page, "python") if is_here(program)]
    # The workers of a loader read this file again, and need only what stands outside of such an `if`.
    main, mark = 'if __name__ == "__main__":\n', f"    print({NEXT!r}, end='')\n"
    file = folder / f"{page.stem}.py"
    with file.open("w") as text:
        for program, _ in programs:
            text.write(main + mark + (program if main in program else textwrap.indent(program, "    ")) + "\n")
    outputs = run(sys.executable, file).split(NEXT)[1:]
    assert len(outputs) == len(programs)
    for (program, printed), output in zip(programs, outputs):
        assert printed is None or output == printed, program


def test_reference():
    spec = importlib.util.spec_from_file_location("reference", ROOT / "scripts/make_images_reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    assert reference.PAGE.read_text() == reference.page(), "run `python scripts/make_images_reference.py`"

    elsewhere = {"writer", "ImageWriter"}  # on the page about Core I/O
    public = {name.rpartition(".")[2] for name in reference.PUBLIC} - {"open_image"} | {"open"}
    assert public == set(images.__all__) - elsewhere and torchfits.open_image is images.open
    image = images.open(image_of("i2"), framework=None)
    for thing in image, images.Hdu(0, None, 1, "image", (), None, None):
        names = {name for name in dir(thing) if not name.startswith("_")} - {"count", "index"}
        attributes = re.findall(r"\*\*`(\w+)`\*\*", reference.body(thing.__doc__))
        assert names == {*reference.methods(type(thing)), *attributes}


# What the pages say about headers and errors.


def image_of(dtype, **cards):
    return made_up_sky.fits_of(((np.arange(100 * 120) % 125).reshape(100, 120).astype(dtype), cards))


@pytest.fixture
def table():
    """The rows of the table of types."""
    text = (DOCS / "pixel-types.md").read_text()
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in text.split("\n") if line.startswith("|")]
    assert rows[0] == ["BITPIX", "The header has", "`image.stored`", "`read()`", "`cutouts()`"]
    return rows[2:]


def test_the_table_of_types(table):
    whole, scaled = [{"BSCALE": 2, "BZERO": 3}, {"BZERO": 3}], [{"BSCALE": 0.5}, {"BZERO": 0.5}]
    meant = {
        "nothing else": [{}],
        "another BSCALE or BZERO, or BLANK": [*whole, *scaled, {"BLANK": 2}, {"BZERO": 32768, "BLANK": 2}],
        "BLANK, or BSCALE and BZERO that are whole numbers": [*whole, {"BLANK": 2}],
        "BSCALE or BZERO with a fraction": scaled,
        "anything": [{}, *whole, *scaled],
    }
    assert {row[0] for row in table} == {"8", "16", "32", "64", "-32", "-64"}
    for bitpix, header, *types_of in table:
        size = int(bitpix) // 8
        dtype = "u1" if size == 1 else f"i{size}" if size > 0 else f"f{-size}"
        number = re.fullmatch(r"BZERO = (-?\d+)", header)
        for cards in [{"BZERO": int(number[1])}] if number else meant[header]:
            image = torchfits.open_image(image_of(dtype, **cards), framework="numpy")
            found = image.stored(0).dtype, image.read().dtype, image.cutouts([(0, 0)], 2, 2).dtype
            assert [str(one) for one in found] == types_of, (bitpix, cards)


@pytest.mark.filterwarnings("error:.*ignoring", "error:.*the end of this packed file")
def test_errors(tmp_path, monkeypatch):
    """Each error of the page has the text that stands there."""
    fits = pytest.importorskip("astropy.io.fits")
    monkeypatch.chdir(tmp_path)
    page = (DOCS / "image-errors.md").read_text()

    def look(file, name="made.fits", **options):
        """An image of these bytes, or in the file with this name."""
        if file is not None:
            Path(name).write_bytes(file)
        return torchfits.open_image(name, **{"framework": "numpy", **options})

    plain, mask, line = (
        image_of("i2", EXTNAME="SCI"),
        image_of("i4"),
        made_up_sky.fits_of((np.arange(5, dtype="i2"), {})),
    )
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([])]).writeto("table.fits")

    def packed(name, most):
        """With large numbers, RICE_1 stores such noise as it is. Then the tables of two images are the same."""
        pixels = rng.integers(-most, most, (4, 512), "i2")
        image = fits.CompImageHDU(pixels, compression_type="RICE_1", tile_shape=(1, 512))
        fits.HDUList([fits.PrimaryHDU(), image]).writeto(name)
        return Path(name).read_bytes()

    rng = np.random.default_rng(3)
    rice, other, small = packed("rice.fits", 1 << 15), packed("other.fits", 1 << 15), packed("small.fits", 100)
    look(rice).save_index("rice.index")

    def damaged():
        file = bytearray(small)
        file[-2800:-1800] = b"\xff" * 1000  # So the numbers in these tiles are much longer than the tiles.
        look(bytes(file)).read()

    def changed():
        image = look(plain)
        Path("made.fits").write_bytes(mask)
        image.read()

    def without_a_free_descriptor():
        import resource

        limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        with open("made.fits") as file:
            resource.setrlimit(resource.RLIMIT_NOFILE, (file.fileno() + 1, limits[1]))
            try:
                look(None)
            finally:
                resource.setrlimit(resource.RLIMIT_NOFILE, limits)

    def is_closed():
        with look(plain) as image:
            return image

    def many(some, which):
        """One cutout from many images."""
        images.cutouts(some, which, [(0, 0)], 8, 8)

    halves = types.ModuleType("halves")  # a library that is like JAX without `jax_enable_x64`
    halves.from_dlpack = lambda tensor: np.from_dlpack(tensor).astype("f4")
    monkeypatch.setitem(sys.modules, "halves", halves)
    cases = {
        "No such file or directory": lambda: look(None, "nothing.fits"),
        "there is no FITS header at byte 0": lambda: look(b"<html>" * 1000),
        "… has packed the whole file, so unpack it first": lambda: look(lzma.compress(rice)),
        "… has packed the whole file, and it is damaged": lambda: look(gzip.compress(rice)[:-8] + bytes(8)),
        "… has packed the whole file, and nothing of it is there": lambda: look(gzip.compress(rice)[:20]),
        "the end of this packed file is missing, so nobody could check its content": lambda: look(
            gzip.compress(rice)[:-8]
        ),
        "the file ends at byte …, in the middle of the image": lambda: look(plain[:9000]).read(),
        "the file ends at byte …, before byte …": lambda: look(plain[:1000]),
        "the file ends after … HDUs, without an image": lambda: look(None, "table.fits"),
        "HDU … has no pixels": lambda: look(rice, hdu=0),
        "HDU … is not an image": lambda: look(None, "table.fits", hdu=1),
        'there is no image "…"': lambda: look(plain, hdu="DQ"),
        "the file ends after … HDUs, without HDU …": lambda: look(plain, hdu=3),
        "another HDU header at byte … could not be parsed": lambda: images.info(rice.replace(b"ZCMPTYPE", b"ZCMPTIPE")),
        "hdu should be a number counted from 0, a name, or a name and a version": lambda: look(plain, hdu=1.5),
        "Too many open files": without_a_free_descriptor,
        "… is not here to make tensors of the pixels": lambda: look(plain, framework="nothing").read(),
        "the module … has no from_dlpack": lambda: look(plain, framework="os").read(),
        "ignoring …, because no number can be read there": lambda: look(image_of("i2", BSCALE="abc")),
        "reaches out of the image of …": lambda: look(plain).cutouts([(0, 0), (90, 0)], 64, 64),
        "do not fit into an image of …": lambda: look(plain).cutouts([(0, 0)], 200, 64),
        "corners should be integers of shape (n, 2)": lambda: look(plain).cutouts([(1.5, 2)], 8, 8),
        "height should be a whole number from 0 on": lambda: look(plain).cutouts([(1, 2)], 65 / 2, 8),
        "string indices must be integers": lambda: look(plain).header["EXTNAME"],
        "cutouts need an image with two axes or more": lambda: look(line).cutouts([(0, 0)], 2, 2),
        "shape should have … whole numbers, one for each axis of the image": lambda: look(plain).read((0, 0), 8),
        "without a shape, start should be a pixel of …": lambda: look(plain).read((100, 0)),
        "this image can be read as …, and not as …": lambda: look(mask).read(dtype="int16"),
        "fill should be a number that … can hold": lambda: look(mask).cutouts([(0, 0)], 8, 8, fill=np.nan),
        "out should be a contiguous, writeable … tensor of shape … on the CPU": lambda: look(plain).cutouts(
            [(0, 0)], 8, 8, out=np.zeros((1, 8, 8))
        ),
        "made float32 of float64, which changes numbers": lambda: look(image_of("f8"), framework=halves).read(),
        "there is no room for … bytes": lambda: look(plain, framework=None).read((0, 0), (1 << 24, 1 << 24), fill=0),
        "Unable to allocate …": lambda: look(plain).read((0, 0), (1 << 24, 1 << 24), fill=0),
        "can't allocate memory": lambda: look(plain, framework="torch").read((0, 0), (1 << 24, 1 << 24), fill=0),
        "which should be integers, one for each cutout": lambda: many([look(plain)], [0.5]),
        "which has … numbers for … corners": lambda: many([look(plain)], [0, 0]),
        "some of these images have cutouts of … and some of …, so choose a dtype": lambda: many(
            [look(plain), look(mask)], [0]
        ),
        "the image is closed": lambda: is_closed().read(),
        "image … is closed": lambda: many([look(plain), is_closed()], [1]),
        "the compressed data are damaged": damaged,
        "it does not end where the index says": lambda: look(other, index="rice.index").cutouts([(0, 100)], 4, 100),
        "it belongs to another image": lambda: look(plain, index="rice.index"),
        "this is not a cell index": lambda: look(plain, index="made.fits"),
        "this file is no index, and stays as it is": lambda: look(plain).save_index("rice.fits"),
        "another program has put another image into the file since it was opened, so open it again": changed,
    }
    # These would take longer than all others together. bolide has the first two texts, so they are in the module.
    tensors = ROOT / "src/torchfits/_image/tensors.py"
    elsewhere = {
        "another program changes the file all the time": _native.__file__,
        "another program or thread is in the middle of a change to this file": _native.__file__,
        "there is no memory for what … has packed in this file": ROOT / "rust/tiles/src/disk.rs",
        "corners has no numbers yet, because JAX traces this function": tensors,
    }
    quotes = re.findall(r"\*\*`([^`]+)`\*\*", page)
    assert {*cases, *elsewhere} == {*quotes}
    for quote, case in cases.items():
        with pytest.raises(Exception, match=re.escape(quote).replace("…", ".+")):
            case()
    for quote, path in elsewhere.items():
        quote = quote.replace("…", "{packer}").replace("corners has", "{name} has")
        assert quote.encode() in Path(path).read_bytes()


# The documents of rust/ and lab/, which are no pages of the site.

DOCUMENTS = [page for folder in ("rust", "lab") for page in sorted((ROOT / folder).glob("**/*.md"))]
DOCUMENTS = [page for page in DOCUMENTS if not {"target", "ledger", "corpus"} & {*page.relative_to(ROOT).parts}]


def anchors(page):
    """What GitHub calls the headings of a page."""
    text = re.sub(r"^```.*?^```", "", page.read_text(), flags=re.M | re.S)
    headings = re.findall(r"^#+ (.*)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


def test_links():
    here = "https://github.com/astroai/torchfits/blob/main/"
    assert len(DOCUMENTS) > 10
    for page in [*DOCUMENTS, *GUIDES, ROOT / "AGENTS.md"]:
        text = re.sub(r"^```.*?^```", "", page.read_text(), flags=re.M | re.S)
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("http") and not link.startswith(here):
                continue
            path, _, anchor = link.removeprefix(here).partition("#")
            base = ROOT if link.startswith(here) else page.parent
            target = base / path if path else page
            if "published-examples" in path:  # The site has a copy of them.
                target = ROOT / path.replace("published-examples", "examples")
            assert target.exists(), f"{page.name}: {link}"
            assert not anchor or page in GUIDES or anchor in anchors(target), f"{page.name}: {link}"


def test_the_files_that_the_code_names():
    """Comments, errors and documents name other files, as they are called from the folder of the repository, or from
    one that they are in themselves."""
    folders = "|".join(("docs", "examples", "lab", "rust", "scripts", "src", "tests"))
    sources = [path for folder in ("rust", "lab", "tests/native") for path in (ROOT / folder).glob("**/*.*")]
    count, missing = 0, []
    for path in sources:
        inside = path.relative_to(ROOT).parents
        if path.suffix not in (".rs", ".py", ".md", ".toml", ".h", ".c") or {"target", "ledger"} & {*path.parts}:
            continue
        for name in re.findall(rf"(?<![\w/.-])((?:{folders})/[\w./-]*\w\.\w+)", path.read_text()):
            count += 1
            if not any((ROOT / folder / name).exists() for folder in inside):
                missing.append((str(path), name))
    assert count > 60 and not missing
