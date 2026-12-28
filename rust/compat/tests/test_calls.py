"""Every function, called in the ways of C programs: after an error, with NULL, with one variable for all that nobody
wants to know, with a scale that somebody has set before, and on a file that is closed or in use."""

import ctypes
import faulthandler
import os
import random
import resource
import signal
import time
from contextlib import contextmanager, nullcontext
from ctypes import byref, c_char, c_double, c_int, c_long, c_longlong, c_ubyte, c_ulong, c_void_p
from functools import partial

import numpy as np
import pytest
from both import PROTOTYPES, READWRITE, Both, Out, Text, libraries
from test_files import ascii_table, image, table
from test_tables import create, texts

TINT, TLONG, TSTRING = 31, 41, 16


def longs(*numbers):
    return (c_long * len(numbers))(*numbers)


FILE = image(4, 3) + table(6, ("J", "3E", "PB(9)", "7A"), cards=[("TNULL1", 7)]) + ascii_table()
IMAGE, TABLE = 1, 2
PAIR = (c_double * 2)(1.5, 2)
CALLS = [
    # HDUs and bytes
    ("ffflnm", Text(1025)),
    ("ffthdu", Out(c_int)),
    ("ffghdn", Out(c_int)),
    ("ffghdt", Out(c_int)),
    ("ffmahd", 2, Out(c_int)),
    ("ffmnhd", 2, "table", 0),
    ("ffghadll", Out(c_longlong), Out(c_longlong), Out(c_longlong)),
    ("ffhdef", 100),
    ("ffiblk", 1, 1),
    ("ffshft", 2880, 100, 10),
    ("ffmbyt", 2880, 0),
    ("ffgbyt", 10, Out(c_ubyte, 10)),
    ("ffpbyt", 10, b"0123456789"),
    ("ffcsum", 1, Out(c_ulong, 1, bytes(8))),
    ("fits_set_hdu_starts", longs(0, 5760), 2),
    # headers
    ("ffghsp", Out(c_int), Out(c_int)),
    ("ffgrec", 3, Text()),
    ("ffgkey", "NAXIS1", Text(), Text()),
    ("ffgky", TINT, "NAXIS1", Out(c_int), Text()),
    ("ffgky", TSTRING, "TFORM1", Text(), Text()),
    ("ffgky", 163, "NAXIS1", Out(c_double, 2), Text()),
    ("ffgkys", "TFORM1", Text(), Text()),
    ("ffgkyn", 4, Text(), Text(), Text()),
    ("ffhdr2str", 1, texts(["NAXIS*"]), 1, Out(c_void_p), Out(c_int)),
    ("ffprec", "NEW     = 5"),
    ("ffucrd", "NAXIS2", "NEW     = 5"),
    ("ffpky", TINT, "NEW", longs(5), "comment"),
    ("ffpky", TSTRING, "NEW", b"text", "comment"),
    ("ffpky", 163, "NEW", PAIR, "comment"),
    ("ffuky", TINT, "NEW", longs(5), "comment"),
    ("ffuky", TSTRING, "NEW", b"text", "comment"),
    ("ffpkyd", "NEW", 1.5, 3, "comment"),
    ("ffukyd", "NEW", 1.5, 3, "comment"),
    ("ffpkym", "NEW", PAIR, 3, "comment"),
    ("ffukym", "NEW", PAIR, 3, "comment"),
    ("ffpkyu", "NEW", "comment"),
    ("ffukyu", "NEW", "comment"),
    ("ffpkls", "NEW", "text", "comment"),
    ("ffukls", "NEW", "text", "comment"),
    ("ffpcom", "text"),
    ("ffphis", "text"),
    ("ffmkyj", "NAXIS2", 6, "comment"),
    ("ffmkys", "TTYPE1", "text", "comment"),
    ("ffdkey", "TTYPE1"),
    # images
    ("ffgidt", Out(c_int)),
    ("ffgidm", Out(c_int)),
    ("ffgisz", 2, Out(c_long, 2)),
    ("ffgiprll", 2, Out(c_int), Out(c_int), Out(c_longlong, 2)),
    ("ffpscl", 4.0, 1.0),
    ("fits_is_compressed_image",),
    ("fits_set_compression_type", 11),
    ("fits_set_compression_type", 12),
    ("fits_set_tile_dim", 2, longs(3, 3)),
    ("fits_set_tile_dim", -1, longs(3, 3)),
    ("fits_set_quantize_level", 4.0),
    ("fits_set_quantize_method", 1),
    ("fits_set_quantize_method", 3),
    ("fits_set_dither_seed", 1),
    ("fits_set_dither_seed", 10_001),
    # tables
    ("ffgnrw", Out(c_long)),
    ("ffgncl", Out(c_int)),
    ("ffgtcl", 1, Out(c_int), Out(c_long), Out(c_long)),
    ("ffgtclll", 3, Out(c_int), Out(c_longlong), Out(c_longlong)),
    ("ffeqty", 2, Out(c_int), Out(c_long), Out(c_long)),
    ("ffgacl", 1, Text(), Out(c_long), Text(), Text(), Out(c_double), Out(c_double), Text(), Text()),
    ("ffgcno", 0, "column1", Out(c_int)),
    ("ffgcno", 0, "nothing", Out(c_int)),
    ("fftscl", 1, 4.0, 1.0),
    ("ffgtbb", 1, 2, 10, Out(c_ubyte, 10)),
    ("ffptbb", 1, 2, 10, b"0123456789"),
    ("ffgdessll", 3, 1, 2, Out(c_longlong, 2), Out(c_longlong, 2)),
    ("ffpcl", TLONG, 1, 1, 1, 2, longs(1, 2)),
    ("ffpcl", TSTRING, 4, 1, 1, 2, texts(["a", "b"])),
    ("ffpcn", TLONG, 1, 1, 1, 2, longs(1, 2), longs(2)),
    ("ffpcn", TSTRING, 4, 1, 1, 2, texts(["a", "b"]), b"b"),
    ("ffpclu", 1, 1, 1, 2),
    ("ffirow", 1, 2),
    ("ffdrow", 1, 2),
    ("ffdcol", 2),
    # what makes a new HDU or writes everything
    ("ffrdef",),
    ("ffflsh", 0),
    ("ffflus",),
    ("ffpcks",),
    ("ffupck",),
    ("ffcrim", 16, 2, longs(5, 4)),
    ("ffcrtb", 2, 3, 2, texts(["A", "B"]), texts(["J", "E"]), texts(["m", "s"]), "name"),
]
NUMBER = (1, 1.0, 0.0, 3, 1.0, 1, "*")
WITHOUT_FILE = [
    ("ffkeyn", "NEW", 3, Text()),
    ("ffmkky", "NEW", "12", "comment", Text()),
    ("ffpsvc", "NEW     = 5 / comment", Text(), Text()),
    ("ffdtyp", "12", Out(c_char)),
    ("ffc2dd", "12", Out(c_double)),
    ("ffbnfm", "5J", Out(c_int), Out(c_long), Out(c_long)),
    ("ffasfm", "F8.2", Out(c_int), Out(c_long), Out(c_int)),
    ("fffstri2", " 12", *NUMBER, 7, None, Out(c_int), Out(ctypes.c_short)),
    ("fffstrint", " 12", *NUMBER, 7, None, Out(c_int), Out(c_int)),
    ("fffstri8", " 12", *NUMBER, 7, None, Out(c_int), Out(c_longlong)),
]


NOT_COMPARED = ["fits_set_hdu_starts", "ffhdr2str"]
"""CFITSIO does not have the first one, and the second one gives a pointer."""
NOT_FOR_IMAGES = ["ffgdessll", "ffpcl", "ffpcn", "ffpclu"]
"""CFITSIO takes images for tables here, and looks at columns that they do not have, or writes behind the pixels."""


@contextmanager
def opened(folder, number=TABLE, **options):
    """A copy of the file for each library, at the HDU with this number."""
    with Both(folder, FILE, **options) as both:
        both.ffmahd(number, None)
        yield both


def early_in_a_second():
    """The time gets into comments, and both libraries should see the same."""
    if time.time() % 1 > 0.8:
        time.sleep(0.25)


def in_a_child(work, seconds=20, memory=2**31):
    """What `work` returns or raises in a process of its own, as a text, or None if the process did not get that far.

    A child of a process with several threads can wait forever for a lock that one of the others had, so that a child
    which takes too long gets a second chance."""
    text, how = one_child(work, seconds, memory)
    if how == signal.SIGALRM:
        text, how = one_child(work, seconds, memory)
    return text if how == 0 else None


def one_child(work, seconds, memory):
    """The text, and how the process has ended."""
    end, start = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(end)
        faulthandler.disable()
        signal.alarm(seconds)
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        try:
            text = repr(work())
        except BaseException as error:
            text = f"{type(error).__name__}: {error}"
        with open(start, "w") as pipe:
            pipe.write(text)
        os._exit(0)
    os.close(start)
    with open(end) as pipe:
        text = pipe.read()
    return text, os.waitpid(child, 0)[1]


def test_every_function_is_here():
    """`ffg*err` and others only have a message. Those that open files have their own tests, as has
    fits_write_pixels."""
    others = "ffdkopn ffopentest ffdkinit ffinit ffclos fffree fits_get_diskfile_fd fits_get_memory fits_write_pixels"
    others += " ffgerr ffpmsg ffgmsg ffcmsg ffpmrk ffcmrk"
    assert {call[0] for call in [*CALLS, *WITHOUT_FILE]} == set(PROTOTYPES) - set(others.split())


@pytest.mark.parametrize("status", [-1, 1, 237])
@pytest.mark.parametrize("number", [IMAGE, TABLE])
def test_after_an_error(tmp_path, number, status):
    """Most functions do nothing then, some do, and one of them goes on after 237. A negative status is no error."""
    for index, call in enumerate(CALLS):
        if call[0] in ("ffpcks", "ffupck"):
            early_in_a_second()
        if call[0] in NOT_COMPARED or (call[0] in NOT_FOR_IMAGES and number == IMAGE):
            continue
        with opened(tmp_path / str(index), number) as both:
            both.ffmbyt(2880, 0)
            both.call(*call, status=status, only_good=call[0] == "ffeqty")
            both.members()
            if call[0].startswith("fits_set"):
                both.ffcrim(16, 2, longs(3, 3))
    for call in WITHOUT_FILE:
        Both().call(*call, status=status)


@pytest.mark.parametrize("number", [IMAGE, TABLE])
def test_a_scale_lasts_as_long_as_in_cfitsio(tmp_path, number):
    """Some functions read the header again, and with it the scale that counts for the numbers after them."""
    numbers = longs(5, 9, 13, 401)
    for index, call in enumerate(CALLS):
        if call[0] in NOT_COMPARED or (call[0] in NOT_FOR_IMAGES and number == IMAGE):
            continue
        if call[0] in ("ffpcks", "ffupck"):
            early_in_a_second()
        with opened(tmp_path / str(index), number) as both:
            both.ffpscl(4.0, 1.0)
            for column in range(1, 5 if number == TABLE else 1):
                both.fftscl(column, 4.0, 1.0)
            both.ffmbyt(2880, 0)
            both.call(*call, only_good=True)
            [now] = both.ffghdn(Out(c_int))
            if now == IMAGE:
                both.fits_write_pixels(TLONG, 1, 4, numbers, 1, None, None)
            elif now == TABLE:
                both.ffpcl(TLONG, 1, 1, 1, 4, numbers)
                both.ffpcl(TLONG, 2, 2, 1, 4, numbers)
            both.members()


@pytest.mark.parametrize("seed", range(12))
def test_the_columns_that_a_template_fits(tmp_path, seed):
    """The loop that the guide has for this: it calls ffgcno with the last status until that is not 237."""
    dice, found = random.Random(seed), []

    def name(letters):
        return "".join(dice.choice(letters) for _ in range(dice.choice([1, 2, 3, 5, 60])))

    def work():
        names = [dice.choice(["", *["AB1"] * 3]) + name("AaBb1_ -.\xe9") for _ in range(9)]
        with Both(tmp_path) as both:
            both.create()
            create(both, ["J"] * 9, names=names)
            for _ in range(60):
                shape = dice.choice(["{}", "{}*", "*{}", "{}*{}", "{}#", "#{}", "?{}", "{}?"])
                part = dice.choice([dice.choice(names)[: dice.randint(0, 9)], name("AaBb1?_ .\xe9")[:9]])
                template = shape.replace("{}", part, 1).replace("{}", dice.choice("aB1"))
                sees_case, status = dice.choice([0, 1]), 0
                for _ in range(12):
                    both.ffgcno(sees_case, template, Out(c_int), status=status)
                    status = both.status
                    found.append(status)
                    if status != 237:
                        break
        return {0, 219, 237} == set(found)

    assert in_a_child(work) == "True"


@pytest.mark.parametrize("cards", [0, 1, 35, 36, 100_000, 2**20, 5_000_000, 2**31 - 1, -(2**31)])
def test_room_for_cards(tmp_path, cards):
    """More cards than anybody reads again are an error at once, and the file stays as it was."""
    path = tmp_path / "file.fits"

    def with_cfitsio():
        with Both(tmp_path) as both:
            both.create()
            for _ in range(2):
                both.ffcrim(16, 2, longs(5, 4))
                both.ffhdef(cards)
                both.ffpky(TINT, "NEW", longs(5), None)
            both.ffmahd(1, None)
            both.members()
        both.open()
        both.ffmahd(2, None)
        both.ffgky(TINT, "NEW", Out(c_int), Text())
        both.close()

    def alone():
        ours, handle, status = libraries()[1].functions, c_void_p(), c_int()
        ours.ffdkinit(byref(handle), bytes(path), byref(status))
        ours.ffcrim(handle, 16, 2, longs(5, 4), byref(status))
        failed = ours.ffhdef(handle, cards, byref(status))
        status.value = 0
        ours.ffpky(handle, TINT, b"NEW", longs(5), None, byref(status))
        ours.ffclos(handle, byref(status))
        ours.ffdkopn(byref(handle), bytes(path), READWRITE, byref(status))
        ours.ffgky(handle, TINT, b"NEW", byref(c_int()), None, byref(status))
        ours.ffclos(handle, byref(status))
        return failed, status.value

    if cards < 2**20:
        assert in_a_child(with_cfitsio) == "None"
    else:
        assert in_a_child(alone) == "(203, 0)"
        assert path.stat().st_size == 2 * 2880


def with_null(call):
    """The same call with NULL for each of its pointers in turn."""
    return [
        (*call[:place], None, *call[place + 1 :])
        for place, argument in enumerate(call)
        if place > 0 and argument is not None and not isinstance(argument, (int, float))
    ]


@pytest.mark.parametrize("call", [*CALLS, *WITHOUT_FILE], ids=lambda call: call[0])
def test_null(tmp_path, call):
    """Outputs that nobody wants may be NULL, and what is needed is an error, or what CFITSIO does. Often that ends the
    program, and here nothing does."""

    def work(folder, changed, alone=False):
        if alone:
            libraries()[0] = libraries()[1]
        with opened(folder) if call in CALLS else nullcontext(Both()) as both:
            both.compare = (lambda *_: None) if alone else both.compare
            both.call(*changed, only_good=True)

    for index, changed in enumerate(with_null(call)):
        early_in_a_second()
        answer = None if call[0] in NOT_COMPARED else in_a_child(partial(work, tmp_path / str(index), changed))
        if answer is None:
            answer = in_a_child(partial(work, tmp_path / f"{index} alone", changed, alone=True))
        assert answer == "None", changed


def test_without_a_file_or_a_status(tmp_path):
    """NULL in the place of these is an error, or nobody hears about it."""
    path = tmp_path / "file.fits"
    path.write_bytes(FILE)
    others = [("fits_write_pixels", TLONG, 1, 1, longs(1), 1, None, None), ("ffclos",)]
    calls = [*CALLS, *WITHOUT_FILE, *others]

    def rooms(call):
        return [argument.make() if isinstance(argument, Out) else argument for argument in call]

    def work():
        ours, handle, status, answers = libraries()[1].functions, c_void_p(), c_int(), set()
        ours.ffdkopn(byref(handle), bytes(path), READWRITE, byref(status))
        for name, *arguments in calls:
            arguments = [text.encode() if isinstance(text, str) else text for text in arguments]
            types = [kind for _, kind in PROTOTYPES[name][1]]
            if types[0] == "fptr":
                status.value = 0
                getattr(ours, name)(None, *rooms(arguments), *[byref(status)] * (types[-1] == "status"))
                answers.add((name, status.value)) if types[-1] == "status" else None
            if types[-1] == "status":
                getattr(ours, name)(*[handle] * (types[0] == "fptr"), *rooms(arguments), None)
        return {name for name, status in answers if status not in (114, 115)}

    assert in_a_child(work) == "set()"


SEVERAL = [
    call
    for call in [*CALLS, *WITHOUT_FILE]
    if sum(isinstance(argument, Out) for argument in call) > 1 and call[0] not in NOT_COMPARED
]


@pytest.mark.parametrize("call", SEVERAL, ids=lambda call: call[0])
def test_one_variable_for_all_outputs(tmp_path, call):
    """Programs do so when they do not want them. The last answer stays."""
    room = Text(200) if any(isinstance(argument, Text) for argument in call) else Out(c_longlong, 20)
    changed = [room if isinstance(argument, Out) else argument for argument in call]
    with opened(tmp_path) if call in CALLS else nullcontext(Both()) as both:
        both.call(*changed)


def test_a_progress_function_that_uses_the_file(tmp_path):
    """It would wait for itself. So these calls are errors, the file stays open, and another file works as always."""
    ours, handles = libraries()[1].functions, [c_void_p(), c_void_p()]
    status, answers, pixels = c_int(), [], np.arange(400, dtype="i2")

    @ctypes.CFUNCTYPE(None, c_void_p, c_longlong, c_longlong)
    def watch(_, tiles, more):
        for handle in handles:
            for name, arguments in (("ffflnm", [Text(1025).make()]), ("ffthdu", [byref(c_int())]), ("ffclos", [])):
                if name != "ffclos" or handle is handles[0]:
                    state = c_int()
                    getattr(ours, name)(handle, *arguments, byref(state))
                    answers.append(state.value)

    def work():
        for index, handle in enumerate(handles):
            ours.ffdkinit(byref(handle), bytes(tmp_path / f"{index}.fits"), byref(status))
        ours.fits_set_compression_type(handles[0], 11, byref(status))
        ours.ffcrim(handles[0], 16, 2, longs(20, 20), byref(status))
        ours.ffcrim(handles[1], 16, 0, None, byref(status))
        ours.fits_write_pixels(handles[0], 21, 1, 400, pixels.ctypes.data, 1, watch, None, byref(status))
        for handle in handles:
            ours.ffclos(handle, byref(status))
        return (
            status.value,
            len(answers) > 5,
            all(answers[i : i + 5] == [1, 1, 1, 0, 0] for i in range(0, len(answers), 5)),
        )

    assert in_a_child(work) == "(0, True, True)"


def test_closed_files(tmp_path):
    """Every use of a closed file is an error. CFITSIO reads memory there that it has given back."""
    path = tmp_path / "file.fits"
    path.write_bytes(FILE)

    def work():
        ours, handle, status, answers = libraries()[1].functions, c_void_p(), c_int(), set()
        ours.ffdkopn(byref(handle), bytes(path), READWRITE, byref(status))
        ours.ffclos(handle, byref(status))
        assert status.value == 0
        for name, *arguments in [("ffclos",), *CALLS, ("ffclos",)]:
            status.value = 0
            arguments = [argument.make() if isinstance(argument, Out) else argument for argument in arguments]
            arguments = [text.encode() if isinstance(text, str) else text for text in arguments]
            if PROTOTYPES[name][1][-1][1] == "status":
                getattr(ours, name)(handle, *arguments, byref(status))
                answers.add(status.value)
        return answers

    assert in_a_child(work) == "{114}"
    assert path.read_bytes() == FILE
