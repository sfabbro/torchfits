"""Long random sequences of all kinds of calls, on one file with one handle or two. TORCHFITS_SEQUENCES is their number."""

import os
import random
import re
from ctypes import c_int, c_long, c_longlong, c_ubyte

import numpy as np
import pytest
from both import Both, Differs, Out, Text

from test_tables import ASCII, BINARY, create, texts

IMAGE = 0
TSTRING, TINT = 16, 31
CODES = {"u1": 11, "i1": 12, "u2": 20, "i2": 21, "u4": 30, "i4": 31, "u8": 40, "i8": 41, "f4": 42, "f8": 82}
FORMS = {
    BINARY: "J E D I B K 3E 5J 2D 7A 12A4 A X 12X L 4L C 2M PE QB PJ PD PI PA QD 300A 100E U V".split(),
    ASCII: "I5 A7 F8.3 E12.5 A1 I3 I10 D25.16 F4.1".split(),
}
KEYS = "A B1 LONGSTR EXTNAME TNULL1 TNULL2 TSCAL1 TZERO1 TSCAL2 TUNIT1 BSCALE BZERO BLANK EXTVER".split()
KEYS += ["HIERARCH ESO DET", "ESO DET X"]
TEXTS = ["short", "", "it's", "a long text that is & " * 5, "'" * 40, "x" * 68, "y" * 67 + "&"]
MEANT = {0, 107, 202, 203, 204, 219, 301, 302, 307, 308, 317, 402, 403, 407, 410, 412}
"""Errors after which a program can go on: what it asked for is not there, or does not fit."""


SEQUENCES = int(os.environ.get("TORCHFITS_SEQUENCES", 40))
LINES = ["NEW     = 5", "COMMENT x", "A       = 'b&'", "LONGSTR = 'abc' / d"]


class Sequence:
    def __init__(self, both, seed):
        self.both, self.dice, self.chance = both, random.Random(seed), np.random.default_rng(seed)
        self.other = None
        self.has_others = seed >= 20

    def table(self):
        dice, kind = self.dice, self.dice.choice([BINARY, BINARY, BINARY, ASCII])
        forms = [dice.choice(FORMS[kind]) for _ in range(dice.randint(1, 6))]
        create(self.both, forms, dice.choice([0, 1, 3, 10, 200]), kind, name=dice.choice(["", "first"]))
        self.both.ffflus()

    def image(self):
        axes = [self.dice.choice([1, 3, 10, 60]) for _ in range(self.dice.randrange(4))]
        kind = self.dice.choice([8, 16, 32, 64, -32, -64, 10, 20, 40, 80])
        self.both.ffcrim(kind, len(axes), (c_long * 3)(*axes))
        self.both.ffflus()

    def numbers(self, count):
        kind = self.dice.choice(list(CODES))
        return CODES[kind], self.chance.integers(0, self.dice.choice([5, 100]), count).astype(kind)

    def key(self):
        both, dice, name = self.both, self.dice, self.dice.choice(KEYS)
        comment = dice.choice([None, "a comment", "", "&", "x" * 60])
        match dice.randrange(6):
            case 0:
                both.ffukls(name, dice.choice(TEXTS), comment)
            case 1:
                both.ffpkls(name, dice.choice(TEXTS), comment)
            case 2:
                both.ffuky(TSTRING, name, dice.choice(TEXTS).encode(), comment)
            case 3:
                both.ffuky(TINT, name, (c_int * 1)(dice.choice([0, 1, 2, 7, 32768])), comment)
            case 4:
                both.ffdkey(name)
            case 5:
                dice.choice([both.ffpcom, both.ffphis])(dice.choice(TEXTS))

    def hdus(self, count):
        both, dice = self.both, self.dice
        match dice.randrange(11):
            case 0 | 1 | 2:
                both.ffmahd(dice.randint(1, count + 2), None)
            case 3 if count < 6:
                self.table()
            case 4 if count < 6:
                self.image()
            case 5:
                both.ffrdef()
            case 6:
                dice.choice([both.ffflus, both.ffrdef])()
            case 7:
                both.ffthdu(Out(c_int))
            case 8:
                both.ffiblk(dice.randrange(2), dice.randrange(2))
            case 9:
                both.ffhdef(dice.choice([1, 40, 100]))
            case 10:
                self.change_handles()

    def change_handles(self):
        """Open the file once more, or go on with the other handle, and sometimes close the one before."""
        both, dice = self.both, self.dice
        if self.other is None:
            self.other = list(both.handles)
            both.open()
        else:
            both.handles, self.other = self.other, list(both.handles)
            if dice.random() < 0.3:
                both.ffclos()
                both.handles, self.other = self.other, None

    def values(self, table):
        both, dice = self.both, self.dice
        column, rows = dice.randint(1, table["tfield"]), table["numrows"]
        row = dice.choice([1, max(rows, 1), rows + 1, rows + 3, rows + 40])
        [code, repeat, _] = both.ffgtclll(column, Out(c_int), Out(c_longlong), Out(c_longlong))
        first, count = dice.choice([1, 1, 1, 2, max(repeat, 1)]), dice.choice([1, 2, 5, 30, 100])
        match abs(code):
            case 16:
                count = 1 if code < 0 else dice.choice([1, 2, 5])
                both.ffpcl(TSTRING, column, row, first, count, texts(dice.choices(["", "a", "text", "12.5"], k=count)))
            case 14 | 1 as same:
                both.ffpcl(same, column, row, first, count, bytes(dice.choices([0, 1], k=count)))
            case 83 | 163:
                numbers = self.chance.normal(size=2 * count).astype("f4")
                both.ffpcl(83, column, row, first, count, numbers.ctypes.data)
            case _:
                kind, numbers = self.numbers(count)
                missing = numbers[:1].copy()
                if dice.random() < 0.3:
                    both.ffpcn(
                        kind, column, row, first, count, numbers.ctypes.data, missing.ctypes.data, only_good=True
                    )
                else:
                    both.ffpcl(kind, column, row, first, count, numbers.ctypes.data)

    def rows(self, table):
        both, dice, rows = self.both, self.dice, table["numrows"]
        both.ffrdef()  # because CFITSIO forgets rows when others were written behind the end before (see test_tables)
        match dice.randrange(5):
            case 0 | 1:
                both.ffirow(dice.randint(0, rows), dice.choice([0, 1, 3, 50, 400]))
            case 2 | 3 if rows:
                row = dice.randint(1, rows)
                both.ffdrow(row, dice.randint(1, min(rows - row + 1, dice.choice([1, 5, 1000]))))
            case 4 if table["tfield"] > 1:
                both.ffdcol(dice.randint(1, table["tfield"]))

    def pixels(self):
        [_, count, axes] = self.both.ffgiprll(3, Out(c_int), Out(c_int), Out(c_longlong, 3, (c_longlong * 3)(1, 1, 1)))
        if count:
            total = int(np.prod(axes))
            first = self.dice.randint(1, total)
            kind, numbers = self.numbers(self.dice.randint(1, min(total - first + 1, 4000)))
            self.both.fits_write_pixels(kind, first, len(numbers), numbers.ctypes.data, 1, None, None)

    def others(self, table):
        """What is no change, or a rare one."""
        both, dice, rows = self.both, self.dice, table["numrows"]
        count = table["tfield"] if table["hdutype"] != IMAGE else 0
        column, row = dice.randint(1, max(count, 1)), dice.choice([1, max(rows, 1), rows + 1])
        match dice.randrange(15):
            case 0:
                both.ffmnhd(dice.choice([-1, 0, 1, 2]), dice.choice(["first", "x*", "none"]), dice.randrange(3))
            case 1:
                both.ffgcno(dice.randrange(2), dice.choice(["column1", "COLUMN2", "column*", "3", "x"]), Out(c_int))
            case 2:
                both.ffgrec(dice.randint(0, 40), Text(), only_good=True)
            case 3:
                both.ffgkys(dice.choice(KEYS), Text(), Text(), only_good=True)
            case 4:
                both.ffucrd(dice.choice(KEYS), dice.choice(LINES))
            case 5:
                both.ffghadll(Out(c_longlong), Out(c_longlong), Out(c_longlong))
            case 6:
                both.ffflsh(0)
            case 7:
                both.ffghsp(Out(c_int), Out(c_int))
            case 8 | 9 if count and rows >= 5:
                both.ffgdessll(column, 1, 5, Out(c_longlong, 5), Out(c_longlong, 5), only_good=True)
            case 10 if count:
                both.ffeqty(column, Out(c_int), Out(c_long), Out(c_long), only_good=True)
            case 11 if count:
                both.fftscl(column, dice.choice([1.0, 2.0, 0.5]), dice.choice([0.0, 3.0]))
            case 12 | 13 if count:
                width = table["rowlength"]
                size = dice.choice([1, 5, width, 3 * width + 1])
                both.ffgtbb(row, dice.randint(1, width), size, Out(c_ubyte, size), only_good=True)
            case 14 if count and all(int(code) > 0 and "A" not in form for _, _, code, *_, form, _ in table["columns"]):
                both.ffpclu(column, row, dice.choice([1, 2]), dice.choice([0, 1, 3, 20]))

    def step(self):
        [kind] = self.both.ffghdt(Out(c_int), only_good=True)
        now = self.both.members()
        if self.has_others and self.dice.random() < 0.3:
            self.others(now)
        elif self.dice.random() < 0.4:
            self.hdus(now["maxhdu"] + 1)
        elif self.dice.random() < 0.25:
            self.key()
        elif self.both.status == 0 and kind == IMAGE:
            self.pixels()
        elif self.both.status == 0 and now["tfield"]:
            self.dice.choice([self.values, self.values, self.rows])(now)

    def go(self, steps):
        """Until the end, or until an error after which CFITSIO does not know any more what is in the file."""
        for _ in range(steps):
            self.step()
            if self.both.status > 0:
                if self.both.status not in MEANT:
                    return
                try:
                    self.both.members()
                except Differs:
                    return

    def close(self):
        self.both.ffclos()
        if self.other:
            self.both.handles = self.other
            self.both.ffclos()
        self.both.handles = [None, None]
        self.both.compare_files()


def is_known(error, both):
    """Whether this is one of the differences that README.md tells of. A long run meets them now and then."""
    text = str(error)
    if text.startswith("the files"):
        theirs, ours = (np.frombuffer(path.read_bytes(), "u1") for path in both.paths)
        # What nobody has written is empty here, and anything there.
        return len(theirs) == len(ours) and bool(np.isin(ours[theirs != ours], (0, 32)).all())
    if text.startswith("members"):
        # More than one new block, blocks behind the last HDU, or a long text of a column that went away.
        names = set(re.findall(r"[{,] ?'(\w+)': ", text))
        return names <= {"maxhdu", "headstart", "headend", "logfilesize", "columns"}
    # Rows that nobody has written, or blocks behind the last HDU.
    return re.search(r"CFITSIO:  \((107|108|252), .*\n  torchfits: \(0, ", text) is not None


@pytest.mark.parametrize("seed", range(SEQUENCES))
def test_sequences(tmp_path, seed):
    both = Both(tmp_path, messages=False)
    both.leaves_out = {"origrows"}  # CFITSIO sets it when it looks for the end of the file, and that is not always
    both.create()
    sequence = Sequence(both, seed)
    try:
        sequence.table() if seed % 2 else sequence.image()
        sequence.go(60)
        sequence.close()
    except Differs as error:
        if seed < 40 or not is_known(error, both):
            raise
        pytest.skip("a known difference")
