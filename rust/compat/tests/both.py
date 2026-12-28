"""Calls the same function in CFITSIO and in this library, and compares all that they answer.

    with Both(tmp_path, a_file) as both:              # each library has a copy of the file
        both.ffmahd(2, None)                          # moves both of them to the second HDU
        both.ffgky(TINT, "NAXIS", Out(c_int), None)   # compares the status, the messages and the number
                                                      # at the end, both copies are closed and compared
    both = Both()                                     # without a file, for functions like this one
    both.ffc2dd("1.5D3", Out(c_double))

Leave out the handle and the status, which every call gets on its own. A call returns what both libraries answered. An
Out that is there twice is the same variable in C.
"""

import ctypes
import gzip
import os
import re
from ctypes import c_char_p, c_int, c_longlong, c_void_p
from pathlib import Path

import reference

HERE = Path(__file__).resolve().parent
OURS = HERE.parents[1] / os.environ.get("CARGO_TARGET_DIR", "target") / "release" / "libtorchfits_compat.so"

NUMBERS = {
    "char": ctypes.c_char,
    "double": ctypes.c_double,
    "float": ctypes.c_float,
    "int": c_int,
    "long": ctypes.c_long,
    "LONGLONG": c_longlong,
    "short": ctypes.c_short,
    "unsigned char": ctypes.c_ubyte,
    "void": None,
    "fits_progress": c_void_p,
}
READONLY, READWRITE = 0, 1


class Column(ctypes.Structure):
    """tcolumn in fitsio.h."""

    _fields_ = [
        ("ttype", ctypes.c_char * 70),
        ("tbcol", c_longlong),
        ("tdatatype", c_int),
        ("trepeat", c_longlong),
        ("tscale", ctypes.c_double),
        ("tzero", ctypes.c_double),
        ("tnull", c_longlong),
        ("strnull", ctypes.c_char * 20),
        ("tform", ctypes.c_char * 10),
        ("twidth", ctypes.c_long),
    ]


def fields(text):
    """Members of a struct, from lines with a type and names."""
    kinds = {"int": c_int, "long": ctypes.c_long, "LONGLONG": c_longlong, "double": ctypes.c_double}
    kinds |= {"float": ctypes.c_float, "pointer": c_void_p, "axes": ctypes.c_long * 6, "sizes": c_longlong * 99}
    kinds |= {
        "starts": ctypes.POINTER(c_longlong),
        "columns": ctypes.POINTER(Column),
        "text": ctypes.c_char * 12,
    }
    return [(name, kinds[kind]) for kind, *names in map(str.split, text.strip().splitlines()) for name in names]


class File(ctypes.Structure):
    """FITSfile in our fitsio.h."""

    _fields_ = fields("""
        int writemode
        LONGLONG logfilesize
        int curhdu maxhdu
        starts headstart
        LONGLONG headend datastart
        int hdutype tfield
        columns tableptr
        LONGLONG origrows numrows rowlength heapstart heapsize
        int compressimg zbitpix zndim
        axes znaxis tilesize
        int cn_compressed cn_uncompressed cn_gzip_data cn_zscale cn_zzero cn_zblank zblank
        double cn_bscale cn_bzero
    """)


class TheirFile(ctypes.Structure):
    """The same in CFITSIO, where they are in another order."""

    _fields_ = fields("""
        int filehandle driver open_count
        pointer filename
        int validcode only_one noextsyntax
        LONGLONG filesize logfilesize
        int lasthdu
        LONGLONG bytepos io_pos
        int curbuf curhdu hdutype writemode maxhdu MAXHDU
        starts headstart
        LONGLONG headend ENDpos nextkey datastart
        int imgdim
        sizes imgnaxis
        int tfield startcol
        LONGLONG origrows numrows rowlength
        columns tableptr
        LONGLONG heapstart heapsize
        int request_compress_type
        axes request_tilesize
        float request_quantize_level
        int request_quantize_method request_dither_seed request_lossy_int_compress request_huge_hdu
        float request_hcomp_scale
        int request_hcomp_smooth compress_type
        axes tilesize
        float quantize_level
        int quantize_method dither_seed compressimg
        text zcmptype
        int zbitpix zndim
        axes znaxis
        long maxtilelen maxelem
        int cn_compressed cn_uncompressed cn_gzip_data cn_zscale cn_zzero cn_zblank
        double zscale zzero cn_bscale cn_bzero cn_actual_bzero
        int zblank
    """)


def members(handle, kind):
    """What the struct of an open file says, without what means nothing for its current HDU."""

    class Handle(ctypes.Structure):
        _fields_ = [("HDUposition", c_int), ("Fptr", ctypes.POINTER(kind))]

    handle = Handle.from_address(handle)
    file = handle.Fptr[0]
    names = "curhdu maxhdu writemode logfilesize headend datastart".split()
    if file.datastart != -1:
        names += "hdutype tfield origrows numrows rowlength heapstart heapsize compressimg".split()
    if file.datastart != -1 and file.compressimg:
        names += "zbitpix zndim znaxis tilesize".split() + [name for name, _ in File._fields_ if name.startswith("cn_")]
        names += ["zblank"] * (file.cn_zblank == -1)
    found = {name: getattr(file, name) for name in names} | {"HDUposition": handle.HDUposition}
    for name in {"znaxis", "tilesize"} & set(found):
        found[name] = found[name][: file.zndim]
    found["headstart"] = file.headstart[: file.curhdu + 1 + (file.datastart != -1)]
    if file.datastart != -1 and file.tableptr:
        found["columns"] = [
            [repr(getattr(file.tableptr[i], name)) for name, _ in Column._fields_] for i in range(file.tfield)
        ]
    return found


def prototypes():
    """The functions of fitsio.h: the type that each returns, and the types and names of its arguments."""
    text = re.sub(r"/\*.*?\*/", "", (HERE.parent / "include" / "fitsio.h").read_text(), flags=re.S)
    found = {}
    for kind, star, name, arguments in re.findall(r"^(?:const )?([\w ]+?) (\*?)(\w+)\(([^;]*?)\);", text, re.M | re.S):
        types = []
        for argument in arguments.replace("const ", "").split(","):
            kind_of, stars, its_name = re.fullmatch(r"\s*(.*?)\s*(\**)(\w*)\s*", argument, re.S).groups()
            if arguments != "void":
                types.append((c_void_p if stars else NUMBERS[kind_of], its_name))
        found[name] = (c_void_p if star else NUMBERS[kind], types)
    return found


PROTOTYPES = prototypes()


class Out:
    """Room for an answer: `count` elements of a ctypes type. What was there before is a pattern, or `start`."""

    def __init__(self, kind, count=1, start=None):
        self.kind, self.count, self.start = kind, count, start

    def make(self):
        room = (self.kind * self.count)()
        ctypes.memset(room, 0xA5, ctypes.sizeof(room))
        if self.start is not None:
            ctypes.memmove(room, bytes(self.start), len(bytes(self.start)))
        return room


class Text(Out):
    """Room for a C string."""

    def __init__(self, size=81):
        super().__init__(ctypes.c_char, size)


class Library:
    """One of the two. Its `functions` have the names of fitsio.h, whatever prefix they have in the library."""

    def __init__(self, path, prefix=""):
        self.functions = ctypes.CDLL(str(path))
        for name, (kind, arguments) in PROTOTYPES.items():
            function = getattr(self.functions, prefix + name, None)  # CFITSIO does not have all of them
            if function is not None:
                function.restype, function.argtypes = kind, [kind for kind, _ in arguments]
                setattr(self.functions, name, function)

    def messages(self):
        """Take all messages off the stack."""
        room, found = ctypes.create_string_buffer(200), []
        while self.functions.ffgmsg(room):
            found.append(room.value)
        return found


LIBRARIES = []


def libraries():
    if not LIBRARIES:
        LIBRARIES.extend([Library(reference.build()), Library(OURS, "torchfits_")])
        theirs = LIBRARIES[0].functions
        theirs.fits_init_cfitsio()
        # What fits_write_pixels does on one thread, where CFITSIO has no name for more.
        theirs.ffppr.argtypes = [c_void_p, c_int, c_longlong, c_longlong, c_void_p, c_void_p]
        theirs.fits_write_pixels = lambda *arguments: theirs.ffppr(*arguments[:5], arguments[-1])
    return LIBRARIES


class Differs(AssertionError):
    pass


class Both:
    """The same calls in both libraries. Every call takes the messages off the stacks, and they must be equal too. That
    is different when `messages` is False, and with None the stacks are left alone."""

    def __init__(self, folder=None, source=None, mode=READWRITE, name="file.fits", messages=True):
        self.compares_messages, self.handles, self.paths = messages, [None, None], []
        self.status = 0  # of the last call
        self.leaves_out = set()  # of the members
        if folder is None:
            return
        for side in ("C", "R"):  # short, because a message with a long name becomes two
            path = Path(folder) / side / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if source is not None:
                path.write_bytes(source if isinstance(source, bytes) else Path(source).read_bytes())
            self.paths.append(path)
        if source is not None:
            self.open(mode)

    def open(self, mode=READWRITE, name="{}"):
        """Open the files by their names. Another name, in which {} is the path, can ask for more."""
        self.start("ffdkopn" if name == "{}" else "ffopentest", name, mode)

    def create(self, name="{}"):
        self.start("ffdkinit" if name == "{}" else "ffinit", name)

    def start(self, function, name, *arguments):
        """Get handles from a function that opens or creates a file."""
        answers = []
        for i, library in enumerate(libraries()):
            handle, status = c_void_p(1), c_int(0)
            its_name = name.replace("{}", str(self.paths[i])).encode()
            before = [10] * (function == "ffopentest")
            call = getattr(library.functions, function)
            call(*before, ctypes.byref(handle), its_name, *arguments, ctypes.byref(status))
            self.handles[i] = handle.value
            answers.append((status.value, handle.value is None, self.messages(i)))
        self.compare(function, (name, *arguments), answers)
        self.status = answers[0][0]

    def __getattr__(self, name):
        if name not in PROTOTYPES:
            raise AttributeError(name)
        return lambda *arguments, **options: self.call(name, *arguments, **options)

    def call(self, name, *arguments, status=0, only_good=False):
        """With `only_good`, what a function leaves in its outputs after an error is not compared."""
        kinds = PROTOTYPES[name][1]
        takes_handle = bool(kinds) and kinds[0][1] == "fptr"
        takes_status = bool(kinds) and kinds[-1][1] == "status"
        expected = len(kinds) - takes_handle - takes_status
        if len(arguments) != expected:
            raise TypeError(f"{name} takes {expected} arguments besides the handle and the status")
        answers, results = [], None
        for i, (library, handle) in enumerate(zip(libraries(), self.handles)):
            made = {id(argument): argument.make() for argument in arguments if isinstance(argument, Out)}
            rooms = [made.get(id(argument), argument) for argument in arguments]
            values = [room.encode() if isinstance(room, str) else room for room in rooms]
            state = c_int(status)
            before, after = [handle] * takes_handle, [ctypes.byref(state)] * takes_status
            returned = getattr(library.functions, name)(*before, *values, *after)
            outputs = [room for room, argument in zip(rooms, arguments) if isinstance(argument, Out)]
            shown = [
                room.value.replace(b"/R/", b"/C/") if isinstance(argument, Text) else bytes(room)
                for room, argument in zip(outputs, [argument for argument in arguments if isinstance(argument, Out)])
            ]
            if only_good and state.value > 0:
                shown = []
            if status < 0:  # Whether it becomes 0 makes no difference.
                returned, state.value = max(returned, 0), max(state.value, 0)
            answers.append((returned, state.value, shown, self.messages(i)))
            results = outputs if results is None else results
        self.compare(name, arguments, answers)
        self.status = answers[0][1]
        return [
            room.value
            if isinstance(room, ctypes.Array) and room._type_ is ctypes.c_char
            else (room[0] if len(room) == 1 else list(room))
            for room in results
        ]

    def messages(self, i):
        """Take all messages off the stack of one library. Which library it is does not show in the names of files."""
        if self.compares_messages is None:
            return []
        # CFITSIO looks for these two columns, and tells everybody when an image does not need them.
        missing = [b"ffgcnn could not find column: " + name for name in (b"ZZERO", b"ZSCALE")]
        return [re.sub(rb"(^|/)R(/|$)", rb"\1C\2", text) for text in libraries()[i].messages() if text not in missing]

    def members(self):
        """Compare the members of the open files that fitsio.h shows."""
        found = [members(handle, kind) for handle, kind in zip(self.handles, (TheirFile, File))]
        for name in self.leaves_out:
            [one.pop(name, None) for one in found]
        self.compare("members", (), found)
        return found[0]

    def compare(self, name, arguments, answers):
        if not self.compares_messages and name != "members":
            answers = [answer[:-1] for answer in answers]
        if name == "members" and "columns" not in answers[0]:
            answers[1].pop("columns", None)  # CFITSIO loses them when it cannot leave an HDU
        if name == "members" and answers[0]["writemode"] and self.paths[1].stat().st_size % 2880:
            # When a block is cut, CFITSIO counts it as whole once it was read, and we do when it was written.
            for answer in answers:
                answer["logfilesize"] = -(-answer["logfilesize"] // 2880) * 2880
        if name == "members" and answers[0] != answers[1]:
            answers = [{key: answer[key] for key in answer if answers[0][key] != answers[1][key]} for answer in answers]
        if answers[0] != answers[1]:
            raise Differs(f"{name}{arguments}\n  CFITSIO:  {answers[0]}\n  torchfits: {answers[1]}")

    def close(self):
        """Close both files, and compare every byte of them."""
        if self.handles[0] and self.handles[1]:
            self.call("ffclos")
        self.handles = [None, None]
        self.compare_files()

    def compare_files(self):
        """Compare every byte, or what gzip packed, because there are many ways to pack the same."""
        contents = [path.read_bytes() if path.exists() else None for path in self.paths]
        if contents[0] != contents[1] and all(content and content.startswith(b"\x1f\x8b") for content in contents):
            contents = [gzip.decompress(content) for content in contents]
        if contents[0] != contents[1]:
            raise Differs(difference(*contents))

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            self.close()


def difference(a, b):
    """Say where two files differ first."""
    if a is None or b is None:
        return f"only one of the files is there: {a is not None}, {b is not None}"
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = at - at % 80
    return (
        f"the files have {len(a)} and {len(b)} bytes, and differ first at byte {at} (block {at // 2880}, card "
        f"{at % 2880 // 80 + 1})\n  CFITSIO:  {a[start : start + 80]}\n  torchfits: {b[start : start + 80]}"
    )


__all__ = ["READONLY", "READWRITE", "Both", "Differs", "Out", "Text", "c_char_p", "libraries"]
