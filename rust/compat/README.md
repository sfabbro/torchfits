# The functions of CFITSIO that torchfits called, without CFITSIO

torchfits 1.x is written in C++ on top of CFITSIO. This library has the functions that it called, with the same names
and types ([include/fitsio.h](include/fitsio.h)). It reads and writes the same bytes, and is written in Rust on top of
bolide. In the library itself, each name begins with `torchfits_`, so that a program can have CFITSIO too.

torchfits 2.0 has no C++ any more, and nothing but the tests calls these functions. They stay because they can be
compared with CFITSIO itself, call by call and byte by byte. The Rust modules below them are what counts:
[`torchfits`](../fits/src/lib.rs) asks them what a header means, and has them write headers, tables and
images. So a file from torchfits 2.0 has the cards and the layout that CFITSIO would have given it. Reading goes other
ways, for speed.

## What must hold

1. **The same answers.** The reference is CFITSIO 4.7.0 with the patches of torchfits 1.4.1. For every call that
   torchfits makes, the status, the results, the messages on the error stack and the bytes in the file are equal. Tests
   call both libraries side by side ([tests/both.py](tests/both.py)).
2. **Files are untrusted.** Whatever is in a file, the answer is a status. Never a crash, never an endless loop, never
   memory that the size of the file does not explain. Where CFITSIO crashes or reads outside of its memory, this library
   returns the status that fits best.
3. **No state is shared.** CFITSIO has global tables behind one lock. Here a handle owns all that it needs, so threads
   that read never wait for each other, and neither do those that write files of their own, once these are open. A
   handle is used by one thread at a time. The stack of messages belongs to the thread. Only files that are open for
   writing are in a list: who opens one of them for writing again gets a handle on the same open file, because two that
   know nothing of each other would undo each other's changes. Whoever opens or creates a file for writing holds this
   list until the first header is read, and others who want to do the same wait. Other threads can have handles on the
   same open file too, and wait for each other in every call. That keeps the file sound, but not together what takes
   several calls, like looking for the last row and writing behind it. A fork waits for the lock of the list, so that
   the child does not find it locked for ever.
4. **Fast by default.** Opening a file and moving to an HDU takes as few reads as possible, a header is parsed once, and
   large arrays go straight between the file and the memory of the caller.

### Where it differs from CFITSIO, on purpose

These are all differences that we know. Whoever finds another one has found a mistake, unless CFITSIO would lose data,
crash, or read memory that is not its own.

| What | CFITSIO | This library |
| --- | --- | --- |
| **Files** | | |
| names with expressions that select rows, columns or pixels, histograms, templates, IRAF images | does what they say | status 125 (URL_PARSE_ERROR) and a message. Known are `file.fits`, `file.fits.gz`, `file.fits[2]`, `file.fits[SCI,1]` and sections of images such as `file.fits[1:100,1:200]` |
| `[1:100]` behind a table | reads columns | 233 (NOT_IMAGE) |
| a number with an exponent in a section, such as `[1:1e2,*]` | reads it up to the `e`, here as `[1:1,*]` | 125 |
| pixel 0 in a section, such as `[0:3,*]` | takes 0 for the last pixel, so that most of the image comes upside down | 125. The first pixel is 1 |
| the header of a section with steps or in reverse | changes `CRPIXj`, `CDELTj` and `CDi_j`, if there is a `CRPIXj` | also the matrix `PCi_j` and the polynomials of SIP. `CRPIXj` and `CDELTj` that are not there mean 0 and 1, and are added when the section needs others. So each pixel keeps its place in the world |
| pixels of a section that are infinite, smaller than 1.2e-38 (or 2.2e-308 with 64 bits), or -9.11912e-36 (or -9.1191291391491e-36) | missing ones (NaN), 0, and missing ones | stay as they are |
| a section with steps backwards in a compressed image, such as `[13:4:2,*]` | begins with pixel 12, although CRPIX1 is that of pixel 13 | begins with pixel 13, as in other images |
| networks, shared memory, pipes | has drivers for them | 124. Files are on disk, or packed as a whole with gzip, compress or bzip2 and unpacked into memory. Their first bytes tell that, not their name, and if several packed files follow each other, all of them count |
| opening a file for writing that is open for reading | 104 | works |
| writing to a file that is open for reading | an error when it is closed, or none | 112 at once |
| a closed file: closing it again, or using it | reads memory that it has given back | 114, until 1,000 others are closed |
| **Damage and limits** | | |
| the disk is full when a header, a table or its heap has to grow | has overwritten data by then | the file stays as it was, because the room for new blocks is taken before anything moves |
| the disk fails while HDUs are counted, looked for or added | the file ends there for it, and a new HDU takes the place of others | an error, because nobody knows then which HDUs there are |
| a header that points backwards to the next HDU | can go in circles | the next HDU always starts behind the header of this one |
| a header without END, because the file was cut | sometimes accepts it once, without its last card | an error every time |
| more than 2^20 cards in a header | writes and reads them | no search for END goes on that far, so `ffhdef` and all that adds a card or a block there give 203 (KEY_OUT_BOUNDS) |
| bytes behind the last HDU that are none, when blocks are inserted before them | 252 | they move like all others |
| rows that are cut off, or a heap that starts within the rows | clears bytes of these rows whenever it closes the table | the table gets no new rows and loses neither rows nor columns. The error comes before any change |
| a new array for a row whose old one is not wholly inside of the heap | writes over the old one | gets a new place |
| a damaged header that has NAXIS2, PCOUNT or another size twice, when rows or columns go away | changes the second one, although the first one counts. Then nobody can read the table | changes the first one |
| arrays in the heap that share bytes, when it is packed again | get their own copies, for which there may be no room | stay as they are |
| a section of an image, such as `file.fits[1:9,1:9]`, when a keyword of the file has other characters than the standard allows, such as `IRAF-B/P` | 207 (BAD_KEYCHAR) | the card comes along as it is |
| **Images** | | |
| pixels | `ffppr` and others | `fits_write_pixels`, which takes a number of threads |
| a `progress` function that uses the file which is being written | has no such function | 1 (PROGRAM_ERROR), because it would wait for itself |
| pixels of a compressed image | can change parts of tiles, for which it unpacks them and packs them again | they come once, right after the image was created: all at once, or whole rows of tiles, one band behind the other |
| an image that its codec cannot compress | fails when the pixels come | fails when it is created, before anything is written |
| `fits_set_compression_type(NOCOMPRESS)` | writes tiles that are not compressed, for tests of its own | writes a plain image |
| floats close to the largest ones of their type, when they are quantized | come back as infinite ones, or as none, with all others of their tile | their tile is packed as it is |
| the lowest pixels of a tile, when its steps are finer than the numbers around them | can come back as missing ones, or as 0 | the tile is packed as it is |
| HCOMPRESS_1 with integers of 8 or 16 bits | adds them in 32 bits, so that tiles with a side of more than 2^22 or 2^15 pixels come back as other numbers | 413 (DATA_COMPRESSION_ERR) when the image is created. Files with such tiles are read with 64 bits, as Astropy writes them |
| a compressed image whose tiles can need more than 2^31 bytes | has places of 32 bits, `1PB`, which Astropy reads as numbers with a sign, and stops at 2^32 | has places of 64 bits, `1QB` |
| tiles with GZIP or BZIP2 | are packed by zlib and libbzip2 | are packed by other encoders. They have other bytes, and unpack to the same numbers |
| **Tables** | | |
| rows written behind the end, then `ffirow`, then more rows behind the end | leaves the last ones out of NAXIS2 | counts all of them |
| blocks behind the last HDU that are no HDU, such as one from `ffiblk`, when rows need more room | moves them if that is one block, and writes over them if it is more | always moves them |
| a gap between the rows and the heap, as THEAP can leave it | counts it on top of PCOUNT, although the standard counts it in PCOUNT. So it does not find the HDUs behind, and writes over them | the next HDU is where one begins, first of all where the standard says. The gap goes away before rows move or the heap gets longer. Then both mean the same |
| a column goes away whose unit, or another text of it, has several cards | leaves the cards CONTINUE, which then belong to the text of the card before | removes them, too |
| a column goes away, and one behind it has a card like `TTYPE3='X'` or `HIERARCH TTYPE3 = 'X'` | writes a blank over the `=` of the first, and leaves the number of the second | gives both their new number |
| a table that gets more than one new block | goes to all HDUs behind on the way, and closes the table for that. So `maxhdu`, the length of the longest array in TFORM and the end that `ffghadll` gives are up to date | they are when the table is closed or left |
| rows that have to move before anybody has written them, as in a new table | 107 or 108, because they are not in the file yet | works. They are 0 |
| a new row, when the heap is empty and there is a THEAP | leaves THEAP, and the first array overwrites the row | THEAP follows |
| a THEAP that points into the rows | ends the HDU there, so that it does not find the next one | the next HDU is where one begins, first of all where the standard says |
| the same, when the heap is empty | puts the heap there, and new rows can overwrite the next HDU | the heap begins behind the rows |
| a scale that `ffpscl` or `fftscl` has set, when a call needs more than one new block | is forgotten, and the next numbers are stored without it | stays until the header is read again |
| a column that has room for no descriptor, such as `0PJ` | takes the bytes of the next column for one | 308 (BAD_ELEM_NUM) |
| `ffpcn` for less than 0 elements | does nothing, or gives 306 | 306 (NEG_BYTES) |
| what nobody has written, in new rows and arrays | can be what was there before | is 0 |
| integers with 64 bits that do not fit into 32 | lose their upper bits, without an error | become the limit, with 412 (NUM_OVERFLOW), as other types do in both |
| numbers in a column of bits with variable length (`PX`) | the descriptor counts bytes | the descriptor counts bits, as the FITS standard wants |
| `ffgdessll` for rows or columns that the table does not have | gives any numbers | 307 (BAD_ROW_NUM) or 302 (BAD_COL_NUM) |
| missing numbers from `ffpcn` in a column of complex ones | puts them where a complex number with that index would be, which can be in a new row | each is where the number would be |
| `ffpclu` for several texts in one row, such as in a column `12A4` | only the first one becomes a missing one | all of them do |
| `ffpclu` that goes on behind the end of an array of variable length | writes somewhere behind it | stops at its end |
| columns with the codes S, U and V (signed bytes, unsigned numbers of 16 and 32 bits) | reads the codes, and cannot write the numbers | writes them |
| values of a type that the column cannot take | an error after the table has grown | the same error before |
| a text of more than 28,799 bytes | an error | works |
| `ffgcno` with some wildcards, such as `#*` | never ends | ends |
| **Messages** | | |
| `ffgerr` | knows all statuses | knows those that this library returns |
| the stack of messages | does not say why the system did not write something | also says why the system did not write something, and says nothing about ZSCALE and ZZERO when a compressed image does not need them, or about the end of a header where a search has begun behind it |
| a pointer that is NULL | often ends the program | 115 (NULL_INPUT_PTR), or nobody hears that answer |

## The parts

| Module | What it does |
| --- | --- |
| `errors`, `status` | the stack of messages, and the status codes with their texts |
| `names` | what a file name asks for |
| `open` | opening and creating files, and going to what their names ask for |
| `packed` | files that are packed as a whole |
| `section` | a copy of a file in memory with nothing but a part of its image |
| `storage` | bytes of a file on disk or in memory, read and written through a few windows |
| `file` | an open file: its HDUs, the one that is current, moving, inserting and removing blocks, checksums |
| `header` | the cards of the current HDU: finding, reading, adding, changing, removing |
| `structure` | from a header to the layout of an image or a table |
| `cards` | one card: from a name, a value and a comment to 80 bytes, and back |
| `formats` | TFORM and what follows from it |
| `numbers` | conversions from all number types to those of a file, with scaling and overflow, and from and to text |
| `keys` | keywords with typed values, on top of `header` and `cards` |
| `images` | creating images, and writing their pixels |
| `compressed` | the same for compressed ones |
| `tables` | creating tables, reading and writing whole rows, inserting and removing rows, and removing columns |
| `cells` | writing values into columns: numbers, truth values, bits, texts and missing ones |
| `heap` | arrays of variable length: their descriptors, a place for new ones, and throwing away what nobody uses |
| `c` | the C interface: one function per name in `fitsio.h`, each a few lines long |

`errors`, `names`, `cards`, `formats` and `numbers` know nothing about files. `File`, the struct in `file`, is what C
calls `FITSfile`. It is `#[repr(C)]` and starts with the members that `fitsio.h` shows, which are the truth and not a
copy. What only Rust needs comes after them.

Everything outside of `c` is safe Rust. A function there takes the status, turns pointers into slices and texts, and
calls one function of a module. Where answers go stays a pointer (`Out` in `c/pointers.rs`), because C programs give the
same variable for all that they do not want. Functions of the modules return `Done<T>`, which is `Result<T, Fail>`, and
a `Fail` means that the messages are on the stack already:

```rust
return fail(status::BAD_DIMEN, format!("this image has {naxis} axes"));
```

## Tests

    export CFITSIO_TREE=…/torchfits/extern/cfitsio     # the patched source, which extern/vendor.sh makes
    pytest compat/tests                                # builds both libraries when they are not there

A test for a function calls it on many inputs, ordinary and odd ones, in both libraries. Where a function takes a
number, text or a header, a loop over random ones finds what nobody thought of. Rust's own tests are for what no C
function shows.

[tests/test_calls.py](tests/test_calls.py) has at least one call of each function with a file. It makes them after an
error, with NULL, with one variable for all outputs, after a scale was set, and on a closed file. A new function needs a
line there.

One test, [tests/attack.rs](tests/attack.rs), calls the functions at random on damaged files and compares nothing:
the library only has to survive. Whoever changes how files are read should let it run for some minutes, with checks for
overflows:

    TORCHFITS_FUZZ=100000 CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true \
        cargo test --release -p torchfits-compat --test attack
