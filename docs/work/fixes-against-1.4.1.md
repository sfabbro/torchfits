# Are the fixes of torchfits 1.4.2 real bugs?

2026-12-29. Of the 109 fixes up to c1058953, 107 have tests of their own. I ran those tests against torchfits 1.4.1 as released on PyPI,
on Linux. A test that fails there shows that 1.4.1 behaves in the way that the fix repairs.

- **104 of 109** are confirmed in 1.4.1.
- The other 5: two need macOS or CephFS and were not tried, and three have no effect that a user of torchfits sees.
- In 12 fixes, 30% or more of the changed lines came from an earlier fix of 1.4.2. The tests of all 12 fail with 1.4.1 too, so they
  complete an earlier fix, and I found none that repairs new damage. A mistake that I repaired before I committed a fix does not
  show here.

What this does not show: I wrote the tests myself, so they prove what 1.4.1 does, and not that every case matters in
practice. The three groups are my own sorting.

## Wrong or lost data, or the wrong file, without an error (59)

| Commit | Fix | Confirmed in 1.4.1 | What 1.4.1 does (first failing test) |
|---|---|---|---|
| bf276569 | io: let threads that change one file wait for each other | yes | changes of one thread are lost |
| 4e076def | header: continue a text that a HIERARCH card cannot hold | yes | assert "it's 'xxxxxx...xxxxxxxxxxxxz" == "it's 'xxxxxx...xxxxxxxxxxxz'" - it's 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx |
| 1024af18 | io: write tensors with the signs PyTorch keeps in a flag | yes | assert (False) + where False = <built-in method equal of Tensor object at 0x7f8ab6df2940>(tensor([-1., -2., -3., -4.])) + where <b |
| 1ee1d60f | io: read one version of a file that another program replaces | yes | AssertionError: assert ([tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=t |
| 2d1b2c3d | cfitsio: compare the pixels in a tile with the size of the tile | yes | AssertionError: assert [[4.654327858....0, 0.0, ...]] == [[3.0, 3.5, 4....0, 5.5, ...]] [+3 more lines; full report in element tex |
| 0099d312 | io: keep open files, datasets and commands to one version of a file | yes | AssertionError: a mixture after look 9 [+1 more line; full report in element text] |
| 3a49a93f | io: keep a scan to its file when a link goes to another one | yes | AssertionError: assert [3, 3, 3, 3, 3, 3, ...] == [3, 3, 3, 3, 3, 3, ...] Right contains 50 more items, first extra item: 3 Full d |
| 6b951064 | table: read and copy every text of a cell that holds several | yes | AssertionError: assert ['ab', 'h'] == ['ab cdefg', 'h ijk'] At index 0 diff: 'ab' != 'ab cdefg' Full diff: (-: missing in left sid |
| 9034ff8b | table: store the texts of an array, not how Python prints it | yes | assert [['ab', 'cdef... ''", ", 'q"]] == [['ab', 'cdef...'p', '', 'q']] At index 2 diff: ["['m'", ", 'n", "n',"] != ['m', 'nn', 'o |
| b93f9326 | table: keep the places of shorter texts in a later batch | yes | AssertionError: assert [['ab', 'cdef...y', 'zz', '']] == [['ab', 'cdef...', 'y', 'zz']] At index 2 diff: ['x y', 'zz', ''] != ['x' |
| 522ba692 | table: refuse astropy values in another unit than their column | yes | Failed: DID NOT RAISE ValueError |
| 3fcfe960 | table: refuse integers that a null in their list would round | yes | Failed: arrow: {'v': [[1.152921504606847e+18, nan], [1.0, 2.0]]} |
| b3c42b8d | table: keep the values beside a null in an unsigned column | yes | AssertionError: assert [1, 922337203...2036854775885] == [1, 5, None] At index 1 diff: 9223372036854775813 != 5 Full diff: (-: mis |
| 5a402edb | table: write a missing cell of a vector column as nulls, not as zeros | yes | AssertionError: assert [[1, 2, 3], [...0], [4, 0, 6]] == [[1, 2, 3], [... [4, None, 6]] At index 1 diff: [0, 0, 0] != [None, None, |
| db3c4b30 | table: store unsigned integers under a floating-point format as they are | yes | AssertionError: E [+3 more lines; full report in element text] |
| 79b82b9a | table: keep or refuse 64-bit integers in later batches of a stream | yes | AssertionError: assert [[], [1152921...504606846976]] == [[], [1152921...504606846977]] At index 1 diff: [1152921504606846976] !=  |
| 3397a575 | table: keep the sign of int8 values in rows added to other columns | yes | AssertionError: assert [[255, 5], [1...], [127, 254]] == [[-1, 5], [-1...0], [127, -2]] At index 0 diff: [255, 5] != [-1, 5] Full  |
| a7008547 | table: keep large unsigned integers beside small ones in added lists | yes | AssertionError: assert [[1], [2, 3],...5808, 3], [3]] == [[1], [2, 3],...5809, 3], [3]] At index 2 diff: [9223372036854775808, 3]  |
| 8b35bf84 | table: write missing complex numbers in lists as NaN in both parts | yes | AssertionError: assert np.False_ + where np.False_ = <built-in method all of numpy.ndarray object at 0x7f02c09d8990>() + where <bu |
| b1d8e640 | remote: begin a download again when the server has another version of the file | yes | AssertionError: assert [1.0, 2.0] == [2] At index 0 diff: 1.0 != 2 Left contains one more item: 2.0 Full diff: (-: missing in left |
| d293accc | remote: leave other files in the folder of `TORCHFITS_RANGE_CACHE` alone | yes | torchfits._errors.FITSFileNotFoundError: FITS file not found: my-galaxy.fits |
| 11b90230 | remote: read a URL again when its local copy was evicted between two steps | yes | AssertionError: assert [[0.0], [2.0], [3.0], [4.0]] == [[1], [2], [3], [4]] At index 0 diff: [0.0] != [1] Full diff: (-: missing i |
| 9914c90b | remote: keep objects of the same name on other servers apart in the cache | yes | AssertionError: assert ('s3://sky/a.fits' != 's3://sky/a.fits') + where 's3://sky/a.fits' = <torchfits._sources.objstore.ObjectSto |
| 0fffbacf | table: keep all keywords of a column with it when `drop_columns` removes others | yes | AssertionError: assert {'TUNIT3': 'm...AX3': 99, ...} == {'TUNIT3': 'm...AX3': 99, ...} Omitting 25 identical items, use -vv to sh |
| d5ab1b6d | table: keep the masks of masked arrays in a list | yes | AssertionError: assert [[-7777, 5], ...606846977, 6]] == [[None, 5], [...606846977, 6]] At index 0 diff: [-7777, 5] != [None, 5] F |
| a1d0d9a8 | data: look for a relative path in the current folder | yes | assert [0.0] == [1] At index 0 diff: 0.0 != 1 Full diff: (-: missing in left side, +: extra in left side) [ - 1, + 0.0, ] |
| ad2080a8 | cfitsio: keep the pixels of wide 16-bit images in HCOMPRESS_1 | yes | AssertionError: assert False [+6 more lines; full report in element text] |
| 6863a71d | compress: keep the 16-bit pixels of very wide images in HCOMPRESS_1 | yes | AssertionError: assert False [+6 more lines; full report in element text] |
| aa2441c5 | compress: leave ZSCALE and ZZERO out of a compressed image | yes | AssertionError: assert False [+6 more lines; full report in element text] |
| 5088ccfb | cfitsio: keep the pixels of tiles that cannot be quantized | yes | AssertionError: 100000.0 assert np.float64(9999999999997.0) <= np.float64(0.0078225) [+4 more lines; full report in element text] |
| 783bbfac | image: quantize the pixels of a compressed stream once | yes | AssertionError: assert 16 == 17 [+1 more line; full report in element text] |
| e6620bb5 | io: keep undefined pixels of images quantized with huge steps | yes | AssertionError: assert False [+6 more lines; full report in element text] |
| 2aab5cda | transforms: take the ivar back in the inverse of a stretch | yes | AssertionError: Tensor-likes are not close! Mismatched elements: 298 / 298 (100.0%) Greatest absolute difference: 149.497676141246 |
| e748c502 | transforms: leave a pixel that lacks a band without a color | yes | assert tensor(False) + where tensor(False) = <built-in method all of Tensor object at 0x7f06a171b520>() + where <built-in method a |
| a3d08697 | image: keep the place on the sky of every cutout and section | yes | AssertionError: Not equal to tolerance rtol=0, atol=1e-09 Mismatched elements: 132 / 132 (100%) First 5 mismatches are at indices: |
| a6ddc8d7 | table: write a missing category as a null and not as the last one | yes | assert b"SIMPLE = ...0\x00\x00\x00" == b"SIMPLE = ...0\x00\x00\x00" At index 5814 diff: b'a' != b' ' Full diff: (-: missing in lef |
| 13ad7833 | table: keep large integers that insert_column gets as Python objects | yes | AssertionError: assert [9.2233720368...073709552e+19] == [922337203685...4073709551615] At index 0 diff: 9.223372036854776e+18 !=  |
| 3dacbc0a | cli: refuse to convert tables into one whose columns mean other things | yes | AssertionError: assert 0 == 2 + where 0 = join(PosixPath('test_other_units_fits_0'), 'fits') |
| 02bd51aa | cli: transform the first image of a file | yes | AssertionError: The values for attribute 'shape' do not match: torch.Size([0]) != torch.Size([4, 5]). |
| a8a8052a | table: keep the value of large integers beside nulls in pandas | yes | AssertionError: assert 'float64' == 'Int64' - Int64 + float64 |
| 8fee2b4d | table: tell the scale of the dates in a VOTable and in astropy | yes | AssertionError: assert dtype('O') == dtype('<M8[ns]') + where dtype('O') = <MaskedColumn name='TIME' dtype='object' unit='s' lengt |
| 38a63395 | transforms: keep weight maps of integers | yes | AssertionError: Tensor-likes are not close! Mismatched elements: 2034 / 2048 (99.3%) Greatest absolute difference: 4482.1494140625 |
| bbd4c5e4 | data: give each worker and rank its own random numbers | yes | assert 50 == 80 + where 50 = len({6177, 38955, 83616, 117442, 120825, 447543, ...}) + where {6177, 38955, 83616, 117442, 120825, 4 |
| 0a4b4fe7 | cli: remove only files of the cache with cache prune | yes | AssertionError: assert 15 == (6 - 1) + where 15 = <built-in method count of str object at 0x55e2d263ccc0>('would remove') [+5 more |
| b5dd804a | io: write the parameters of random groups exactly, or not at all | yes | AssertionError: assert False + where False = <built-in method equal of type object at 0x7fbec1ae7600>(tensor([3.3356e-09, 6.6713e- |
| 2994c4d6 | table: keep large integers in categories of pandas with missing cells | yes | AssertionError: assert [9007199254740992.0, nan, 3.0] == [9007199254740993, None, 3] At index 0 diff: 9007199254740992.0 != 900719 |
| 3bf46385 | table: keep large integers of scans and of cells with several in pandas | yes | AssertionError: assert [1, None, 900...7199254740996] == [1, None, 900...7199254740995] At index 2 diff: 9007199254740992 != 90071 |
| 743d2a2a | table: drop a column of an ASCII table without bytes of other columns | yes | AssertionError: assert {'FLUX': [123... ['xx', 'yy']} == {'FLUX': [-12... ['xx', 'yy']} Omitting 1 identical items, use -vv to sho |
| 0a528f58 | table: keep the texts of new rows where another column has the same bytes | yes | AssertionError: assert ['2023- 0-16'... '2024- 0-15'] == ['2023-08-16'... '2024-07-15'] At index 0 diff: '2023- 0-16' != '2023-08- |
| 693006a9 | table: read all numbers of Ew.d fields in ASCII tables | yes | AssertionError: (1193, [('9094947017729283389E-31', 9.094947017729282e-13, 9.094947017729284e-13), ('9094947017729283390E-31', 9.0 |
| 5f7677aa | table: let every card of a column go with it | yes | AssertionError: assert {'TPC2_1': 0....1B': 0.1, ...} == {'TP2': 1, 'T...'TS2': 4, ...} Omitting 13 identical items, use -vv to sh |
| 0f2c0070 | table: keep texts of any length when a table is written again | yes | AssertionError: assert 'PB(22)' == 'PA(22)' - PA(22) ? ^ + PB(22) ? ^ |
| d00a2c31 | cli: compare each table of convert with all before it | yes | AssertionError: assert 0 == 2 + where 0 = join(PosixPath('test_light_curves_of_two_missi0'), 'fits') |
| c61107c9 | table: refuse values that a column in memory cannot hold in append_rows | yes | Failed: DID NOT RAISE ValueError |
| 90d94224 | hdu: keep the HDUs of open lists right when this process changes the file | yes | Failed: DID NOT RAISE RuntimeError |
| c9c89af5 | cfitsio: read the right pixels from a file that was open at a fork | yes | wrong pixels in 116 of the reads after a fork |
| 33d3ea4e | io: leave the unfinished files of a process to it alone | yes | a child removes, publishes or damages the file of its parent |
| f412e7ef | data: give each rank its own part however it and its workers start | yes | AssertionError: assert [0, 1, 2, 3, 4, 5, ...] == [1, 3, 5, 7, 9, 11] At index 0 diff: 0 != 1 Left contains 6 more items, first ex |
| 0dfda18e | cache: write one download from two computers into two files | yes | assert '{"etag": "\\...ified": null}' == '{"etag": "\\..."size": 4096}' - {"etag": "\"v1\"", "last_modified": null, "size": 4096}  |

## An error, a crash or a hang where there should be none (35)

| Commit | Fix | Confirmed in 1.4.1 | What 1.4.1 does (first failing test) |
|---|---|---|---|
| e9c7c1df | cache: keep pinned and offline entries in cleanup_downloaded_file | yes | AssertionError: assert (not True) + where True = <function cleanup_downloaded_file at 0x7fb355a996c0>(PosixPath('5a17958cd19a029c0 |
| 0bda6370 | io: move more than 2 GiB at once on macOS | no | not tried: only macOS refuses more than 2 GiB in one call |
| 1c9d59b2 | core: let forked children read while the threads of the parent did | yes | child processes end by the alarm of 20 s: they wait for ever |
| 8c2de748 | data: read a FitsTableDataset subclass and keep its table unchanged | yes | TypeError: stack(): argument 'tensors' (position 1) must be tuple of Tensors, not _TableRowBatch |
| ac3afcdb | cfitsio: do not write past the buffer of an HCOMPRESS tile with one row | yes | AssertionError: child exited with -11 (negative = killed by that signal) Failed to read FITS file 'hcomp-row.fits': Error reading  |
| a1bd6904 | cfitsio: stop the size of a data unit from overflowing | yes | AssertionError: assert 3 == 2 + where 3 = <function read_num_hdus at 0x7f12cd4b2480>('huge.fits') + where <function read_num_hdus  |
| 9f02e98a | cfitsio: refuse an HCOMPRESS tile with too many bit planes | yes | AssertionError: READ (4, 200) assert False + where False = <built-in method startswith of str object at 0x7f7aefc307b0>('RAISED')  |
| 2ca6ad41 | cfitsio: read valid compressed images that it refused or misread | yes | RuntimeError: Failed to read FITS file 'tile.fits': Error reading image data: status=410 msg=illegal datatype code value |
| 36ec5ebb | table: read tables that have a column without elements | yes | RuntimeError: Failed to read FITS file 'table.fits': Failed to read table extension: TFORM repeat count must be positive for colum |
| e172194e | table: add and change rows of a table with a PA column | yes | TypeError: Column 's' VLA code 'A' is not supported |
| f95001bd | table: keep 64-bit integers of Arrow lists exact in added rows | yes | ValueError: Column 'v' has integer FITS format '2K': 1 value(s) fall outside [0, 18446744073709551615] (uint64); nothing was writt |
| 846d6364 | table: replace a signed-byte or unsigned column by nulls only | yes | OverflowError: Python integer -128 out of bounds for uint8 |
| 27e78e5f | table: take booleans in the lists of an object column for changes of rows | yes | RuntimeError: Failed to append rows in FITS table: bad binary table datatype |
| 86cc4f9e | table: keep the type of an Arrow or polars list column without a value | yes | ValueError: Dictionary table writes currently require CFITSIO-native column types (numeric/bool/complex, strings, or VLA lists). U |
| c641dff9 | data: let forked workers begin without the locks and slots of their parent | yes | AssertionError: assert [1.0, 2.0] == [2] At index 0 diff: 1.0 != 2 Left contains one more item: 2.0 Full diff: (-: missing in left |
| 8dce42d7 | remote: open a new connection when the server has closed the idle ones | yes | http.client.RemoteDisconnected: Remote end closed connection without response |
| c60a9c7d | cache: keep the copy and the pin of a file while a refresh fetches it | yes | assert tensor(1.) == 2 |
| 7845eef2 | cache: keep every file that `stage(pin=True)` fetches | yes | torchfits._errors.FITSFileNotFoundError: FITS file not found: 5af99658178177d7489372370f502d29.fits |
| 24b26f48 | cache: pin a decoded entry that another process has just made | yes | TimeoutError: PERLIMIT: hangs |
| 9a38332f | data: fetch a file again that left the cache before a dataset read it | yes | torchfits._errors.FITSFileNotFoundError: FITS file not found: 742b37c5c2aa14b5131fe103e4b9df0d.fits |
| fbec0fd9 | remote: go on with a scan of a URL when its local copy is evicted | yes | RuntimeError: Could not open FITS file: 02aa866e96fe050c10e9626387cf1bfe-ba1ee594fe24-c842b93c40ccaed6.fits (failed to find or ope |
| 43099ef5 | remote: try again after a server error, whatever the object is called | yes | AssertionError: assert <class 'torchfits._sources.base.SourceAuthError'> is TransientFetchError + where <class 'torchfits._sources |
| 43aedbce | remote: read from object stores in workers that were forked | yes | a forked worker crashes or hangs |
| 76b78da9 | remote: try again when a server refuses or resets a connection | yes | OSError: http://127.0.0.1:38793/a.fits: <urlopen error failed to connect to 127.0.0.1: [Errno 104] Connection reset by peer> |
| 3739e0f9 | table: refuse a missing row in a stream whose column has no `TNULL` | yes | RuntimeError: std::bad_cast |
| f177e70b | remote: try again when an object changes while its transfer breaks | yes | OSError: s3://sky/a.fits: Generic S3 error: HTTP error: request or response body error |
| 1a886161 | compress: write compressed images with more than 4 GiB of tiles | yes | AssertionError: assert False + where False = <built-in method startswith of str object at 0x7f16b4851530>('1QB') + where <built-in |
| 5f732509 | compress: take images of any height in HCOMPRESS_1 | yes | RuntimeError: Failed to write FITS file 'image.fits': Error creating compressed image: status=413 msg=error compressing image |
| f57a7f64 | transforms: keep the gradients beside a missing pixel | yes | RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.DoubleTensor  |
| eb1267b9 | table: find the members of a group whose location has escapes | yes | AssertionError: assert 'a%20b.fits' == 'a b.fits' - raw data/a b.fits ?  |
| 69f3e31c | remote: ask a busy server again before stage(refresh=True) gives up | yes | torchfits._sources.base.TransientFetchError: http://127.0.0.1:32915/a.fits: HTTP 503 Service Unavailable |
| 87102354 | remote: ask a busy object store again whatever numbers are in its answer | yes | AssertionError: assert <class 'torchfits._sources.base.SourceAuthError'> is <class 'torchfits._sources.base.TransientFetchError'>  |
| a4261891 | core: let a forked child read files that a thread of its parent was reading | yes | a child waits for ever |
| 224b2fbf | cache: let several users share a cache folder | yes | PermissionError: [Errno 13] Permission denied: '.d327f1056ba9011ef6407484f411ec55.fits.lock' |
| c1058953 | cache: keep the shared copy of a file until a node has copied it | yes | FileNotFoundError: [Errno 2] No such file or directory: 'af8d0215570df5b092530d6ef2c1dea4.fits' |

## Messages, speed, housekeeping of the cache, input that should be refused (15)

| Commit | Fix | Confirmed in 1.4.1 | What 1.4.1 does (first failing test) |
|---|---|---|---|
| aeb507e7 | ztable: refuse a compressed table whose heap size overflows | no | no visible fault: another check refuses the file; undefined behaviour in C++ |
| 6c62dba1 | cfitsio: keep reads apart in the cache of decompressed tiles | no | no visible fault in torchfits: only for users of the C++ core |
| 93bf0876 | table: name the column that cannot be written | no | no wrong result: only the message was unclear |
| d3e5794e | errors: say where the image is when a cutout or a dataset gets no image | yes | RuntimeError: SubsetReader requires at least 2D image HDU |
| 9147665c | cache: remove the older of two entries first within one clock step | yes | AssertionError: assert [PosixPath('/...ys.tfblocks')] == [PosixPath('/...ys.tfblocks')] At index 0 diff: PosixPath('d84077df59fad1 |
| 8c0caad9 | warnings: name the line of the program in every warning about a value | yes | AssertionError: assert ['write.py'] == ['… At index 0 diff: 'write.py' != 'test_warnings_name_the |
| 25d2acf2 | table: write cells of many numbers without taking each one in Python | yes | assert 80004 < 100 + where 80004 = len([1, 1, 1, 1, 1, 1, ...]) |
| 6f9aaeeb | cfitsio: keep the message about a too large number in its buffer | yes | AssertionError: assert ['412', 'Rang... '4567890123'] == ['412', 'Rang...234567890123'] Left contains one more item: '4567890123'  |
| 05f6d4bc | table: refuse a file name that selects another HDU than hdu= | yes | Failed: DID NOT RAISE ValueError |
| 615a0d75 | io: refuse an edit that would fill up a file that was cut off | yes | Failed: DID NOT RAISE TruncatedFITSError |
| 37f5289f | header: keep every blank card in Header.update | yes | AssertionError: assert [('Z', 0), ('... 2), ('C', 3)] == [('Z', 0), ('...('', ''), ...] At index 1 diff: ('', 'first') != ('', 'ow |
| ca36378f | hdu: write the empty primary of an opened file with NAXIS = 0 | yes | AssertionError: assert [(1, 0), (2, ...1, 0), (1, 0)] == [(0, None), (...None), (1, 0)] At index 0 diff: (1, 0) != (0, None) Full  |
| 2040be73 | data: fetch the files that the sampler picks, not their neighbours | yes | AssertionError: assert {5, 6, 7, 8, 9, 10, ...} == {5, 12, 30} Extra items in the left set: 6 7 8 9 10... ...Full output truncated |
| 995d53b7 | remote: close the files of the range cache, and keep it to its budget | yes | AssertionError: assert 5 == 1 [+4 more lines; full report in element text] |
| 30fbd7bd | cache: keep parts of remote files on CephFS too | no | not tried: needs CephFS, where it was found (CANFAR) |
