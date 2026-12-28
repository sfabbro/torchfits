# How requests read

This page is about [open images](../../docs/open-images.md) from the inside: what `torchfits.open_image` and `cutouts`
read, when, and with how many threads. The crate `torchfits-tiles` does all of it, for Python and for C alike.

`open_image` reads the header and the table, and hardly anything else. Without a saved index, a tile is decoded from its
start until its second visit, and from then on the index has its states. [index-format.md](index-format.md) has the
details and the times.

An HDU that was opened by its name is looked for again whenever another program has changed the file. With a saved
index, the name only has to fit the HDU that the index is about. Blanks at the end of a name do not matter, but those at
its beginning do. If a header has EXTNAME, HDUNAME or EXTVER twice, the first one counts.

**Tensors.** The Rust code writes into memory that Python gives it, and knows nothing about tensors.
`src/torchfits/_image/tensors.py` gets this memory: from `torch.empty` and `numpy.empty`, and for any other library from
the C library, as `Numbers`, which that library then takes over with DLPack. It also finds the memory of tensors that
come as `corners`, `out` or `path`. It imports none of these libraries, and `framework` names the only one that is
needed.

**Other languages** call [`torchfits.h`](../tiles/include/torchfits.h), as [from C](from-c.md) shows. A library with
threads of its own reads parts of an image with one thread each. A request that starts threads has to wait for all of
them, and on a busy machine that can take some milliseconds. For everything but reading images, there is
[`fitsio.h`](../compat/include/fitsio.h), whose library has all functions of `torchfits.h` too.

**How requests read.** A request reads the ranges that it needs, `readers` of them at the same time, and ranges closer
than `gap` bytes as one. When the caller gives no numbers, the last reads decide whether the file comes from the page
cache, from a disk in this machine, from another disk or from shared storage, and each of them has numbers of its own.
The page cache had it if the thread did not have to wait, which Linux tells. Elsewhere, and between the others, the
average time decides.

**A file on a disk** is read ahead. The request first tells the system all ranges that it needs next, up to 128 of them.
That takes a few microseconds, and the disk works on them at the same time while the request decodes what is there.
Ranges closer than 8 KB, or 32 KB on a slower disk, are one for the disk, but what lies between them is not copied.
Small ranges that follow each other come with one read.

**A file on shared storage** gets threads that only read, always the parts that come next, while the `threads` of the
request decode those that are there. So decoding costs the caller no more processors than it allows, and the storage
does not wait for it. When those who decode have nothing to do, the number of reads doubles. A disk gets such threads
too, when the process may use more cores than the request has threads. Whoever has read a part also has the system find
the pages for its pixels, because new memory often takes as long as a third of the decoding.

**When an image stays in memory.** torchfits adds up what the reads of an image have cost. When this reaches the cost of
reading all of it, it is read once and kept, unless `keep` is false. So a visit never costs more than about twice as
much as the best plan. A first request for the whole image keeps nothing, because it is often the only one. An image in
the page cache is mapped instead of read, already at an eighth of that cost, and takes no memory of its own. When a
program makes such a file shorter meanwhile, the next request is an error, and the process goes on. bolide's crate
`bolide-map` takes care of that.
