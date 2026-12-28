# The gate

The gate decides whether an engine is correct, and whether it is faster than the best one so far. No person takes part.
It assumes that the author of an engine wants to pass, by mistake or by design, without doing the work.

    python -m gate judge ../rust/tiles/engines/rice_cells/lockstep-avx512

in the folder `lab` prints one sentence, keeps it in the ledger, and ends with 0 (accepted), 1 (rejected) or 2 (no
answer, because the machine or the gate has a problem). A kernel takes about a minute and a reader up to five, plus the
time that others measure on the same machine. The name of a `.toml` file instead of a folder judges one of several
versions.

## How a verdict comes about

1. **Copy.** The gate copies the folder, and those packages of a reader that have no version.
2. **Build.** The commands of `engine.toml` run in a sandbox without network, which shows the engine, `kernels.h` and
   the compilers of the machine. Two builds have to give the same library, whose hash is in the ledger.
3. **Seed.** Only now the gate draws the seed of all problems, so nobody can know them while an engine is written.
4. **Probes.** A kernel gets 3,000 problems (for `hcompress_boxes` 1,500) and a reader 500, and every bit of the answers
   is compared. A kernel gets each problem three times: with a closed page behind every array, with one in front of it,
   and from four threads at once, with arrays that start anywhere and with its static memory closed after the first
   call. After each call, the registers of the caller and the state of the processor have to be what they were. 300
   problems go to the `checked` build. A reader also gets three images that are open at once, and 3,000 tiny cutouts in
   one call.
5. **Damage.** 1,000 damaged streams or 200 damaged files. The engine may refuse them, but it has to come back within
   its bounds, and the bytes behind a stream may not change what it says. A kernel that does not refuse a stream has to
   give the end states of the reference.
6. **Old problems.** What an engine has failed at comes back for every later one, so nobody gets through by trying again
   until the seed is kind. Problems with answers count only for the gate that gave them, and damaged ones always.
7. **Contest.** The engine and the best one so far work on the same questions in turns.
8. **Verdict.** An engine that gets here is accepted. It is promoted, and so becomes the engine to beat, when it is more
   than 1.05 times as fast, or when there is no other.

When the best engine fails in the contest, it is asked again on its own. When it fails there too, it loses its place,
and the next best one races instead. When it fails twice, but only next to the new one, there is no answer.

## How the time is measured

**On the clock or not at all.** A process is stopped between two questions. The clock starts before the question is
visible, and ends when the answer is there. CPU time at any other moment is added. When an engine wakes itself, what it
takes from the other one does not count for that one, and doing it often is a reason for a rejection.

**With checks.** Each session is a new process on one core, and each engine has its own copy of every file. The answers
of readers are compared as in the probes. Kernels answer to a clerk, a second process on the same core. It hands out a
few problems at a time, keeps the clock, and compares an eighth of all answers, at places that nobody can foresee. In
every session one stream of each question is damaged, or a reader gets a file whose end is missing. A kernel that needs
less than half the time when a question comes again keeps results, and is rejected.

**With questions that nobody knows.** Kernels get random numbers to convert, or cells of real images in which the
differences between neighbours were shuffled. A few hold what is rare: raw blocks, very long codes, missing pixels.
Readers get copies of the real files, in which the image is moved round and neighbours have changed places, because a
reader could know the masks of the corpus by heart. Two images come once more without compression, because that is how
archives store most of them. Readers are asked for 1,000 cutouts of each image and for 10, and both include `open`, so
it does not pay to decode everything in advance. No place is asked for twice, so it does not pay to remember cutouts
either. A time below the limit of the machine means that the limit is wrong, and the verdict says so.

**With a range that assumes nothing about the noise.** The gain of a session is the geometric mean over all questions.
The range comes from the order of the gains, as in a sign test. Its lower end is above 1.05 when a kernel wins 12 of 15
sessions by more than that, or a reader 6 of 6. The contest ends as soon as this is out of reach.

**With one risk for all.** Engines come day and night, and one of them would be lucky in the end. So all that race
against the same best one share a risk of 5%. The first gets half of it, the next a sixth, then a twelfth, and so on.
After 10 that have lost, a reader has to win 12 of 12, and each doubling of their number adds two sessions. When gains
scatter by 2.2%, as with three other agents at work, an engine that is 8% faster is promoted in 95% (kernel) or 53%
(reader) of all cases, after 10 others in 20% or 28%, and one that is 15% faster always.

## How to write an engine that passes

- **Start from an accepted engine**, and read [the contract](../../rust/docs/contract.md) and what
  [interfaces.md](interfaces.md) says about `engine.toml`.
- **A kernel can use memory and nothing else**, at most 2 GB. A file, a thread, a signal handler or a socket ends it.
  Its `checked` build finds mistakes inside its own arrays, where no closed page lies. The gate brings GCC's library for
  that, which also serves Rust.
- **A reader can compute with one thread, and use 2 GB and the packages that it names.** Up to 31 more threads may exist
  as long as they wait. It cannot start processes or write files, and `mmap` without a file has to be private.
- **`prepare` has 5 minutes for a file, and 15 for all files together.** It is called for a few hundred files, each time
  in a new process, so what it imports counts as well.
- **After a rejection**, the verdict names the smallest problem that shows it, which `numpy.load` reads. Its names are
  those of the classes in `gate/batches.py`. `python -m gate judge FOLDER --seed 208512` poses the same problems again.
  That verdict is not kept, because its problems were known.

## The ledger

`lab/ledger/`, or `$TORCHFITS_LEDGER`, holds `ledger.jsonl` with one verdict per line, the problems that engines failed
at, and by their hash the sources of every engine and the packages without a version. So new Rust code of torchfits
races against the old one, although the engine around both is the same. git ignores the folder.

A verdict counts for one kind of processor, and for the names and the bytes of the sources that it was about. So each
machine begins with an empty ledger. [The page about the engines](../../rust/tiles/engines/README.md) sums up the
verdicts on those that are compiled into torchfits. They come from the time when this code was in a repository of its
own.

- `python -m gate ledger check` finds every change in the past, because each line holds the hash of the line before. It
  cannot see that lines are missing at the end. So write the last hash down somewhere else, for example in a commit
  message, and pass it to the next `python -m gate ledger check HASH`.
- `python -m gate ledger show` prints all verdicts in short, and `show 17` the whole line 17.
- `python -m gate ledger replay` judges every engine again, with its old seed and rival, and lists the verdicts that
  differ. Run it after each change to the gate or the probes. New probes give new problems for the same seed.
- `python -m gate scoreboard` shows the limit divided by the time for the best engines, with the widest gap first.

## What it needs

Linux on x86-64 or 64-bit ARM, bubblewrap, a C compiler, and an ordinary user, or root in a container that may make
namespaces. Ubuntu 24.04 forbids ordinary users to make them, until
`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`. Where the sandbox has a hole, the gate judges nothing.

## What it cannot see

- **An engine that behaves while it is judged** and not afterwards, a `checked` build from other code, or a build that
  rarely gives another library. Compare the hash of the library that you use with `steps.build.library`.
- **A rare mistake, at first.** With twelve seeds, three readers that are right otherwise crashed in 2, 8 and 9
  verdicts. Once a crash is found, every later engine gets the same file.
- **Sizes that it never tries.** No call has more than 20,000 cells, 140,000 pixels in a cell or 70,001 values, and no
  stream has a megabyte. A kernel that counts bits in a signed integer fails only beyond 256 MB.
- **What is slow without being wrong.** Only cells of 64, 128 and 256 pixels in blocks of 32 are timed, and boxes only
  in tiles of 100 x 100 pixels without `SCALE` and smoothing.
- **Up to 63 bytes behind `out`**, which is aligned to 64 bytes. A kernel could write back what it has read there, and
  undo what another thread has just written.
- **What a kernel hides on purpose in its own process.** It can change the harness in memory. So the checks of
  registers, processor and static memory find mistakes, not malice. Answers, faults and time come from outside.
- **Rare faults between threads.** Shared memory on the heap shows only when two calls meet in it, and a leak only from
  1 MB on and on sound streams.
- **A reader that is careless only while it is timed**, unless the end of the file is missing, or one that reads memory
  which is not its own without a crash or a wrong pixel.
- **Attempts without a verdict.** A reader can end itself as Linux ends programs when memory runs out, and anybody can
  stop the gate. Then no line in the ledger counts the attempt.
- **Threads on a busy machine, or now and then.** A reader is rejected when it keeps more than 1.2 cores busy for more
  than a twentieth of its answers, so not while other work takes them. In the contest every engine has a single core.
- **A whole image in memory**, when its pixels fit into the size of the file and 64 MB.
- **What is in an installed package.** The ledger has its version and the hash of its files, but not of `__pycache__`.
  Two readers share these files, so one can push them out of memory before the other one needs them.
- **Work that ignores `/tmp/bolide-timing.lock`**, which the gate takes while it measures. It can cost an engine its
  promotion. The range does not know what slows one engine down for all of a verdict.
- **Who can write to the ledger or change the gate.** Then only the hash that was noted elsewhere or a replay shows it.
