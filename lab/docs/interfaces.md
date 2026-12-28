# Interfaces of the gate

```
gate/batches.py            a problem with its answer, one class per operation
gate/corpus.py, .toml      the real files: where they come from, their checksum, what each one tests
gate/probes.py             makes problems from real files, from synthetic files, and damaged ones
gate/sandbox.py            runs a program that can reach nothing but its inputs
gate/worker.py, harness.c  what runs inside the sandbox and calls the engine
gate/gate.py               the rules: what an engine has to go through, and when it wins a race
gate/engines.py            reads the folder of an engine, and builds it
gate/sessions.py           a program that runs an engine in the sandbox, and answers questions
gate/problems.py           makes the questions of a race, and keeps problems that engines failed at
gate/ledger.py             keeps every verdict in a chain, and derives the registry and the scoreboard
gate/machine.py, .c        measures the machine: memory, storage, network, processor
gate/limits.py             the time that a perfect engine would need
gate/cli.py                the command `python -m gate`
```

## Engines

An engine is a folder with an `engine.toml`:

```toml
name = "lockstep-avx512"
operation = "rice_cells"          # or hcompress_boxes, to_float32, image_cutouts
about = "Decodes 32 cells at once in AVX-512 registers."
language = "c"
needs = ["avx512f", "avx512bw"]   # processor flags as Linux names them. The gate skips machines without them.

# kernels only
symbol = "rice_cells"             # the exported C function
build = "gcc -std=c17 -O3 -mavx512f -mavx512bw -ffp-contract=off -shared -fPIC -I{include} -o {out} kernel.c"
checked = "gcc -std=c17 -g -O1 -mavx512f -mavx512bw -fsanitize=address,undefined -shared -fPIC -I{include} -o {out} kernel.c"

# readers only
module = "engine.py"
packages = ["fitsio"]             # Python packages that the module imports
```

`{include}` is the folder of [`kernels.h`](../../rust/tiles/include/kernels.h), and `{out}` the library to write.
`checked` builds the same code with a memory checker, `-fsanitize=address`, and every kernel needs it.

A folder can hold several versions of one kernel, which differ in their compiler flags. Each has a `.toml` file of its
own, and `python -m gate judge ../rust/tiles/engines/hcompress_boxes/planes/avx2.toml` judges that one. The name of the
folder alone means its `engine.toml`.

**What ships.** `rust/tiles/build.rs` lists the accepted engines that are compiled into the library, with the flags of
their `build` command. `open_image` takes the fastest ones that the processor can run, and scalar ones where there are
none.

A folder holds text files only, at most 1 MB in all. A reader imports its packages at the top of its module, because the
memory that they take is free only until the first `open`.

## From Python

```python
from gate import probes  # every generator yields (label, batch)

probes.rice_cells(rng, n)  # CellBatch: survey cells and synthetic ones
probes.hcompress_boxes(rng, n)  # BoxBatch: survey masks and synthetic tiles
probes.to_float32(rng, n)  # ScaleBatch
probes.image_cutouts(rng, n, folder=None)  # CutoutBatch, answers from CFITSIO
probes.damaged_cells(rng, n)  # CellBatch without answers
probes.damaged_boxes(rng, n)  # BoxBatch without answers
probes.damaged_files(rng, n, folder)  # CutoutBatch without answers
probes.ENOUGH[name]  # a draw of so many batches leaves no case out

from gate import gate, ledger, limits, machine

profile = machine.measure(storage=None)  # dict, which `python -m gate machine` saves
limit = limits.of_problems(profile, ledger.registry())  # function of a kind and a batch, in seconds or None
verdict = gate.judge(engine, seed=None, limit=limit, against=None)  # a folder, a .toml, or verdict["engine"]
ledger.append(verdict)
ledger.best(operation, machine)  # the accepted engine that is fastest there
```

The same `rng` seed always gives the same problems. The gate draws a new seed for every verdict and writes it to the
ledger, so a verdict can be repeated but not foreseen.

A label says in words what is special about a problem. For a real file it starts with its name and HDU, as in
`PS1 HDU 1: ...`, because the gate times engines on copies of these files.

`python -m gate` ends with 0 for yes, 1 for no, and 2 when there is no answer.
