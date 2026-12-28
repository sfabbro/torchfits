"""Does it pay to decode survey images on the GPU? This is the experiment, and README.md says how to run it.

Every number goes into a JSON file as soon as it is known, so a session that is killed still leaves results. No step may
take longer than its budget, and one that fails does not stop the others.
"""

import argparse
import contextlib
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import cells
import cuda
import numpy as np

HERE = Path(__file__).resolve().parent
SURVEYS = ("ps1", "cfht", "ls10", "des")
ROUTES = ("cpu", "gather", "mapped", "resident")
SIZES = (64, 160)
MOST_WORKERS = 16


class Full:
    seconds = 0.5  # for one measurement
    image_bytes = 240e6  # every image is repeated until it has this size, so that it fits into no cache
    batch_px = 2**20
    cells_per_launch = [2**k for k in range(8, 19, 2)]
    copy_bytes = [2**k for k in range(16, 29, 2)]
    peak_rounds = 20000
    triad = 2**26
    networks = {"small": [64, 256, 64], "large": [64, 1024, 1024, 64]}


class Quick(Full):
    """Next to nothing of everything, for the test in emulation."""

    seconds = 0.004
    image_bytes = 1
    batch_px = 2**14
    cells_per_launch = [256, 1024]
    copy_bytes = [2**16, 2**20]
    peak_rounds = 2
    triad = 2**14
    networks = {"small": [64, 16, 64], "large": [64, 32, 32, 64]}


class Experiment:
    def __init__(self, out, minutes, settings):
        self.out, self.settings = out, settings
        self.deadline = time.monotonic() + 60 * minutes
        self.results = {"started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "steps": {}, "rows": []}
        self.host = cells.Host(HERE, cells.usable_libraries()[0])
        self.cores = min(available_cores(), MOST_WORKERS)

    # ---- the frame ----------------------------------------------------------------------------------------------

    def run(self, step, function, budget):
        """One step. Whatever goes wrong in there ends up in the file, and the next step starts."""
        start = time.monotonic()
        self.step, self.until, self.cut = step, min(start + budget, self.deadline), False
        print(f"\n== {step}: {function.__doc__.splitlines()[0]}", flush=True)
        try:
            if self.late():
                status = "no time left"
            else:
                function(self)
                status = "cut short" if self.cut else "ok"
        except Exception:
            status = traceback.format_exc()
            print(status, file=sys.stderr)
        self.results["steps"][step] = {"status": status, "seconds": round(time.monotonic() - start, 1)}
        self.save()

    def late(self):
        """Steps ask this before every measurement, and stop when the answer is yes."""
        self.cut = time.monotonic() >= self.until
        return self.cut

    def note(self, **row):
        """One measurement."""
        self.results["rows"].append({"step": self.step, **row})
        self.save()
        text = (f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "spread")
        print("  " + " ".join(text), flush=True)

    def save(self):
        part = self.out.with_suffix(".part")
        part.write_text(json.dumps(self.results, indent=1, default=lambda x: x.item()))
        part.replace(self.out)

    def rows(self, step, **conditions):
        found = (r for r in self.results["rows"] if r["step"] == step)
        return [r for r in found if all(r.get(k) == v for k, v in conditions.items())]

    # ---- the GPU ------------------------------------------------------------------------------------------------

    def connect(self):
        if self.cores > 7:  # by default there are 8 hardware queues, and streams that share one wait for each other
            os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
        self.gpu = cuda.GPU()
        files = [HERE / f for f in ("kernels-sm_90.cubin", "kernels-sm_90.ptx", "kernels-any.ptx")]
        chosen = self.gpu.load([f.read_bytes() for f in files], files[1].read_bytes())
        self.results["gpu"] = {"name": self.gpu.name(), "kernels": files[chosen].name}
        self.dither = self.gpu.upload(self.host.dither)
        self.streams = [self.gpu.stream() for _ in range(self.cores + 1)]  # one per worker, and one for training

    @contextlib.contextmanager
    def image(self, name, once=False):
        """A survey image in pinned host memory (`mapped` is its address for the GPU) and in GPU memory (`resident`)."""
        with np.load(HERE / f"{name}.npz") as file:
            parts = dict(file)
        copies = 1 if once else max(int(self.settings.image_bytes // len(parts["data"])), 1)
        s = cells.Survey(self.host, parts, copies, self.gpu.pinned)
        s.name = name
        s.mapped, s.resident = self.gpu.address(s.data), self.gpu.upload(s.data)
        try:
            yield s
        finally:
            self.gpu.wait()
            self.gpu.free(s.resident)
            self.gpu.free_pinned(s.data)

    def batch(self, survey, size, route):
        n = max(self.settings.batch_px // size**2, 1)
        if route == "cpu":
            return cells.CpuBatch(self.gpu, survey, n, size)
        return cells.GpuBatch(self.gpu, survey, n, size, None if route == "gather" else getattr(survey, route))

    def seconds_per_call(self, queue_work):
        """The median of five samples, and their range. queue_work() returns before the GPU has done it."""

        def sample(repeats):
            start = time.perf_counter()
            for _ in range(repeats):
                queue_work()
            self.gpu.wait()
            return (time.perf_counter() - start) / repeats

        sample(1)
        repeats = min(int(self.settings.seconds / 5 / sample(1)) + 1, 500)
        samples = [sample(repeats) for _ in range(5)]
        return float(np.median(samples)), [min(samples), max(samples)]


def available_cores():
    """The cores that this process may use, which in a container can be fewer than the machine has."""
    n = len(os.sched_getaffinity(0))
    with contextlib.suppress(OSError, ValueError):
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        n = min(n, int(quota) // int(period))
    with contextlib.suppress(OSError, ValueError):
        quota, period = (int(Path(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us").read_text()) for k in ("quota", "period"))
        n = min(n, quota // period) if quota > 0 else n
    return max(n, 1)


# ---- the steps ---------------------------------------------------------------------------------------------------


def host(x):
    """The CPU has to find the pixels that CFITSIO found, because its answers judge the GPU. The faster kernel stays."""
    cpu = dict(re.findall(r"^(.+?)\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE))
    memory = int(re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6
    threads = int(cpu.get("siblings", 1)) // int(cpu.get("cpu cores", 1))
    model = cpu.get("model name", platform.machine())
    x.note(cpu=model, cores=available_cores(), threads_per_core=threads, memory_gb=memory)
    total = {cells.Host(HERE, name): 0.0 for name in cells.usable_libraries()}
    for name in SURVEYS:
        with np.load(HERE / f"{name}.npz") as file:
            parts = dict(file)
        for kernel in total:
            s = cells.Survey(kernel, parts)
            table = s.whole_tiles(10**9)
            table["out"] = np.arange(len(table)) % 128 * s.cell_px  # stay in the cache, as in a cutout
            pixels, seconds = np.empty(128 * s.cell_px, "i4"), []
            for _ in range(3):
                start = time.perf_counter()
                assert s.decode(table, pixels) == 0
                seconds.append(time.perf_counter() - start)
            total[kernel] += min(seconds)
            bits, rate = 8 * len(parts["data"]) / s.pixels.size, s.pixels.size / min(seconds) / 1e9
            x.note(survey=name, kernel=kernel.name, bits_per_px=bits, gpix_per_s=rate)
            assert not s.n_damaged and np.array_equal(cells.digest(s.pixels), parts["integers"]), name
            assert np.array_equal(cells.digest(s.strips()), parts["floats"]), name
    x.host = min(total, key=total.get)
    x.note(chosen=x.host.name)


def machine(x):
    """What the GPU is, and how fast it is at things that are easy to count."""
    gpu = x.gpu
    x.note(driver=gpu.driver_version(), python=platform.python_version(), numpy=np.__version__)
    fields = "name driver_version clocks.sm clocks.max.sm clocks.mem power.limit mig.mode.current pcie.link.gen.current"
    for options in (["-L"], ["--query-gpu=" + fields.replace(" ", ","), "--format=csv"]):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            done = subprocess.run(["nvidia-smi", *options], capture_output=True, text=True, timeout=20)
            x.note(nvidia_smi=re.sub(r" \(UUID: .*?\)", "", done.stdout + done.stderr).strip())
    names = "clock_khz multiprocessors ecc memory_clock_khz bus_bits l2_bytes copy_engines major minor".split()
    facts = dict(zip(names, map(gpu.attribute, (13, 16, 32, 36, 37, 38, 40, 75, 76))))
    x.note(name=gpu.name(), free_bytes=gpu.memory()[0], total_bytes=gpu.memory()[1], **facts)

    blocks, threads, rounds = 8 * facts["multiprocessors"], 256, x.settings.peak_rounds
    elapsed, sink = gpu.allocate(16 * blocks), gpu.allocate(16)
    for kernel, seed in (("peak_float", 0.5), ("peak_int", 3)):
        seconds, _ = x.seconds_per_call(lambda: gpu.launch(kernel, blocks, threads, rounds, seed, elapsed, sink))
        cycles, nanoseconds = gpu.download(elapsed, (blocks, 2), "u8").T
        clock, gops = float(np.median(cycles / nanoseconds)), blocks * threads * rounds * 64 / seconds / 1e9
        x.note(kernel=kernel, clock_ghz=clock, gops_per_s=gops)
    n = x.settings.triad
    a, b = gpu.upload(np.zeros(n, "f4")), gpu.upload(np.zeros(n, "f4"))
    seconds, _ = x.seconds_per_call(lambda: gpu.launch("update", -(-n // 256), 256, a, b, n, 0.5))
    x.note(kernel="update", memory_gb_per_s=12 * n / seconds / 1e9)
    gpu.free(elapsed, sink, a, b)


def equality(x):
    """Every pixel of the four images on the GPU, for every cell size and layout, and cutouts on every route."""
    rng = np.random.default_rng(1)
    for name in SURVEYS:
        with x.image(name, once=True) as s:
            for s.cell_px in (64, 128, 256):
                wrong = {k: cells.wrong_cells(x.gpu, s, s.resident, k) for k in ("cells", "warps", "nowhere")}
                for size in SIZES:
                    for route in ROUTES:
                        batch = x.batch(s, size, route)
                        batch.prepare(s.corners(rng, batch.n, size))
                        batch.send(x.streams[0], x.dither)
                        wrong[f"{route} {size}"] = batch.wrong_cutouts()
                        batch.close()
                x.note(survey=name, cell_px=s.cell_px, wrong=wrong)
    assert not any(any(row["wrong"].values()) for row in x.rows("equality")), "the GPU finds other pixels"


def bus(x):
    """Copies between the host and the GPU, and the time of the smallest things that the GPU can do."""
    gpu, stream, sizes = x.gpu, x.streams[0], x.settings.copy_bytes
    device, pinned = gpu.allocate(sizes[-1]), gpu.pinned(sizes[-1])
    for memory, array in (("pinned", pinned), ("pageable", np.ones(sizes[-1], "u1"))):
        for n in sizes:
            if x.late():
                return
            there, _ = x.seconds_per_call(lambda: gpu.copy_in(device, array[:n], stream))
            back, _ = x.seconds_per_call(lambda: gpu.copy_out(array[:n], device, stream))
            x.note(memory=memory, bytes=n, to_gpu_gb_per_s=n / there / 1e9, to_host_gb_per_s=n / back / 1e9)
    actions = {
        "copy of 4 bytes": lambda: gpu.copy_in(device, pinned[:4], stream),
        "empty kernel": lambda: gpu.launch("gate", 1, 1, device, device, 0, stream=stream),
    }
    for what, act in actions.items():
        alone, queued = [], []
        for _ in range(100):
            start = time.perf_counter()
            act()
            queued.append(time.perf_counter() - start)
            gpu.wait()
            alone.append(time.perf_counter() - start)
        many, _ = x.seconds_per_call(act)
        x.note(what=what, us=1e6 * np.median(alone), us_to_queue=1e6 * np.median(queued), us_in_a_row=1e6 * many)
    gpu.free(device)
    gpu.free_pinned(pinned)


def decode(x):
    """The decoder alone: whole tiles, by cell size, cells per launch, and layout of the output."""
    gpu = x.gpu
    ends, n_bad = gpu.allocate(8 * x.settings.cells_per_launch[-1]), gpu.upload(np.zeros(1, "u4"))
    for name in SURVEYS:
        with x.image(name) as s:
            for s.cell_px in (64, 128, 256):
                for layout, sizes in (
                    ("cells", x.settings.cells_per_launch),
                    ("warps", x.settings.cells_per_launch[-2:-1]),
                    ("nowhere", x.settings.cells_per_launch[-2:-1]),
                ):
                    table = s.whole_tiles(sizes[-1], layout)
                    on_gpu, out = gpu.upload(table), gpu.allocate(4 * s.cell_px * (len(table) + 32))
                    for n in sizes:
                        if x.late():
                            return
                        n = min(n, len(table))
                        where = s.resident, on_gpu, n, out, ends, n_bad
                        seconds, spread = x.seconds_per_call(
                            lambda: cells.rice_cells(gpu, s.bytepix, *where, layout=layout)
                        )
                        assert not gpu.download(n_bad, 1, "u4")[0], "the GPU finds other pixels"
                        rate = table["n_px"][:n].sum() / seconds / 1e9
                        x.note(survey=name, cell_px=s.cell_px, layout=layout, cells=n, gpix_per_s=rate, spread=spread)
                    gpu.free(on_gpu, out)
    gpu.free(ends, n_bad)


def stages(x):
    """Where the time of one batch goes, on the CPU and on the GPU, when nothing else runs."""
    gpu, stream, rng = x.gpu, x.streams[0], np.random.default_rng(2)
    marks = [gpu.event() for _ in range(4)]
    for name in SURVEYS:
        with x.image(name) as s:
            for s.cell_px in (128, 64):
                for size in SIZES:
                    for route in ROUTES:
                        if x.late():
                            return
                        batch, times = x.batch(s, size, route), []
                        parts = batch.stages(x.dither)
                        for _ in range(12):
                            corners = s.corners(rng, batch.n, size)
                            start = time.perf_counter()
                            batch.prepare(corners)
                            prepared = time.perf_counter()
                            gpu.record(marks[0], stream)
                            for act, mark in zip(parts.values(), marks[1:]):
                                act(stream)
                                gpu.record(mark, stream)
                            queued = time.perf_counter()
                            gpu.wait()
                            on_gpu = [gpu.seconds(a, b) for a, b in zip(marks, marks[1 : len(parts) + 1])]
                            times.append([prepared - start, queued - prepared, *on_gpu])
                        names = ["cpu_prepare", "cpu_queue", *(f"gpu_{k}" for k in parts)]
                        ms = dict(zip(names, (1000 * np.median(times[2:], 0)).tolist()))
                        x.note(survey=name, cell_px=s.cell_px, size=size, route=route, ms=ms, **batch.weight())
                        batch.close()


class Loader:
    """Threads that prepare batches at random positions, each with the work of one core, and send them to the GPU."""

    def __init__(self, x, survey, size, route, workers):
        self.x, self.free, self.ready = x, queue.SimpleQueue(), queue.SimpleQueue()
        self.batches = [x.batch(survey, size, route) for _ in range(2 * workers + 1)]
        self.threads = [threading.Thread(target=self._work, args=(i,), daemon=True) for i in range(workers)]
        for batch in self.batches:
            self.free.put(batch)
        for thread in self.threads:
            thread.start()

    def _work(self, i):
        gpu, rng = self.x.gpu, np.random.default_rng(i)
        try:
            gpu.use()
            while batch := self.free.get():
                gpu.wait(batch.done)
                gpu.wait(batch.used)
                batch.prepare(batch.survey.corners(rng, batch.n, batch.size))
                batch.send(self.x.streams[i], self.x.dither)
                self.ready.put(batch)
        except Exception as problem:
            self.ready.put(problem)

    def next(self):
        batch = self.ready.get(timeout=30)
        if isinstance(batch, Exception):
            raise batch
        return batch

    def give_back(self, batch):
        self.free.put(batch)

    def close(self):
        """Stops the threads. The last batch is compared with the CPU's answer."""
        with contextlib.suppress(queue.Empty):
            while True:
                self.free.get_nowait()
        for _ in self.threads:
            self.free.put(None)
        for thread in self.threads:
            thread.join()
        self.x.gpu.wait()
        wrong = self.batches[0].wrong_cutouts()
        for batch in self.batches:
            batch.close()
        assert not wrong


def deliver(x, survey, size, route, workers):
    """Gigapixels per second into GPU memory, and the seconds of CPU cores that each of them takes."""
    loader = Loader(x, survey, size, route, workers)
    try:
        for _ in range(2 * len(loader.batches)):
            loader.give_back(loader.next())
        start, cpu, n = time.perf_counter(), time.process_time(), 0
        while time.perf_counter() - start < x.settings.seconds:
            loader.give_back(loader.next())
            n += 1
        gpix = n * loader.batches[0].n * size**2 / 1e9
        rate, cost = gpix / (time.perf_counter() - start), (time.process_time() - cpu) / gpix
    finally:
        loader.close()
    x.note(
        survey=survey.name,
        size=size,
        cell_px=survey.cell_px,
        route=route,
        workers=workers,
        gpix_per_s=rate,
        core_s_per_gpix=cost,
    )


def delivery(x):
    """From compressed bytes in host memory to float32 cutouts in GPU memory, on 1, 2, 4 and all cores."""
    for name in SURVEYS:
        with x.image(name) as s:
            for size in SIZES:
                for workers in sorted({n for n in (1, 2, 4, x.cores) if n <= x.cores}):
                    for route in ROUTES:
                        if x.late():
                            return
                        deliver(x, s, size, route, workers)


def cell_sizes(x):
    """The same on all cores, for other cell sizes."""
    for name in SURVEYS:
        with x.image(name) as s:
            for s.cell_px in (64, 256):
                for size in SIZES:
                    for route in ROUTES:
                        if x.late():
                            return
                        deliver(x, s, size, route, x.cores)


class Network:
    """An autoencoder for patches of 8 x 8 pixels, trained by gradient descent. See kernels.cu."""

    RATE = 0.05

    def __init__(self, gpu, widths, n, seed=0):
        """`widths` are the numbers per patch in every layer, and n is the number of patches, a multiple of 4."""
        rng = np.random.default_rng(seed)
        self.gpu, self.widths, self.n = gpu, widths, n
        self.weights = [
            gpu.upload(rng.normal(0, (2 / a) ** 0.5, (a, b)).astype("f4")) for a, b in zip(widths, widths[1:])
        ]
        self.gradients = [gpu.allocate(4 * a * b) for a, b in zip(widths, widths[1:])]
        self.values = [gpu.allocate(4 * n * w) for w in widths]
        self.errors = [gpu.allocate(4 * n * w) for w in widths[:-1]]
        self.loss = gpu.upload(np.zeros(1, "f4"))  # the sum of all squared errors so far

    def operations(self):
        """Multiply-adds per step."""
        layers = [a * b for a, b in zip(self.widths, self.widths[1:])]
        return self.n * (3 * sum(layers) - layers[0])

    def step(self, images, size, stream):
        gpu, n, w, values = self.gpu, self.n, self.widths, self.values

        def each(kernel, count, *arguments):
            gpu.launch(kernel, -(-count // 256), 256, *arguments, stream=stream)

        def product(kernel, a, b, rows, columns, inner, c):
            gpu.launch(
                kernel, (-(-columns // 32), -(-rows // 64)), (8, 16), a, b, rows, columns, inner, c, stream=stream
            )

        gpu.launch("patches", -(-n // 4), (64, 4), images, size, size, n, values[0], stream=stream)
        for i, weights in enumerate(self.weights):
            product("product", values[i], weights, n, w[i + 1], w[i], values[i + 1])
            if i + 2 < len(w):
                each("gate", n * w[i + 1], values[i + 1], values[i + 1], n * w[i + 1])
        error, count = values[-1], n * w[-1]
        each("error", -(-count // 256), error, values[0], count, 2 / count, self.loss)
        for i in reversed(range(len(self.weights))):
            product("product_turned_a", values[i], error, w[i], w[i + 1], n, self.gradients[i])
            if i:
                product("product_turned_b", error, self.weights[i], n, w[i], w[i + 1], self.errors[i])
                each("gate", n * w[i], self.errors[i], values[i], n * w[i])
                error = self.errors[i]
            each("update", w[i] * w[i + 1], self.weights[i], self.gradients[i], w[i] * w[i + 1], self.RATE)

    def close(self):
        self.gpu.free(*self.weights, *self.gradients, *self.values, *self.errors, self.loss)


class SameBatches:
    """Takes the place of a loader: the same three batches in turn, which cost nothing.

    With every step it also sends some prepared batches of one route. So the GPU does the loading while it trains, but
    no CPU has to keep up, and the extra time per step is what the route costs the GPU.
    """

    def __init__(self, x, survey, size, route=None, extra=0):
        self.x, self.extra, self.i = x, extra, 0
        rng = np.random.default_rng(4)
        self.batches = [x.batch(survey, size, "cpu") for _ in range(3)]
        self.others = [x.batch(survey, size, route) for _ in range(min(extra, 6))]
        for batch in self.batches + self.others:
            batch.prepare(survey.corners(rng, batch.n, size))
            batch.send(x.streams[0], x.dither)
        x.gpu.wait()

    def next(self):
        batch, self.i = self.batches[self.i % 3], self.i + 1
        self.x.gpu.wait(batch.used)
        for k in range(self.extra):
            self.others[k % len(self.others)].send(self.x.streams[0], self.x.dither)
        self.x.gpu.record(batch.done, self.x.streams[0])
        return batch

    def give_back(self, batch):
        pass

    def close(self):
        self.x.gpu.wait()
        for batch in self.batches + self.others:
            batch.close()


def seconds_per_step(x, network, batches, n):
    """Of n training steps, as the GPU sees it, after a few that do not count."""
    gpu, stream, first, last = x.gpu, x.streams[-1], x.gpu.event(), x.gpu.event()
    try:
        for i in range(n + 5):
            if i == 5:
                gpu.record(first, stream)
            batch = batches.next()
            gpu.follow(stream, batch.done)
            network.step(batch.out, batch.size, stream)
            gpu.record(batch.used, stream)
            batches.give_back(batch)
        gpu.record(last, stream)
        gpu.wait(last)
        return gpu.seconds(first, last) / n
    finally:
        batches.close()
        gpu.drop(first, last)


def training(x):
    """A network trains, and is fed by each route. How much slower are its steps?"""
    size = 64
    for name in ("ls10", "ps1"):
        with x.image(name) as s:
            for label, widths in x.settings.networks.items():
                n = max(x.settings.batch_px // size**2, 1) * (size // 8) ** 2
                network = Network(x.gpu, widths, n)
                once = seconds_per_step(x, network, SameBatches(x, s, size), 3)
                steps = min(max(int(2 * x.settings.seconds / once), 5), 2000)
                gpix = n * 64 / 1e9
                for route in ROUTES:
                    if x.late():
                        return
                    batch = x.batch(s, size, route)
                    batch.prepare(s.corners(np.random.default_rng(3), batch.n, size))
                    alone, _ = x.seconds_per_call(lambda: batch.send(x.streams[0], x.dither))
                    batch.close()
                    extra = min(max(round(0.3 * once / alone), 1), 64)
                    pairs = []
                    for _ in range(3):
                        without = seconds_per_step(x, network, SameBatches(x, s, size), steps)
                        pairs.append(
                            (without, seconds_per_step(x, network, SameBatches(x, s, size, route, extra), steps))
                        )
                    without, burdened = np.median(pairs, 0)
                    fed = seconds_per_step(x, network, Loader(x, s, size, route, x.cores), steps)
                    x.note(
                        survey=name,
                        network=label,
                        route=route,
                        ms_per_step=1000 * without,
                        extra_batches=extra,
                        ms_with_extra=1000 * burdened,
                        gpu_s_per_gpix=(burdened - without) / extra / gpix,
                        gpu_s_per_gpix_alone=alone / gpix,
                        ms_when_fed=1000 * fed,
                        network_gpix_per_s=gpix / without,
                        gflop_per_s=2 * network.operations() / without / 1e9,
                    )
                loss = x.gpu.download(network.loss, 1, "f4")[0]
                assert np.isfinite(loss), "the network diverged"
                network.close()


def torch_training(x):
    """The same with a convolutional network of torch, where torch is installed."""
    try:
        import torch
        from torch import nn
    except ImportError as problem:
        x.note(torch=str(problem))
        return
    x.note(torch=torch.__version__, cuda=torch.cuda.is_available())
    if not torch.cuda.is_available():
        return

    def block(a, b, stride):
        layers = [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        return layers + [nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

    size, n = 64, max(x.settings.batch_px // 64**2, 2)
    layers = block(1, 32, 1) + block(32, 64, 2) + block(64, 128, 2) + block(128, 256, 2)
    model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
    model = model.cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), fused=True)
    images = torch.randn(n, 1, size, size, device="cuda").to(memory_format=torch.channels_last)
    labels = torch.randint(10, (n,), device="cuda")

    def seconds(steps, others=(), extra=0):
        for i in range(steps + 5):
            if i == 5:
                x.gpu.wait()
                start = time.perf_counter()
            for k in range(extra):
                others[k % len(others)].send(x.streams[0], x.dither)
            with torch.autocast("cuda", torch.bfloat16):
                loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss.item()
        x.gpu.wait()
        return (time.perf_counter() - start) / steps

    with x.image("ls10") as s:
        once, gpix = seconds(5), n * size**2 / 1e9
        steps = max(int(2 * x.settings.seconds / once), 5)
        for route in ("cpu", "gather", "resident"):
            if x.late():
                return
            others = [x.batch(s, size, route) for _ in range(6)]
            for batch in others:
                batch.prepare(s.corners(np.random.default_rng(3), batch.n, size))
            alone, _ = x.seconds_per_call(lambda: others[0].send(x.streams[0], x.dither))
            extra = min(max(round(0.3 * once / alone), 1), 64)
            without, burdened = np.median([(seconds(steps), seconds(steps, others, extra)) for _ in range(3)], 0)
            x.note(
                survey="ls10",
                network="torch",
                route=route,
                ms_per_step=1000 * without,
                extra_batches=extra,
                ms_with_extra=1000 * burdened,
                gpu_s_per_gpix=(burdened - without) / extra / gpix,
                network_gpix_per_s=gpix / without,
            )
            x.gpu.wait()
            for batch in others:
                batch.close()


def damage(x):
    """Damaged streams have to be noticed, and must not hurt. This comes last, because a crash would end everything."""
    rng = np.random.default_rng(5)
    for bytepix in (1, 2, 4):
        streams = [rng.bytes(int(n)) for n in rng.integers(1, 2000, 2000)] + [bytes(2000), b"\xff" * 2000]
        starts = np.zeros(len(streams), cells.STATE)
        starts["bit"] = rng.integers(0, 16000, len(streams))
        noticed = cells.decode_streams(x.gpu, streams, starts, bytepix, cells.BLOCK, 256)[0] == -1
        x.note(bytepix=bytepix, streams=len(streams), noticed=noticed)
        assert noticed
    with x.image("ls10", once=True) as s:
        assert not cells.wrong_cells(x.gpu, s, s.resident, "cells"), "the GPU does not decode any more"


STEPS = [  # and how many seconds each may take
    ("machine", machine, 30),
    ("bus", bus, 40),
    ("equality", equality, 60),
    ("decode", decode, 100),
    ("stages", stages, 40),
    ("delivery", delivery, 150),
    ("training", training, 180),
    ("torch", torch_training, 60),
    ("cell sizes", cell_sizes, 60),
    ("damage", damage, 15),
]


# ---- the answer --------------------------------------------------------------------------------------------------


def summary(x):
    """What gpu/README.md expects, and the median of what was measured."""

    def median(key, step, **conditions):
        found = [row[key] for row in x.rows(step, **conditions) if key in row]
        return float(np.median(found)) if found else None

    def decoding(survey, cell_px=128, layout="cells"):
        n = x.settings.cells_per_launch[-2]
        return median("gpix_per_s", "decode", survey=survey, cell_px=cell_px, layout=layout, cells=n)

    def by_route(key, step, **conditions):
        return {route: median(key, step, route=route, **conditions) for route in ROUTES}

    copies = median("to_gpu_gb_per_s", "bus", memory="pinned", bytes=x.settings.copy_bytes[-1])
    alone = by_route("gpu_s_per_gpix_alone", "training")
    taken = by_route("gpu_s_per_gpix", "training", network="large")
    cores = by_route("core_s_per_gpix", "delivery", size=64)
    eaten = {network: median("network_gpix_per_s", "training", network=network) for network in ("small", "large")}
    lines = [
        ("clock, GHz", "1.7 (1.2 to 2.0)", median("clock_ghz", "machine", kernel="peak_float")),
        ("memory of the slice, GB/s", "400 (300 to 480)", median("memory_gb_per_s", "machine")),
        ("copies from pinned memory, GB/s", "25 (10 to 55)", copies),
        ("decoding ps1, Gpix/s", "35 (15 to 80)", decoding("ps1")),
        ("decoding cfht, Gpix/s", "60 (25 to 110)", decoding("cfht")),
        ("decoding des, Gpix/s", "50 (20 to 100)", decoding("des")),
        ("decoding ls10, Gpix/s", "50 (20 to 100)", decoding("ls10")),
        ("decoding ls10, cells of 64 pixels, Gpix/s", "45 (18 to 90)", decoding("ls10", cell_px=64)),
        ("decoding ls10, cells side by side, Gpix/s", "55 (20 to 110)", decoding("ls10", layout="warps")),
        ("decoding ls10, writing no pixels, Gpix/s", "80 (30 to 140)", decoding("ls10", layout="nowhere")),
        ("GPU seconds per Gpix, alone: cpu", "0.16 (0.07 to 0.4)", alone["cpu"]),
        ("GPU seconds per Gpix, alone: gather", "0.3 (0.15 to 0.8)", alone["gather"]),
        ("GPU seconds per Gpix, alone: mapped", "0.3 (0.15 to 1)", alone["mapped"]),
        ("GPU seconds per Gpix, alone: resident", "0.16 (0.08 to 0.35)", alone["resident"]),
        ("GPU seconds per Gpix, taken from training: cpu", "0.01 (0 to 0.05)", taken["cpu"]),
        ("GPU seconds per Gpix, taken from training: gather", "0.09 (0.04 to 0.2)", taken["gather"]),
        ("GPU seconds per Gpix, taken from training: mapped", "0.2 (0.05 to 0.6)", taken["mapped"]),
        ("GPU seconds per Gpix, taken from training: resident", "0.08 (0.04 to 0.2)", taken["resident"]),
        ("core seconds per Gpix: cpu", "4.5 (3 to 8)", cores["cpu"]),
        ("core seconds per Gpix: gather", "2 (0.8 to 4)", cores["gather"]),
        ("core seconds per Gpix: mapped", "1 (0.5 to 2)", cores["mapped"]),
        ("core seconds per Gpix: resident", "1 (0.5 to 2)", cores["resident"]),
        ("the small network eats, Gpix/s", "0.7 (0.2 to 2)", eaten["small"]),
        ("the large network eats, Gpix/s", "0.02 (0.01 to 0.04)", eaten["large"]),
    ]
    x.results["summary"] = [dict(zip(("what", "expected", "measured"), line)) for line in lines]
    print(f"\n{'':52} {'expected':>19} {'measured':>9}")
    for what, expected, measured in lines:
        print(f"{what:52} {expected:>19} {'-' if measured is None else format(measured, '.3g'):>9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    parser.add_argument("--minutes", type=float, default=14, help="stop measuring after this time")
    parser.add_argument("--quick", action="store_true", help="try everything once, for numbers that mean nothing")
    options = parser.parse_args()
    x = Experiment(options.out, options.minutes, Quick if options.quick else Full)

    def stop_when_stuck():
        time.sleep(60 * options.minutes + 45)
        print(f"Stuck. The results so far are in {x.out}.", file=sys.stderr, flush=True)
        os._exit(4)

    threading.Thread(target=stop_when_stuck, daemon=True).start()
    x.run("host", host, 40)
    try:
        x.connect()
    except cuda.DriverError as problem:
        x.results["gpu"] = str(problem)
        x.save()
        print(f"\nNothing to measure on a GPU: {problem}\nThe CPU's side is in {x.out}.", file=sys.stderr)
        return 3
    for name, function, budget in STEPS:
        x.run(name, function, budget)
    x.deadline += 60
    x.run("summary", summary, 30)
    harmless = "ok", "cut short", "no time left"
    failed = [k for k, v in x.results["steps"].items() if v["status"] not in harmless]
    print(f"\n{x.out} has all numbers." + (f" These steps failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
