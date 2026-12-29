"""A process that forks while its threads read, as one with a data loader does.

The child has only the thread that forked. A lock that another thread held at
that moment stays locked there for ever, and the child used to wait for it.
"""

import contextlib
import gc
import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
import torch

import torchfits

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

SCRIPT = textwrap.dedent(
    """
    import os, signal, sys, threading, warnings
    import torch, torchfits

    warnings.simplefilter("ignore")  # Python warns about threads and forks
    folder, what = sys.argv[1:]
    images = [os.path.join(folder, f"image{i}.fits") for i in range(16)]
    tables = [os.path.join(folder, f"table{i}.fits") for i in range(16)]
    for image, table in zip(images, tables):
        torchfits.write(image, torch.zeros(4, 4))
        torchfits.insert_hdu(image, torch.ones(4, 4), header={"EXTNAME": "SCI"})
        torchfits.table.write(table, {"a": torch.arange(9)})

    READS = {
        "headers": lambda i: torchfits.read_header(images[i], 0),
        "tables": lambda i: torchfits.table.read_torch(tables[i], hdu=1),
        "where": lambda i: torchfits.table.read_torch(tables[i], hdu=1, where="a > 3"),
        "names": lambda i: torchfits.read(images[i], "SCI"),
        "writes": lambda i: torchfits.write(images[i] + ".new", torch.zeros(4, 4), overwrite=True),
    }
    for read in READS.values():
        read(0)  # so that no thread is in the middle of an import later
    stop = threading.Event()

    def loop(first):
        i = first
        while not stop.is_set():
            i = (i + 1) % 16
            READS[what](i)

    def child():
        signal.alarm(20)
        for name in READS:
            if name != "writes":
                READS[name](0)
        torchfits.write(os.path.join(folder, "child.fits"), torch.zeros(4, 4), overwrite=True)

    sys.setswitchinterval(1e-5)
    threads = [threading.Thread(target=loop, args=(5 * k,)) for k in range(3)]
    for thread in threads:
        thread.start()
    failed = 0
    for _ in range(40):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                child()
                code = 0
            finally:
                os._exit(code)
        failed = os.waitpid(pid, 0)[1]
        if failed:
            break
    stop.set()
    for thread in threads:
        thread.join()
    sys.exit(f"a child ended with status {failed}" if failed else 0)
    """
)


@pytest.mark.parametrize("what", ["headers", "tables", "where", "names", "writes"])
def test_a_child_can_read_and_write(tmp_path, what):
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path), what],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


IMPORTS = textwrap.dedent(
    """
    import os, signal, sys, threading, warnings
    import torchfits

    warnings.simplefilter("ignore")
    folder, what = sys.argv[1:]
    started = threading.Event()
    sys.modules["started"] = started
    sys.path.insert(0, folder)
    torchfits.__path__.append(folder)
    with open(os.path.join(folder, "slow.py"), "w") as file:
        file.write("import sys, time; sys.modules['started'].set(); time.sleep(0.5)")

    def load():
        import torchfits.slow

    def first_use():
        started.set()
        torchfits.table

    def fork():
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            load()
            torchfits.read, torchfits.table.read
            os._exit(0)
        return os.waitpid(pid, 0)[1]

    work = load if what == "module" else first_use
    if what == "itself":  # the thread that forks may be the one that loads it
        with open(os.path.join(folder, "forks.py"), "w") as file:
            file.write("import sys; failed = sys.modules['__main__'].fork()")
        import time
        before = time.monotonic()
        from torchfits.forks import failed
        assert time.monotonic() - before < 5
        sys.exit(failed)
    thread = threading.Thread(target=work)
    thread.start()
    started.wait()
    failed = fork()
    thread.join()
    sys.exit(f"the child ended with status {failed}" if failed else 0)
    """
)


@pytest.mark.parametrize("what", ["module", "first use", "itself"])
def test_a_child_can_load_what_another_thread_was_loading(tmp_path, what):
    script = tmp_path / "script.py"
    script.write_text(IMPORTS)
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path), what],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


AFTER_THE_LAST_LOOK = textwrap.dedent(
    """
    import importlib.machinery, os, signal, sys, threading, types, warnings

    warnings.simplefilter("ignore")
    folder, what = sys.argv[1:]
    here = types.SimpleNamespace(begun=threading.Event(), goes_on=threading.Event())
    sys.modules["here"] = here

    def begin():
        if "torchfits" in sys.modules:
            thread.start()
            here.begun.wait(10)

    # This hook is older than those of torchfits, so it runs after them.
    os.register_at_fork(before=begin)
    import torchfits

    modules = {
        "slow": "import torchfits.slow_part, slow_other; late = lambda: 3",
        "slow_part": "import sys, torchfits.slow; slow = sys.modules['torchfits.slow']",
        "slow_other": "import here; here.begun.set(); here.goes_on.wait(); four = 4",
    }
    for name, text in modules.items():
        with open(os.path.join(folder, name + ".py"), "w") as file:
            file.write(text)
    torchfits.__path__.append(folder)
    sys.path.insert(0, folder)

    class Loader(importlib.machinery.SourceFileLoader):
        def create_module(self, spec):
            here.begun.set()
            here.goes_on.wait()

    class Finder(importlib.machinery.PathFinder):
        @classmethod
        def find_spec(cls, name, path=None, target=None):
            spec = super().find_spec(name, path, target)
            if name == "torchfits.slow":
                spec.loader = Loader(name, spec.origin)
            return spec

    if what == "nothing of it":
        sys.meta_path.insert(0, Finder)

    def use():
        import torchfits.slow
        slow, part = torchfits.slow, sys.modules["torchfits.slow_part"]
        assert part.slow is slow is sys.modules["torchfits.slow"]
        assert part is torchfits.slow_part and slow.late() == 3
        assert slow.slow_other.four == 4
        done.append(1)

    done = []
    thread = threading.Thread(target=use)
    pid = os.fork()
    assert here.begun.is_set()
    if pid == 0:
        signal.alarm(10)
        here.goes_on = threading.Event()
        here.goes_on.set()
        try:
            use()
            torchfits.read, torchfits.table.read
        finally:
            os._exit(0 if done else 1)
    failed = os.waitpid(pid, 0)[1]
    here.goes_on.set()
    thread.join()
    use()
    assert len(done) == 2
    sys.exit(f"the child ended with status {failed}" if failed else 0)
    """
)


AFTER_THE_LONGEST_WAIT = textwrap.dedent(
    """
    import os, signal, sys, threading, types, warnings

    warnings.simplefilter("ignore")
    import torch, torchfits
    from torchfits import Header, HDUNotFoundError, _posix

    folder = sys.argv[1]
    path = os.path.join(folder, "f.fits")
    torchfits.write(path, torch.zeros(2, 2))
    here = types.SimpleNamespace(begun=threading.Event(), goes_on=threading.Event())
    sys.modules["here"] = here
    modules = {
        "slow": "import torchfits.slow_part, slow_other; late = lambda: 3",
        "slow_part": "import torchfits; five = 5",
        "slow_other": "import here; here.begun.set(); here.goes_on.wait(); four = 4",
    }
    for name, text in modules.items():
        with open(os.path.join(folder, name + ".py"), "w") as file:
            file.write(text)
    torchfits.__path__.append(folder)
    sys.path.insert(0, folder)

    def use():
        import torchfits.slow
        assert torchfits.slow.late() == 3
        assert sys.modules["slow_other"].four == 4

    _posix._MOST_WAIT_S = 0.2
    thread = threading.Thread(target=use)
    thread.start()
    here.begun.wait()
    before = {name: it for name, it in sys.modules.items() if name[:9] == "torchfits"}
    pid = os.fork()
    if pid == 0:
        signal.alarm(10)
        here.goes_on = threading.Event()
        here.goes_on.set()
        done = False
        try:
            again = [name for name, it in before.items() if sys.modules.get(name) is not it]
            assert again == ["torchfits.slow"], again
            import torchfits
            assert torchfits.Header is Header
            try:
                torchfits.read_tensor(path, hdu=9)
            except HDUNotFoundError:
                use()
                done = True
        finally:
            os._exit(0 if done else 1)
    failed = os.waitpid(pid, 0)[1]
    here.goes_on.set()
    thread.join()
    sys.exit(f"the child ended with status {failed}" if failed else 0)
    """
)


def test_a_module_that_takes_longer_than_a_fork_waits(tmp_path):
    """All that is complete stays: a second copy of a class is another class."""
    done = subprocess.run(
        [sys.executable, "-c", AFTER_THE_LONGEST_WAIT, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("what", ["nothing of it", "a half of it"])
def test_a_thread_begins_to_load_after_the_last_look(tmp_path, what):
    """At that moment, nothing can keep the fork from happening."""
    done = subprocess.run(
        [sys.executable, "-c", AFTER_THE_LAST_LOOK, str(tmp_path), what],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr


MOMENTS = textwrap.dedent(
    """
    import os, random, signal, sys, threading, time, warnings
    import torchfits
    from torchfits import _posix

    import logging  # as in a program that needs it after the import of torchfits
    warnings.simplefilter("ignore")
    folder = sys.argv[1]
    torchfits.__path__.append(folder)
    started = threading.Event()
    sys.modules["started"] = started
    wrong = []

    def module(name, text):
        with open(os.path.join(folder, name + ".py"), "w") as file:
            file.write(textwrap.dedent(text))

    def fork(in_child=lambda: None):
        before = time.monotonic()
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            in_child()
            os._exit(0)
        assert os.waitpid(pid, 0)[1] == 0
        return time.monotonic() - before

    def in_thread(work):
        def run():
            try:
                work()
            except BaseException as exc:
                wrong.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        started.wait()
        return thread
    """
)

NEW_LOCK = """
module("slow", '''
    import sys, threading, time
    from torchfits import _posix

    sys.modules["started"].set()
    time.sleep(0.3)
    lock = _posix.hold_over_fork(threading.Lock())
    gate = _posix.NoFork()
''')

def use(seconds=0.0):
    from torchfits import slow
    for _ in range(3):
        with slow.lock, slow.gate():
            time.sleep(seconds)

thread = in_thread(lambda: use(0.1))
fork(use)
fork(use)
thread.join()
use()
assert not sys.modules["torchfits.slow"].lock.locked()
"""

LOGGING = """
module("slow", '''
    import logging, sys, time

    sys.modules["started"].set()
    time.sleep(0.3)
    logging.getLogger("somebody")
    from concurrent.futures import ThreadPoolExecutor
''')

def use():
    from torchfits import slow

thread = in_thread(use)
assert fork(use) < 5
thread.join()
"""

OTHER_MODULE = """
module("torch_experiment", '''
    import sys, time

    sys.modules["started"].set()
    time.sleep(3)
''')
sys.path.insert(0, folder)
thread = in_thread(lambda: __import__("torch_experiment"))
assert fork() < 2
thread.join()
"""

INTERRUPTS = """
class Stop(Exception):
    pass

def stop(*_):
    global is_armed
    if is_armed:
        is_armed = False
        raise Stop

is_armed = False
signal.signal(signal.SIGALRM, stop)
sys.unraisablehook = lambda _: None  # Python shows an exception in a hook this way
lock, gate = _posix.hold_over_fork(threading.Lock()), _posix.NoFork()

def work():
    global is_armed
    is_armed = True
    signal.setitimer(signal.ITIMER_REAL, random.uniform(5e-5, 5e-3))
    while is_armed:  # Python goes on after an exception in a hook
        for _ in range(100):
            with gate():
                pass
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)

end = time.monotonic() + 4
while time.monotonic() < end:
    try:
        work()
    except Stop:
        pass
is_armed = False
assert not lock.locked()
if sys.version_info < (3, 14):
    # Since then, an exception can come between any lock and the block behind `with`.
    # The gate then stays shut for forks in other threads, which go on after 10 s.
    assert not gate()._is_owned()
assert not torchfits._ATTR_LOCK._is_owned()
assert not _posix._forks._taken
"""


@pytest.mark.parametrize(
    "script",
    [NEW_LOCK, LOGGING, OTHER_MODULE, INTERRUPTS],
    ids=["a new lock", "logging", "another module", "interrupts"],
)
def test_a_fork_at_a_bad_moment(tmp_path, script):
    path = tmp_path / "script.py"
    end = 'sys.exit(f"the thread: {wrong}" if wrong else 0)'
    path.write_text("\n".join(["import textwrap", MOMENTS, script, end]))
    done = subprocess.run(
        [sys.executable, str(path), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert "Exception ignored" not in done.stderr


SERVERS = textwrap.dedent(
    """
    import faulthandler, os, random, signal, sys, threading, time, traceback, warnings
    from _web import image, serve
    import torchfits
    from torchfits import cache

    warnings.simplefilter("ignore")
    schemes = sys.argv[1].split()

    def value(url):
        # Few pixels, because torch cannot use its own threads in a child.
        return set(torchfits.read(url)[:2, :9].flatten().tolist())

    with serve() as web:
        os.environ.update(
            AWS_ENDPOINT_URL=web.base, AWS_SKIP_SIGNATURE="true",
            AWS_ALLOW_HTTP="true", AWS_REGION="here",
        )
        for number in range(20):
            web.files[f"sky/{number}.fits"] = image(number, side=200)
        stop = threading.Event()

        def url_of(number, scheme):
            name = f"sky/{number}.fits"
            return f"s3://{name}" if scheme == "s3" else web.url(name)

        def loop(seed):
            chance = random.Random(seed)
            while not stop.is_set():
                url = url_of(chance.randrange(20), chance.choice(schemes))
                kind = chance.randrange(4)
                if kind == 0:
                    torchfits.stage(url, refresh=chance.random() < 0.5)
                elif kind == 1:
                    torchfits.read_subset(url, 0, 0, 0, 5, 5)
                elif kind == 2:
                    torchfits.read(url)
                else:
                    torchfits.read_header(url)
                if chance.random() < 0.05 and time.monotonic() > cleared[0] + pause:
                    cleared[0] = time.monotonic()
                    cache.clear_cache(disk=True)

        def child(number, scheme):
            # Not through sys.stderr: another thread can have its lock during the fork,
            # and then nobody gives it back here. That is so for all of Python's files.
            faulthandler.register(signal.SIGALRM, file=2, chain=True)
            signal.alarm(20)
            url = url_of(number, scheme)
            assert value(url) == {number}
            torchfits.stage(url, refresh=True)

        # A transfer gives up if its files go again and again before it is over, which
        # they would do on a busy machine.
        cleared = [time.monotonic()]
        for number in range(3):
            torchfits.stage(url_of(number, schemes[0]), refresh=True)
        pause = max(0.2, 3 * (time.monotonic() - cleared[0]))
        threads = [threading.Thread(target=loop, args=(k,)) for k in range(3)]
        for thread in threads:
            thread.start()
        failed = []
        for i in range(60):
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    child(i % 20, schemes[i % len(schemes)])
                    code = 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    os._exit(code)
            failed.append(os.waitpid(pid, 0)[1])
            if failed[-1]:
                break
        stop.set()
        for thread in threads:
            thread.join()
    sys.exit(f"a child ended with status {failed}" if any(failed) else 0)
    """
)


@pytest.mark.parametrize("schemes", ["http", "s3 http"])
def test_a_child_can_read_from_servers(tmp_path, schemes):
    if "s3" in schemes:
        pytest.importorskip("obstore")
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), *sys.path]),
        "TORCHFITS_CACHE_DIR": str(tmp_path / "cache"),
        "TORCHFITS_ALLOW_PRIVATE_HOSTS": "1",
    }
    done = subprocess.run(
        [sys.executable, "-P", "-c", SERVERS, schemes],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
    )
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="looks into /proc")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_child_has_no_lock_file_of_its_parent(tmp_path):
    """Whatever its threads open and close at the moment of the fork."""
    import fcntl

    from torchfits._sources import base

    stop = threading.Event()

    def take_locks(name):
        while not stop.is_set():
            fd = base.open_lock_file(tmp_path / name, os.O_CREAT | os.O_RDWR, 0o600)
            base.flock_exclusive(fcntl, fd, tmp_path / name)
            base.close_lock_file(fcntl, fd)

    def count_lock_files():
        links = [f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd")]
        links = [os.readlink(link) for link in links if os.path.lexists(link)]
        return sum(link.startswith(str(tmp_path)) for link in links)

    threads = [threading.Thread(target=take_locks, args=(str(i),)) for i in range(4)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(100):
            child = os.fork()
            if child == 0:
                os._exit(count_lock_files())
            assert os.waitpid(child, 0)[1] == 0
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert not base._lock_files


def in_child(work):
    """What a child says that does *work*: nothing, or the error."""
    hear, say = os.pipe()
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(10)
        said = b"done"
        try:
            work()
        except BaseException as error:
            said = f"{type(error).__name__}: {error}".encode()
        os.write(say, said)
        os._exit(0)
    os.close(say)
    said = os.read(hear, 1000).decode()
    os.close(hear)
    os.waitpid(child, 0)
    return said or "it waited forever"


@contextlib.contextmanager
def held_by_a_thread(lock):
    has_it, stop = threading.Event(), threading.Event()

    def hold():
        with lock:
            has_it.set()
            stop.wait(60)

    thread = threading.Thread(target=hold)
    thread.start()
    has_it.wait(60)
    try:
        yield
    finally:
        stop.set()
        thread.join()


FORKS = pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")


@FORKS
def test_a_thread_opens_the_image_that_a_child_reads(tmp_path, monkeypatch):
    from torchfits._hdu.open_file import OpenFile

    path = str(tmp_path / "image.fits")
    torchfits.write(path, torch.ones(4, 4))
    opens, go_on, get = threading.Event(), threading.Event(), OpenFile.get

    def get_slowly(file):
        if threading.current_thread() is thread:
            opens.set()
            go_on.wait(60)
        return get(file)

    monkeypatch.setattr(OpenFile, "get", get_slowly)
    with torchfits.open(path) as hdus:

        def read():
            assert hdus[0].data[0:2, 0:2].tolist() == [[1.0, 1.0], [1.0, 1.0]]
            assert hdus[0].to_tensor().sum() == 16
            assert sum(band.shape[0] for band in hdus[0].chunks((3,))) == 4

        thread = threading.Thread(target=read)
        thread.start()
        opens.wait(60)
        try:
            assert in_child(read) == "done"
        finally:
            go_on.set()
            thread.join()
        read()


@FORKS
def test_a_thread_writes_with_the_writer_that_a_child_drops(tmp_path):
    writer = torchfits.image.writer(str(tmp_path / "new.fits"), (4, 4), torch.float32)
    with held_by_a_thread(writer._lock):
        assert in_child(writer.abort) == "done"
    writer.write(torch.ones(4, 4))
    writer.close()
    assert torchfits.read(str(tmp_path / "new.fits")).sum() == 16


def table_writer(path, **options):
    writer = torchfits.table.writer(path, **options)
    rows = {"a": torch.arange(5)}
    return writer, rows, lambda: torchfits.table.read_torch(path, hdu=writer.hdu)["a"]


def image_writer(path, **options):
    writer = torchfits.image.writer(path, (10, 5), torch.int16, **options)
    rows = torch.arange(5, dtype=torch.int16).expand(5, 5).T.contiguous()
    return writer, rows, lambda: torchfits.read(path)[:, 0]


WRITERS = {
    "table": (table_writer, {}),
    "table, over a file": (table_writer, {"overwrite": True}),
    "table, compressed": (table_writer, {"compress": True}),
    "table, in a file": (table_writer, {"append": True}),
    "image": (image_writer, {}),
    "image, over a file": (image_writer, {"overwrite": True}),
    "image, compressed": (image_writer, {"compress": "GZIP_1", "tile_shape": (5, 5)}),
}


@FORKS
@pytest.mark.parametrize("has_begun", [False, True])
@pytest.mark.parametrize("name", WRITERS)
def test_a_child_does_not_end_what_its_parent_writes(tmp_path, name, has_begun):
    """It removed the parent's unfinished file, put it in place half written, or wrote
    into it, even when it was in its place already."""
    make, options = WRITERS[name]
    ends = {
        "drops it": lambda: (kept.clear(), gc.collect()),
        "aborts it": lambda: kept[0].abort(),
        "leaves its block after an error": lambda: kept[0].__exit__(
            SystemExit, SystemExit(), None
        ),
        "writes to it": lambda: kept[0].write(rows),
        "closes it": lambda: kept[0].close(),
        "leaves its block": lambda: kept[0].__exit__(None, None, None),
    }
    for number, (how, end) in enumerate(ends.items()):
        folder = tmp_path / str(number)
        folder.mkdir()
        path = str(folder / "new.fits")
        if options.get("overwrite") or options.get("append"):
            torchfits.table.write(path, {"old": torch.arange(3)})
        writer, rows, read = make(path, **options)
        kept = [writer]
        if has_begun:
            writer.write(rows)
        before = sorted(os.listdir(folder))
        del writer
        said = in_child(end)
        is_refused = "belongs to the process that has opened it" in said
        assert (
            is_refused
            if how in ("writes to it", "closes it", "leaves its block")
            else said == "done"
        )
        assert sorted(os.listdir(folder)) == before, how
        for _ in range(1 if has_begun else 2):
            kept[0].write(rows)
        kept[0].close()
        assert read().tolist() == [0, 1, 2, 3, 4] * 2, how
        assert os.listdir(folder) == ["new.fits"], how


@FORKS
def test_a_child_does_not_begin_a_table_of_its_parent(tmp_path):
    writer, rows, read = table_writer(str(tmp_path / "new.fits"))
    assert "belongs to the process" in in_child(lambda: writer.write(rows))
    writer.write(rows)
    writer.close()
    assert read().tolist() == [0, 1, 2, 3, 4]


@FORKS
def test_a_child_leaves_the_block_of_a_new_file(tmp_path):
    """The block belongs to the parent, however the child comes to its end."""
    from torchfits._io_engine._file_ops import atomic_write_target

    for is_there in (False, True):
        path = tmp_path / f"{is_there}.fits"
        if is_there:
            path.write_bytes(b"old")
        block = atomic_write_target(str(path), True)
        temporary = Path(block.__enter__())
        temporary.write_bytes(b"new")
        said = in_child(lambda: block.__exit__(None, None, None))
        assert "belongs to the process" in said
        assert in_child(block.gen.close) == "done"
        assert temporary.read_bytes() == b"new"
        assert path.exists() == is_there
        block.__exit__(None, None, None)
        assert path.read_bytes() == b"new"


def end_as_a_program():
    """What Python does at the end of a program, and at that of a child with
    ``sys.exit()``."""
    import atexit

    atexit._run_exitfuncs()


@FORKS
def test_a_child_that_ends_leaves_the_staged_files(tmp_path):
    path = tmp_path / "image.fits.gz"
    torchfits.write(path, torch.ones(4, 4))
    staged = torchfits.stage(path, to=tmp_path / "here", decode="fits", cleanup=True)
    files = sorted((tmp_path / "here").glob("[!.]*"))
    assert files and staged._created
    ways = [end_as_a_program, staged.cleanup, lambda: staged.__exit__(None, None, None)]
    for end in ways:
        assert in_child(end) == "done"
        assert sorted((tmp_path / "here").glob("[!.]*")) == files
    staged.cleanup()
    assert sorted((tmp_path / "here").glob("[!.]*")) == []


@FORKS
def test_a_child_that_ends_leaves_the_scratch_files(tmp_path):
    from torchfits._io_engine._file_ops import scratch_folder

    block = scratch_folder("torchfits-test-")
    folder = Path(block.__enter__())
    (folder / "file").write_bytes(b"new")
    assert in_child(end_as_a_program) == "done"
    assert in_child(lambda: block.__exit__(None, None, None)) == "done"
    assert (folder / "file").read_bytes() == b"new"
    block.__exit__(None, None, None)
    assert not folder.exists()


@FORKS
def test_a_child_drops_a_stream_whose_copies_the_parent_reads(tmp_path):
    from torchfits.data import FitsStagedCutoutIterableDataset

    path, scratch = tmp_path / "image.fits", tmp_path / "scratch"
    torchfits.write(path, torch.arange(400.0).reshape(20, 20))
    data = FitsStagedCutoutIterableDataset([path], 8, 4, staging_dir=scratch)
    kept = [iter(data)]
    next(kept[0])
    before = sorted(scratch.rglob("*"))
    assert before
    assert in_child(lambda: (kept.clear(), gc.collect())) == "done"
    assert sorted(scratch.rglob("*")) == before
    assert len(list(kept[0])) == 7
