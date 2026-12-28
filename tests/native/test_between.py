"""Batches that a worker process hands over in memory that comes back to it."""

import collections
import gc
import multiprocessing
import os
import pickle
import random
import signal
import sys
import time

import pytest

from torchfits import _native

torch = pytest.importorskip("torch")
pytest.importorskip("torch.multiprocessing")  # teaches pickle how to send tensors

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="only Linux has such memory")
Pair = collections.namedtuple("Pair", "x y")


@pytest.fixture(autouse=True)
def one_thread():
    """The threads of PyTorch are not there in a child process, and it would wait for them."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def tensor(number, shape, dtype="float32"):
    """Numbers that nobody mistakes for those of another batch, in shared memory if there is any."""
    room = _native.shared_room(shape, dtype)
    out = torch.empty(shape, dtype=getattr(torch, dtype)) if room is None else room
    return out.fill_(number % 100 if dtype != "bool" else number % 2)


def batch(number):
    image = tensor(number, (3, 100, 120))
    return {
        "image": image,
        "same": image,
        "part": image[1],
        "gaps": image[:, 3:, 5:],
        "small": torch.arange(number, number + 7),
        "pair": Pair(tensor(number, (5, 6), "float64"), [tensor(number, (70_000,), "bool"), "text", None]),
        "types": (torch.full((3,), number, dtype=torch.bfloat16), torch.full((2, 2), 1j * number)),
        "number": number,
        "scalar": torch.tensor(number / 2),
        "empty": torch.empty(0, 5),
        "wants gradients": torch.full((4,), float(number), requires_grad=True),
        "elsewhere": torch.empty(3, device="meta"),
        "sparse": torch.full((2, 2), float(number)).to_sparse(),
    }


def check(found, number):
    """Whatever comes out has the numbers of this batch."""
    same(found, batch(number))


def same(one, other):
    assert type(one) is type(other)
    if isinstance(other, torch.Tensor):
        assert (one.dtype, one.shape, one.device, one.layout) == (other.dtype, other.shape, other.device, other.layout)
        assert one.requires_grad == other.requires_grad
        if one.device.type == "cpu":
            assert torch.equal(one.to_dense(), other.to_dense())
    elif isinstance(other, dict):
        assert list(one) == list(other)
        for key, value in other.items():
            same(one[key], value)
    elif isinstance(other, (list, tuple)):
        assert len(one) == len(other)
        for a, b in zip(one, other, strict=True):
            same(a, b)
    else:
        assert one == other


def work(make, orders, results):
    """Batches in the order in which somebody asks for them."""
    torch.set_num_threads(1)
    while (number := orders.get()) is not None:
        results.put((number, _native.leaving(make(number))))
    # The other side has everything before this process ends, as in a DataLoader.
    results.put(None)
    orders.get()


class Worker:
    def __init__(self, make=batch, context="fork"):
        self.context = multiprocessing.get_context(context)
        self.orders, self.results = self.context.SimpleQueue(), self.context.Queue()
        self.process = self.context.Process(target=work, args=(make, self.orders, self.results), daemon=True)
        self.process.start()

    def __enter__(self):
        return self

    def ask(self, number):
        self.orders.put(number)

    def get(self):
        return self.results.get(timeout=60)

    def __exit__(self, *_):
        if self.process.is_alive():
            self.orders.put(None)
            while self.results.get(timeout=60) is not None:
                pass
            self.orders.put(None)
        self.process.join()


def files_of(process):
    """The blocks that a process has open."""
    places = [f"/proc/{process.pid}/fd/{name}" for name in os.listdir(f"/proc/{process.pid}/fd")]
    return sum("memfd:bolide" in os.readlink(place) for place in places)


def maps():
    """The blocks that this process has in its memory."""
    with open("/proc/self/maps") as file:
        return sum("memfd:bolide" in line for line in file)


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_batches_arrive_as_they_left(context):
    with Worker(context=context) as worker:
        for number in range(12):
            worker.ask(number)
            found, result = worker.get()
            assert found == number
            check(result, number)
        # The first one is on its way as PyTorch sends it. From then on, only a few blocks go back and forth.
        assert 1 < files_of(worker.process) <= 10
        assert maps() > 0
        del result
        assert maps() == 0


def test_numbers_stay_while_somebody_has_them():
    """Many batches at once, dropped in any order, and some are changed here."""
    draw = random.Random(3)
    with Worker() as worker:
        kept, changed = {}, {}
        for number in range(400):
            worker.ask(number)
            if number % 3 == 2:
                worker.ask(-number)
            for _ in range(1 + (number % 3 == 2)):
                found, result = worker.get()
                kept[found] = result
            if draw.random() < 0.3:
                found = draw.choice(list(kept))
                changed[found] = kept.pop(found)["image"].mul_(3)
            while len(kept) > 12 or (kept and draw.random() < 0.4):
                found = draw.choice(list(kept))
                check(kept.pop(found), found)
            while len(changed) > 5:
                found = draw.choice(list(changed))
                assert (changed.pop(found) == 3 * (found % 100)).all()
        assert files_of(worker.process) <= 70


def test_one_part_keeps_the_block():
    with Worker(small_and_large) as worker:
        parts = {}
        for number in range(50):
            worker.ask(number)
            _, (large, small, tiny) = worker.get()
            parts[number] = [large[5:7], small.numpy()[3:], tiny]
            del large, small, tiny
        for number, some in parts.items():
            assert all((part == number).all() for part in some)


def small_and_large(number):
    number %= 100
    return tensor(number, (900, 200)), torch.full((50,), number), torch.full((3,), number)


def test_a_child_process_keeps_what_it_got():
    with Worker(small_and_large) as worker:
        for number in range(3):
            worker.ask(number)
            _, result = worker.get()
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            # The parent has dropped its batch, and has got others meanwhile.
            os.close(writer)
            os.read(reader, 1)
            is_right = all((part == 2).all() for part in result)
            del result
            os._exit(0 if is_right else 1)
        os.close(reader)
        del result
        for number in range(10, 60):
            worker.ask(number)
            assert all((part == number).all() for part in worker.get()[1])
        os.write(writer, b"x")
        os.close(writer)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


def test_batches_outlive_their_worker():
    worker = Worker(small_and_large)
    results = []
    for number in range(6):
        worker.ask(number)
        results.append(worker.get())
    os.kill(worker.process.pid, signal.SIGKILL)
    worker.process.join()
    for number, result in results:
        assert all((part == number).all() for part in result)
        result[0].add_(1)
    assert maps() > 0
    del results, result
    gc.collect()
    assert maps() == 0


def test_somebody_who_keeps_all_batches_needs_no_more_files():
    with Worker(small_and_large) as worker:
        results = []
        for number in range(300):
            worker.ask(number)
            results.append(worker.get())
        assert files_of(worker.process) <= 70
        assert len(os.listdir("/proc/self/fd")) < 100
        for number, result in results:
            assert all((part == number % 100).all() for part in result)


def test_the_memory_of_a_worker_goes_when_nobody_needs_it():
    with Worker(small_and_large) as worker:
        for number in range(10):
            worker.ask(number)
            worker.get()
        assert files_of(worker.process) >= 2
        end = time.monotonic() + 30
        # Only the question whether anybody can open a block stays.
        while files_of(worker.process) > 1 and time.monotonic() < end:
            time.sleep(0.5)
        assert files_of(worker.process) == 1
        worker.ask(77)
        assert all((part == 77).all() for part in worker.get()[1])


class Holder:
    """An object that pickle makes again from something that looks like a part of the batch."""

    def __init__(self, what):
        self.what = what

    def __reduce__(self):
        return self.what.__class__, (list(self.what) if not isinstance(self.what, dict) else self.what,)


class Labelled(Pair):
    """A named tuple that has more than its parts."""


class Batch(dict):
    """What some libraries make of a batch."""


class Points(list):
    pass


def unusual(number):
    number %= 100
    room = tensor(number, (50, 60))
    pair = Labelled(torch.full((3,), number), room)
    pair.weight = torch.full((2,), float(number))
    batch, points = Batch(first=torch.full((5,), number)), Points([torch.full((6,), number)])
    batch.meta, points.name = torch.full((7,), number), "points"
    return {
        "list": Holder([1, torch.arange(3), [2]]),
        "dict": Holder({"a": 1, "b": torch.arange(4)}),
        "tuple": Holder((1, (2, 3), 4)),
        "pair": pair,
        "batch": batch,
        "points": points,
        "room": room,
        "again": [room, pair.x, pair.x],
        ("a", "key"): torch.full((8,), number),
    }


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_each_tensor_is_in_its_place_also_in_unusual_objects(context):
    with Worker(unusual, context) as worker:
        for number in range(8):
            worker.ask(number)
            _, found = worker.get()
            assert found["list"][0] == 1 and torch.equal(found["list"][1], torch.arange(3)) and found["list"][2] == [2]
            assert found["dict"]["a"] == 1 and torch.equal(found["dict"]["b"], torch.arange(4))
            assert found["tuple"] == (1, (2, 3), 4)
            pair, batch, points = found["pair"], found["batch"], found["points"]
            assert (type(pair), type(batch), type(points)) == (Labelled, Batch, Points) and points.name == "points"
            sizes = {3: pair.x, 3000: pair.y, 2: pair.weight, 5: batch["first"], 7: batch.meta, 6: points[0]}
            sizes[8] = found["a", "key"]
            for size, part in sizes.items():
                assert part.numel() == size and (part == number).all()
            # What was one tensor there is one here.
            assert found["room"] is pair.y and all(a is b for a, b in zip(found["again"], [pair.y, pair.x, pair.x]))


def test_a_batch_that_cannot_leave_keeps_no_memory():
    """Its blocks are free again, because nobody has heard of them."""
    pid = os.fork()
    if pid:
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        return
    try:
        answered()
        places = set()
        for number in range(100):
            room = tensor(number, (100, 1000))
            places.add(room.data_ptr())
            other = torch.arange(1000)
            for wrong in ({"room": room, "other": other, "wrong": lambda: 0},), ((room, other), lambda *parts: parts):
                with pytest.raises((pickle.PicklingError, AttributeError)):
                    dumps(_native.leaving(*wrong))
            # The error holds on to what was in the batch.
            del room, wrong
        assert len(places) == 1
        assert maps() <= 2
        os._exit(0)
    except BaseException:
        import traceback

        traceback.print_exc()
        os._exit(1)


def helped(number):
    """A process that a worker forks while it makes a batch looks at a part of it."""
    room = tensor(number, (300, 1000))
    child = os.fork()
    if child == 0:
        os._exit(0 if (room == number % 100).all() and room[5].sum() == number % 100 * 1000 else 1)
    is_right = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    return room, is_right


def test_a_child_process_of_a_worker_sees_the_batch():
    with Worker(helped) as worker:
        kept = []
        for number in range(30):
            worker.ask(number)
            _, (room, is_right) = worker.get()
            assert is_right and (room == number).all()
            if number % 3 == 0:
                kept.append((number, room))
        assert all((room == number).all() for number, room in kept)
        # The child could still have them, so none was filled again. They are gone all the same.
        assert files_of(worker.process) <= 5


def nothing_kept(number):
    _native.keep_memory(0)
    return small_and_large(number)


def test_nobody_gets_such_memory_who_wants_none():
    with Worker(nothing_kept) as worker:
        for number in range(5):
            worker.ask(number)
            assert all((part == number).all() for part in worker.get()[1])
        assert maps() == 0
        assert files_of(worker.process) == 1


def test_there_is_no_room_for_a_process_that_sends_nothing():
    assert _native.shared_room((100, 1000), "float32") is None
    code = "from torchfits import _native; assert _native.shared_room((100, 1000), 'float32') is None"
    assert os.spawnl(os.P_WAIT, sys.executable, sys.executable, "-c", code) == 0


def dumps(value):
    from multiprocessing.reduction import ForkingPickler

    return bytes(ForkingPickler.dumps(value))


def answered():
    """This process has sent something to itself."""
    pickle.loads(dumps(_native.leaving(1)))


def in_another_process(work):
    """Whether this works there, where torchfits sends what goes to another process."""
    pid = os.fork()
    if pid:
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        return
    try:
        answered()
        work()
        os._exit(0)
    except BaseException:
        import traceback

        traceback.print_exc()
        os._exit(1)


def test_a_message_that_is_damaged_is_an_error():
    def work():
        wanted = {"a": tensor(5, (100, 1000)), "b": [torch.arange(9)], "c": torch.arange(6.0).expand(5, 6)}
        arrive, (message, parcel) = _native.leaving(wanted).__reduce__()
        assert type(parcel) is bytes and len(parcel) < 100

        def sent(number):
            """The message as if this were a later one, because each can be read only once."""
            later = bytearray(message)
            for block in range(message[8]):
                later[20 + 40 * block : 24 + 40 * block] = number.to_bytes(4, "little")
            return later

        same(arrive(bytes(sent(0)), parcel), wanted)
        draw = random.Random(4)
        results = 0
        for number in range(1, 6000):
            wrong = sent(number)
            if number % 2:
                del wrong[draw.randrange(len(wrong)) :]
            else:
                for _ in range(draw.randint(1, 3)):
                    wrong[draw.randrange(16, len(wrong))] ^= 1 << draw.randrange(8)
            # Shapes and places can still be possible, but nothing outside of the blocks.
            try:
                result = arrive(bytes(wrong), parcel)
            except (OSError, RuntimeError, ValueError, MemoryError, LookupError, TypeError):
                continue
            str(result)
            results += 1
        assert results > 50
        same(arrive(bytes(sent(9000)), parcel), wanted)
        # The last step is that of the 6 columns of c. Up to the last number, there would be one more than 64 bits can
        # say.
        wrong = sent(9001)
        wrong[-8:] = ((2**64 - 1) // 5).to_bytes(8, "little")
        with pytest.raises(RuntimeError, match="message of another process is damaged"):
            arrive(bytes(wrong), parcel)
        # Somebody has installed another version while the program ran.
        wrong = sent(9002)
        wrong[0] ^= 3
        with pytest.raises(RuntimeError, match="has another version of this library"):
            arrive(bytes(wrong), parcel)

    in_another_process(work)


def test_a_message_can_be_read_only_once():
    def work():
        for number in (1.0, 2.0):
            batch = _native.shared_room((1000,), "float32").fill_(number)
            place = batch.data_ptr()
            message = dumps(_native.leaving({"a": batch}))
            del batch
            assert pickle.loads(message)["a"].unique().tolist() == [number]
            # Neither before nor after somebody has filled the memory again.
            for _ in range(2):
                with pytest.raises(OSError, match="read only once"):
                    pickle.loads(message)
                again = _native.shared_room((1000,), "float32").fill_(7)
                assert again.data_ptr() == place
                del again

    in_another_process(work)


def bytes_sent():
    """The size of all blocks that this process has open."""
    places = [f"/proc/self/fd/{name}" for name in os.listdir("/proc/self/fd")]
    return sum(os.stat(place).st_size for place in places if os.path.exists(place) and "bolide" in os.readlink(place))


def test_tensors_that_share_memory_do_so_on_the_other_side():
    base = torch.arange(3000.0)
    ways = {
        "the same numbers": lambda x: (x[:], x[:]),
        "some of them": lambda x: (x[:10], x[5:15]),
        "a part": lambda x: (x[7:9], x),
        "with gaps": lambda x: (x.view(50, 60)[:, 3:50], x.view(50, 60)[4:9, 5:8]),
        "turned": lambda x: (x.view(50, 60).T, x),
        "another type": lambda x: (x[1:5].view(torch.int32), x[2:6].view(torch.float64)),
        "three, and one apart": lambda x: (x[10:20], x[100:120], x[15:30], x[2:12]),
        "nothing in it": lambda x: (x[5:5], x[:10], x[3:]),
        "side by side": lambda x: tuple(x.view(1500, 2).T),
    }

    def work():
        for source in (base, _native.shared_room((3000,), "float32")):
            for name, way in ways.items():
                mine = way(source.copy_(base))
                theirs = pickle.loads(dumps(_native.leaving(mine)))
                same(theirs, mine)
                for one, other in zip(theirs, mine, strict=True):
                    # Whoever writes to one of them sees it in all others, as here.
                    one.fill_(77)
                    other.fill_(77)
                    for a, b in zip(theirs, mine, strict=True):
                        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name

    in_another_process(work)


def test_a_tensor_takes_no_more_room_than_its_memory():
    image = torch.zeros(300, 10_000)
    ways = {
        "a mask for all": (torch.ones(1).expand(1 << 28), 100),
        "more than there are bytes": (torch.ones(1, dtype=torch.float64).expand(1 << 62), 100),
        "one row for each": (torch.arange(1000.0).expand(5000, 1000), 4100),
        "two axes of it": (torch.arange(6).view(1, 2, 1, 3).expand(900, 2, 800, 3), 100),
        # What is between the numbers does not leave with them.
        "a column": (image[:, 5], 1300),
        "cutouts far from each other": ([image[10:20, 5:15], image[290:300, 5:15], image[15:25, 5:15]], 1500),
    }

    def work():
        for name, (value, most) in ways.items():
            before = bytes_sent()
            message = dumps(_native.leaving(value))
            assert len(message) < 700
            # The blocks of others can be used again, and each has a head and whole pages.
            assert bytes_sent() - before <= 4096 + 1.2 * most + 4096, name
            found = pickle.loads(message)
            if name.startswith("more"):
                assert found.shape == value.shape and found[-1] == 1
            elif name.startswith("a mask"):
                assert found.shape == value.shape and found.stride() == (0,) and found[1 << 27] == 1
            else:
                same(found, value)

    in_another_process(work)


def test_make_gets_the_parts():
    answer = pickle.loads(dumps(_native.leaving((1, [2]), Pair)))
    assert answer == Pair(1, [2]) and type(answer) is Pair
    deep = []
    deep.append(deep)
    assert type(pickle.loads(dumps(_native.leaving(deep)))) is list
