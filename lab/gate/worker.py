"""Runs inside the sandbox: loads a reader, which is a Python module, and answers the gate's questions with it.

    worker.py serve MODULE DESCRIPTOR SIZE     answers questions, one JSON object per line
    worker.py prepare MODULE PATH HDU SIDECAR  prepares one file

Positions and pixels travel in memory that is shared with the gate. The reader lives in the same process, so nothing
that this process says can be trusted. The gate looks at the pixels, the clock and the memory itself.
"""

import importlib.util
import json
import mmap
import os
import sys
import traceback

sys.path += ["/site", "/engine"]  # the packages that the reader has declared, and the files next to its module

import numpy as np


def load(name):
    spec = importlib.util.spec_from_file_location("engine", f"/engine/{name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["engine"] = module
    spec.loader.exec_module(module)
    return module


def complaint(error):
    """What went wrong, and where in the engine."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename.startswith("/engine/")]
    where = f" (line {frames[-1].lineno} of {os.path.basename(frames[-1].filename)})" if frames else ""
    return {"raised": f"{type(error).__name__}: {error}"[:1000] + where}


def serve(name, descriptor, size):
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # what the reader prints is not an answer
    # All pages of the shared memory are touched now, so that they count neither as time nor as memory of the reader.
    shared = mmap.mmap(descriptor, size, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE)
    memory, images = np.frombuffer(shared, np.uint8), []

    def reply(**answer):
        answers.write(json.dumps(answer) + "\n")

    try:
        engine = load(name)
    except BaseException as error:
        return reply(**complaint(error))
    reply(prepares=hasattr(engine, "prepare"))
    for line in sys.stdin:
        question = json.loads(line)
        try:
            if "path" in question:
                del images[question["kept"] :]  # their memory is free before the next one is opened
                images.append(engine.open(question["path"], question["hdu"], *question["sidecar"]))
                reply(shape=[int(n) for n in images[-1].shape])
            else:
                n, height, width = question["shape"]
                corners = memory[question["corners"] :][: 16 * n].view(np.int64).reshape(n, 2).copy()
                out = memory[question["out"] :][: 4 * n * height * width].view(np.float32).reshape(n, height, width)
                images[question["image"]].cutouts(corners, height, width, out)
                reply()
        except BaseException as error:
            reply(**complaint(error))


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        load(sys.argv[2]).prepare(sys.argv[3], int(sys.argv[4]), sys.argv[5])
