"""torchfits does all of its work in a Python without NumPy, and does the same."""

import os
import subprocess
import sys

WORK = os.path.join(os.path.dirname(__file__), "without_numpy_work.py")
# A module that is None in sys.modules is one that cannot be imported.
WITHOUT = (
    "import runpy, sys; sys.modules['numpy'] = None; sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def test_the_same_files_and_results(tmp_path):
    import torchfits

    source = os.path.dirname(os.path.dirname(torchfits.__file__))
    path = os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH"))))
    folders = [tmp_path / "with", tmp_path / "without"]
    runs = []
    for folder, start in zip(folders, ([WORK], ["-W", "ignore", "-c", WITHOUT, WORK])):
        folder.mkdir()
        runs.append(
            subprocess.Popen(
                [sys.executable, *start, str(folder)],
                env={**os.environ, "PYTHONPATH": path},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    done = [(*run.communicate(timeout=300), run.returncode) for run in runs]
    for _out, err, code in done:
        assert code == 0, err[-3000:]
    assert done[0][0].splitlines() == done[1][0].splitlines()
    names = sorted(os.listdir(folders[0]))
    assert len(names) > 40
    assert names == sorted(os.listdir(folders[1]))
    for name in names:
        with_numpy, without = ((folder / name).read_bytes() for folder in folders)
        assert with_numpy == without, name
