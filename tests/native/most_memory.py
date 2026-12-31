"""How much memory this process has had at most."""

import sys


def most():
    """In bytes, since the process began, or since `begin_again`."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    if sys.platform != "linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # What `getrusage` says there also counts the program that has started this one.
    with open("/proc/self/status") as about:
        return next(int(line.split()[1]) << 10 for line in about if line.startswith("VmHWM"))


def begin_again():
    """Count from now on, where the system can do this. Otherwise what came before can hide what comes later."""
    if sys.platform == "linux":
        with open("/proc/self/clear_refs", "w") as order:
            order.write("5")
