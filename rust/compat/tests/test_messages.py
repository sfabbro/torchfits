"""The stack of messages."""

import re

from both import HERE, Both, Text


def test_the_stack_drops_the_oldest_message_and_cuts_long_ones():
    both = Both(messages=None)
    for i in range(30):
        both.ffpmsg(f"message {i}")
    both.ffpmsg("x" * 200)
    for _ in range(30):
        both.ffgmsg(Text())


def test_a_mark_protects_older_messages():
    both = Both(messages=None)
    both.ffpmsg("before")
    both.ffpmrk()
    both.ffpmsg("after")
    both.ffcmrk()
    assert both.ffgmsg(Text()) == [b"before"]
    assert both.ffgmsg(Text()) == [b""]


def test_the_text_of_every_status():
    """Those that the library returns are in its header. It knows no others."""
    header = (HERE.parent / "include" / "fitsio.h").read_text().partition("The status codes")[2]
    codes = re.findall(r"^#define [A-Z_0-9]+ +(-?\d+)", header, re.M)
    assert len(codes) > 70
    both = Both()
    for status in [0, 1, 2, -1000, *map(int, codes)]:
        both.ffgerr(status, Text(31))
