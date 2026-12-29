"""Files with checksums, whose cards tell the time at which they were made."""

import re


def without_sums(content: bytes) -> bytes:
    """The bytes of a file without the cards of its checksums."""
    return re.sub(rb"(CHECKSUM|DATASUM )= .{70}", b"", content)
