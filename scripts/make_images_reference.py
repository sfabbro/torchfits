"""Make docs/api-images.md from the docstrings of open images.

Run it after a change to one of them:

    python scripts/make_images_reference.py

``tests/native/test_guides.py`` says when that was forgotten.
"""

from __future__ import annotations

import inspect
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from torchfits import image  # noqa: E402

PAGE = ROOT / "docs" / "api-images.md"
WIDTH = 88

HEAD = """\
# Images

Everything about [open images](open-images.md): `torchfits.open_image()`, what it
returns, and the functions of `torchfits.image` that go with it, with all of their
arguments. `help(torchfits.open_image)` says the same in Python.
[`image.writer()`](api-core-io.md#imagewriter), which writes an image piece by piece, is
on the page [Core I/O](api-core-io.md).

<!-- scripts/make_images_reference.py makes this page from the docstrings. -->
"""

# What the page has, in this order. The methods of a class come behind it.
PUBLIC = {
    "torchfits.open_image": image.open,
    "Image": image.Image,
    "torchfits.image.cutouts": image.cutouts,
    "torchfits.image.info": image.info,
    "Hdu": image.Hdu,
    "torchfits.image.keep_unpacked": image.keep_unpacked,
    "Numbers": image.Numbers,
}


def methods(kind: type) -> list[str]:
    """Those that somebody has written down for this class. A tuple has others, and
    properties count as attributes."""
    return [
        name
        for name, value in vars(kind).items()
        if inspect.isfunction(value) and not name.startswith("_")
    ]


def signature(name: str, function: Any) -> str:
    """How to call it, with types and defaults, as one writes it in Python."""
    shape = inspect.signature(function)
    arguments = [one for one in shape.parameters.values() if one.name != "self"]
    has_end = shape.return_annotation not in (shape.empty, "None")
    end = f" -> {shape.return_annotation}" if has_end else ""
    line = f"{name}({', '.join(map(text_of, arguments))}){end}"
    if len(line) <= WIDTH:
        return line
    lines = [f"    {text_of(argument)}," for argument in arguments]
    return "\n".join([f"{name}(", *lines, f"){end}"])


def text_of(argument: inspect.Parameter) -> str:
    """An argument with its type and its default. The annotations are text already, and
    stay as they were written."""
    default = "" if argument.default is argument.empty else argument.default
    if isinstance(default, str) and default:
        default = f'"{default}"'
    if argument.annotation is argument.empty:
        return f"{argument.name}={default}" if default != "" else argument.name
    end = f" = {default}" if default != "" else ""
    return f"{argument.name}: {argument.annotation}{end}"


def body(docstring: str) -> str:
    """A docstring as Markdown. Its lines `name: text`, with more text below them,
    become a list."""
    parts = []
    for part in inspect.cleandoc(docstring).split("\n\n"):
        if re.match(r"\w+(, \w+)*: ", part):
            items = re.split(r"\n(?=\S)", part)
            parts.append("\n".join(filled("- " + bold(item), "  ") for item in items))
        else:
            parts.append(filled(part))
    return "\n\n".join(parts)


def bold(item: str) -> str:
    names, text = item.split(": ", 1)
    return ", ".join(f"**`{name}`**" for name in names.split(", ")) + f": {text}"


def filled(text: str, indent: str = "") -> str:
    # What is between backticks stays in one line, or it would be hard to search for.
    text = " ".join(text.split())
    text = re.sub(r"`[^`]*`", lambda code: code[0].replace(" ", "\0"), text)
    keep = {"break_long_words": False, "break_on_hyphens": False}
    lines = textwrap.wrap(text, WIDTH, subsequent_indent=indent, **keep)
    return "\n".join(lines).replace("\0", " ")


def section(name: str, thing: Any, instance: str = "") -> str:
    """A function or a class, or a method, which is called with an instance."""
    is_type = name in ("Image", "Hdu")  # which nobody makes on their own
    call = signature(f"{instance}.{thing.__name__}" if instance else name, thing)
    call = "" if is_type else f"```python\n{call}\n```\n\n"
    title = name if inspect.isclass(thing) else f"{name}()"
    level = "###" if instance else "##"
    return f"{level} `{title}`\n\n{call}{body(thing.__doc__)}\n"


def page() -> str:
    parts = [HEAD]
    for name, thing in PUBLIC.items():
        parts.append(section(name, thing))
        for one in methods(thing) if inspect.isclass(thing) else ():
            parts.append(section(f"{name}.{one}", getattr(thing, one), name.lower()))
    return "\n".join(parts)


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8")
