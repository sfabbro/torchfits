import ast
import functools
import keyword
import math
import re
from collections.abc import Callable, Container, Iterable, Mapping
from contextlib import suppress
from typing import Any, List, Tuple, cast

# The axes of a cell. One value has none.
_Shape = Tuple[int, ...]

_WHERE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _parse_where_literal(raw: str) -> Any:
    token = raw.strip()
    if not token:
        raise ValueError("where literal cannot be empty")

    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        # Taken literally, as the engine reads quoted literals: a doubled
        # quote is one quote character, a backslash is an ordinary character.
        quote = token[0]
        return token[1:-1].replace(quote * 2, quote)

    token_lower = token.lower()
    if token_lower == "true":
        return True
    if token_lower == "false":
        return False
    if token_lower in {"none", "null"}:
        return None

    if re.fullmatch(r"[+-]?\d+", token):
        try:
            return int(token)
        except ValueError:  # past sys.get_int_max_str_digits()
            pass

    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token):
        try:
            return float(token)
        except ValueError:
            pass

    # Bare-word strings are accepted (e.g. where="NAME == STAR_A").
    return token


def _tokenize_where_expression(where: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(where)
    while i < n:
        ch = where[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", ch))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ch))
            i += 1
            continue
        if ch == ",":
            tokens.append(("COMMA", ch))
            i += 1
            continue

        if i + 1 < n:
            op2 = where[i : i + 2]
            if op2 in {"==", "!=", ">=", "<="}:
                tokens.append(("OP", op2))
                i += 2
                continue
        if ch in {">", "<"}:
            tokens.append(("OP", ch))
            i += 1
            continue

        if ch in {"'", '"'}:
            quote = ch
            i += 1
            buf: List[str] = []
            while i < n:
                cur = where[i]
                if cur == quote and i + 1 < n and where[i + 1] == quote:
                    # Doubled quote: one quote character (backslashes are
                    # ordinary characters, as in _normalize_where_syntax).
                    buf.append(quote)
                    i += 2
                    continue
                if cur == quote:
                    break
                buf.append(cur)
                i += 1
            if i >= n or where[i] != quote:
                raise ValueError("Unterminated quoted literal in where expression")
            i += 1
            tokens.append(("LITERAL", "".join(buf)))
            continue

        start = i
        while i < n:
            cur = where[i]
            if cur.isspace() or cur in {"(", ")", ",", ">", "<", "!", "="}:
                break
            i += 1
        token = where[start:i]
        if not token:
            raise ValueError(
                f"Unexpected token in where expression near position {start}"
            )
        tokens.append(("WORD", token))

    return tokens


def _normalize_where_syntax(where: str) -> str:
    """Translate C-style logical operators, and SQL's ``=``, into those of SQL.

    ``where=`` itself also takes ``&`` and ``|`` for the bits of two numbers, which this
    does not tell apart: each of them becomes ``AND`` or ``OR`` here.

    Rewrites apply only *outside* quoted literals, so values such as
    ``'AT&T'`` or ``'x||y'`` survive verbatim instead of being silently
    rewritten into ``AND``/``OR``. Quoted literals are taken literally,
    SQL style: a doubled quote (``'O''NEIL'``) is one quote character and a
    backslash is an ordinary character. Each literal is re-emitted with
    ``repr`` so ``ast.parse`` yields exactly that value.
    """
    out: list[str] = []
    i = 0
    n = len(where)
    while i < n:
        ch = where[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: List[str] = []
            closed = False
            while i < n:
                cur = where[i]
                if cur == quote and i + 1 < n and where[i + 1] == quote:
                    # SQL/FITS escape: a doubled quote is one quote character.
                    buf.append(quote)
                    i += 2
                    continue
                if cur == quote:
                    closed = True
                    break
                # Everything else, backslashes included, is taken literally.
                buf.append(cur)
                i += 1
            if not closed:
                raise ValueError("Unterminated quoted literal in where expression")
            i += 1  # consume closing quote
            # repr() is a Python literal ast.parse reads back to exactly this
            # value: no escape processing ('a\nb' stays four characters) and
            # no SyntaxWarning for sequences like '\d'.
            out.append(repr("".join(buf)))
            continue
        two = where[i : i + 2]
        if two == "&&":
            out.append(" AND ")
            i += 2
            continue
        if two == "||":
            out.append(" OR ")
            i += 2
            continue
        if two in ("==", "!=", "<=", ">="):
            out.append(two)
            i += 2
            continue
        if ch == "=":
            out.append("==")
            i += 1
            continue
        if ch == "&":
            out.append(" AND ")
            i += 1
            continue
        if ch == "|":
            out.append(" OR ")
            i += 1
            continue
        if ch == "~":
            prev = where[i - 1] if i > 0 else ""
            nxt = where[i + 1] if i + 1 < n else ""

            def _word(c: str) -> bool:
                return c.isalnum() or c == "_"

            if not _word(prev) and not _word(nxt):
                out.append(" NOT ")
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


# --------------------------------------------------------------------------
# The parser. It writes the expression as one of Python, and reads what Python makes of
# it. `&` and `|` need a look at what is on their left side: they join two answers, as in
# (A > 1) & (B < 2), or the bits of two numbers, as in FLAGS & 4 == 0.
# --------------------------------------------------------------------------

_TOKEN = re.compile(
    r"""(?P<quoted>'(?:[^']|\'\')*'|"(?:[^"]|"")*")
    |(?P<number>(?:\d[\w.]*|\.\d\w*)(?:(?<=[eE])[+-]\d+)?)
    |(?P<word>[^\W\d]\w*)
    |(?P<space>\s+)
    |(?P<sign>&&|\|\||[=!<>]=|\*\*|.)""",
    re.VERBOSE,
)
_COMPARISONS = {"=", "==", "!=", "<", "<=", ">", ">="}
# These make one answer of those for each value of a cell.
_FOLDS = ("any", "all")
_CALLS_WITH_ANSWERS = {"between", "not_between", "isnull", "isnotnull", *_FOLDS}

# The functions of a formula, and how many numbers each takes.
_FUNCTIONS = {
    **dict.fromkeys(("abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan"), 1),
    **dict.fromkeys(("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh"), 1),
    **dict.fromkeys(("floor", "ceil", "round"), 1),
    **dict.fromkeys(("arctan2", "min", "max"), 2),
    "angsep": 4,
}
# Those that make one number of all in a cell. ``min`` and ``max`` do so with one argument.
_OF_CELLS = {
    "sum": "sum",
    "mean": "mean",
    "median": "median",
    "stddev": "stddev",
    "min": "cellmin",
    "max": "cellmax",
}
_OTHER_NAMES = {
    "average": "mean",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "atan2": "arctan2",
}
_SIGNS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.BitAnd: "&",
    ast.BitOr: "|",
}
_OPERATORS = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Lt: "<",
    ast.LtE: "<=",
}
_TURNED = {"==": "==", "!=": "!=", ">": "<", ">=": "<=", "<": ">", "<=": ">="}
_NO_ANSWER = (
    "where expects a comparison operator or IN/BETWEEN/IS NULL variants after column "
    "identifier"
)
_NO_NUMBER = (
    "where computes with numbers, and not with answers; count(MAGS < 20) > 2 asks how many "
    "values of a cell pass"
)


class _Group:
    """What stands between two parentheses, while :func:`_as_python` goes through it."""

    def __init__(self, name: str = "") -> None:
        # Whether what is there since the last AND or OR is an answer and not a number,
        # and whether all of it will be one.
        self.has_answer = False
        self.is_answer = name.lower() in _CALLS_WITH_ANSWERS
        # What is still to come of a BETWEEN: its AND, or its end.
        self.lacks = ""


def _as_python(where: str, prefix: str) -> str:
    """The expression in the words of Python. ``BETWEEN a AND b`` becomes
    ``in <prefix>between(a, b)``, and a column that is called like a keyword of Python
    gets the prefix in front of its name."""
    tokens = [match for match in _TOKEN.finditer(where) if match.lastgroup != "space"]
    words = [token.group().upper() for token in tokens] + ["", ""]
    out: list[str] = []
    groups = [_Group()]

    def end() -> None:
        if groups[-1].lacks == "end":
            out.append(")")
        groups[-1].lacks = ""

    def join(word: str) -> None:
        group = groups[-1]
        if group.lacks == "and" and word == "and":
            group.lacks = "end"
            out.append(",")
            return
        end()
        group.has_answer, group.is_answer = False, True
        out.append(word)

    skipped = 0
    for at, token in enumerate(tokens):
        if skipped:
            skipped -= 1
            continue
        text, word, group = token.group(), words[at], groups[-1]
        after, second = words[at + 1 : at + 3]
        if token.lastgroup == "quoted":
            # Taken literally: a doubled quote is one, and a backslash is a character.
            out.append(repr(text[1:-1].replace(text[0] * 2, text[0])))
        elif text in ("'", '"'):
            raise ValueError("Unterminated quoted literal in where expression")
        elif text == "#":  # a comment in Python
            raise SyntaxError("invalid character")
        elif word in ("AND", "&&") or word == "&" and group.has_answer:
            join("and")
        elif word in ("OR", "||") or word == "|" and group.has_answer:
            join("or")
        elif word in ("IS", "NOT") and after == "NULL" and _ends_value(tokens[:at]):
            out.append("is None" if word == "IS" else "is not None")
            group.has_answer, skipped = True, 1
        elif word == "IS" and (after, second) == ("NOT", "NULL"):
            out.append("is not None")
            group.has_answer, skipped = True, 2
        elif words[at + (word == "NOT")] in ("IN", "BETWEEN") and _ends_value(
            tokens[:at]
        ):
            skipped = int(word == "NOT")
            out.append("not in" if skipped else "in")
            group.has_answer = True
            if words[at + skipped] == "BETWEEN":
                out.append(f"{prefix}between(")
                group.lacks = "and"
        elif word in ("NOT", "!") or word == "~" and _stands_alone(where, token):
            out.append("not")
            group.is_answer = True
        elif word in _COMPARISONS:
            out.append("==" if word == "=" else word)
            group.has_answer = True
        elif text in ("(", "["):
            is_call = text == "(" and at > 0 and tokens[at - 1].lastgroup == "word"
            groups.append(_Group(tokens[at - 1].group() if is_call else ""))
            out.append(text)
        elif text in (")", "]"):
            end()
            if len(groups) > 1:
                groups.pop()
                if text == ")":
                    groups[-1].has_answer |= group.has_answer or group.is_answer
            out.append(text)
        elif text == ",":
            end()
            group.has_answer = False
            out.append(text)
        elif keyword.iskeyword(text) and text not in ("None", "True", "False"):
            out.append(prefix + text)
        else:
            out.append(text)
    end()
    return " ".join(out)


def _ends_value(tokens: list["re.Match[str]"]) -> bool:
    """Whether the last of these can be the end of a number or of a text."""
    if not tokens:
        return False
    last = tokens[-1].group()
    is_sign = tokens[-1].lastgroup == "sign" and last not in (")", "]")
    return not is_sign and last.upper() not in ("AND", "OR", "NOT")


def _stands_alone(where: str, token: "re.Match[str]") -> bool:
    """Whether a ``~`` touches no word, and so means NOT."""
    beside = where[max(0, token.start() - 1) : token.start()]
    beside += where[token.end() : token.end() + 1]
    return not any(c.isalnum() or c == "_" for c in beside)


class _Reader:
    """Makes the tuples of a condition out of what Python has read.

    A word without quotes behind the comparison of a column is a text, as in
    ``NAME == STAR_A``. But it is another column where the first one is in ``numbers``,
    and :attr:`words` has all words that could be one.

    One value of a column with several is ``("element", name, places)`` instead of its
    name, with a place for each axis. ``shapes`` has the shape of the cells of such a
    column. The place is a number then, which counts through the whole cell. And in
    ``any()``, ``sum()`` and the like, a column is ``("each", name)``: all of its values.
    """

    def __init__(
        self, prefix: str, numbers: frozenset[str], shapes: Mapping[str, _Shape] = {}
    ) -> None:
        self.prefix = prefix
        self.numbers = numbers
        self.shapes = shapes
        self.words: dict[str, None] = {}
        self.vectors: dict[str, None] = {}
        self.is_in_cells = False

    def name(self, node: Any) -> str:
        return str(node.id).removeprefix(self.prefix)

    def column(self, node: Any) -> str:
        """The name of the column of a :meth:`subject`."""
        return self.name(node.value if isinstance(node, ast.Subscript) else node)

    def subject(self, node: Any) -> Any:
        """A column, or one value of its cells, or each of them."""
        if isinstance(node, ast.Name):
            name = self.name(node)
            return ("each", name) if self.is_in_cells else name
        if not isinstance(node.value, ast.Name):
            raise ValueError("where takes a value out of a column only, as in MAGS[0]")
        name = self.name(node.value)
        given = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        places = tuple(map(self.place, given))
        self.vectors[name] = None
        if name in self.shapes:
            return ("element", name, place_in(name, places, self.shapes[name]))
        return ("element", name, places)

    def in_cells(self, read: Callable[[Any], Any], node: ast.Call) -> Any:
        """What *read* makes of the one argument of a call, where a column stands for
        each value of its cells."""
        if len(node.args) != 1 or node.keywords:
            raise ValueError(f"{self.called(node)}() takes one argument")
        before, self.is_in_cells = self.is_in_cells, True
        try:
            return read(node.args[0])
        finally:
            self.is_in_cells = before

    def called(self, node: Any) -> str:
        """The name of a function that is called, or nothing."""
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return ""
        name = self.name(node.func).lower()
        return _OTHER_NAMES.get(name, name)

    @staticmethod
    def place(node: Any) -> int:
        is_minus = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
        number = node.operand if is_minus else node
        if not isinstance(number, ast.Constant) or type(number.value) is not int:
            raise ValueError(
                "where finds a value in a cell by integers, as in MAGS[0] or IMAGE[2, -1]"
            )
        return -number.value if is_minus else number.value

    def constant(self, node: Any, beside: str = "") -> Any:
        """The value that ``node`` is, or a ValueError if it has to be computed."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            # Only words without quotes are NULL, and never texts.
            name = self.name(node)
            if name.upper() in {"NULL", "NONE"}:
                return None
            self.words[name] = None
            if beside in self.numbers and name in self.numbers:
                raise ValueError("Expected a constant value")
            return name
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            is_minus = isinstance(node.op, ast.USub)
            if not is_minus or not isinstance(node.operand, ast.Name):
                value = self.constant(node.operand, beside)
                if not is_minus:
                    return value
                if isinstance(value, (int, float)):
                    return -value
            elif self.name(node.operand).lower() in ("inf", "infinity"):
                return -math.inf
        raise ValueError("Expected a constant value")

    def answer(self, node: Any) -> tuple[Any, ...]:
        """What has an answer in each row, such as a comparison."""
        if isinstance(node, ast.BoolOp):
            kind = "and" if isinstance(node.op, ast.And) else "or"
            return self.joined(kind, map(self.answer, node.values))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            kind = "and" if isinstance(node.op, ast.BitAnd) else "or"
            return self.joined(kind, map(self.answer, (node.left, node.right)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
            return ("not", self.answer(node.operand))
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise ValueError("Unsupported complex comparison")
            return self.comparison(node.left, node.ops[0], node.comparators[0])
        if isinstance(node, (ast.Name, ast.Subscript)):
            return ("holds", self.subject(node))
        if (name := self.called(node)) in _FOLDS:
            return (name, self.in_cells(self.answer, node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id.removeprefix("_")
            if name in ("between", "not_between"):
                if len(node.args) != 3:
                    raise ValueError("Invalid between call")
                first, low, high = node.args
                return self.between(first, low, high, name != "between")
            if name in ("isnull", "isnotnull"):
                if len(node.args) != 1:
                    raise ValueError("Invalid null check call")
                return self.is_missing(node.args[0], name != "isnull")
        if isinstance(node, (ast.BinOp, ast.Call, ast.UnaryOp)) or (
            isinstance(node, ast.Constant) and type(node.value) in (int, float)
        ):
            self.formula(node)  # it can have a fault of its own
            raise ValueError(
                "where needs a comparison for each number, such as (FLAGS & 4) != 0"
            )
        raise ValueError(_NO_ANSWER)

    @staticmethod
    def joined(kind: str, parts: Iterable[tuple[Any, ...]]) -> tuple[Any, ...]:
        return functools.reduce(lambda all, part: (kind, all, part), parts)

    def comparison(self, left: Any, op: Any, right: Any) -> tuple[Any, ...]:
        is_negated = isinstance(op, (ast.NotIn, ast.IsNot))
        if isinstance(op, (ast.Is, ast.IsNot)):
            return self.is_missing(left, is_negated)
        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(right, ast.Call) and isinstance(right.func, ast.Name):
                if right.func.id == f"{self.prefix}between" and len(right.args) == 2:
                    low, high = right.args
                    return self.between(left, low, high, is_negated)
            return self.one_of(left, right, is_negated)
        sign = _OPERATORS[type(op)]
        for one, other, turned in ((left, right, sign), (right, left, _TURNED[sign])):
            if self.is_subject(one):
                with suppress(ValueError):
                    literal = self.constant(other, self.column(one))
                    return ("cmp", self.subject(one), turned, literal)
        return self.compared(left, sign, right)

    def is_subject(self, node: Any) -> bool:
        if isinstance(node, ast.Name):
            return self.constant(node) is not None
        return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)

    def compared(self, left: Any, sign: str, right: Any) -> tuple[Any, ...]:
        """The comparison of two formulas, or of a number of values with another one."""
        for one, other, turned in ((left, right, sign), (right, left, _TURNED[sign])):
            if self.called(one) == "count":
                with suppress(ValueError):
                    number = self.constant(other)
                    if type(number) is int:
                        answers = self.in_cells(self.answer, one)
                        return ("count", answers, turned, number)
        found = ("compare", self.formula(left), sign, self.formula(right))
        if not any(isinstance(n, ast.Name) for x in (left, right) for n in ast.walk(x)):
            raise ValueError(
                "where expects a column identifier before comparison operator"
            )
        return found

    def between(self, node: Any, low: Any, high: Any, negate: bool) -> tuple[Any, ...]:
        if isinstance(node, (ast.Name, ast.Subscript)):
            with suppress(ValueError):
                subject, name = self.subject(node), self.column(node)
                bounds = (self.constant(low, name), self.constant(high, name))
                return ("between", subject, *bounds, negate)
        both = ("and", self.compared(node, ">=", low), self.compared(node, "<=", high))
        return ("not", both) if negate else both

    def one_of(self, node: Any, values: Any, negate: bool) -> tuple[Any, ...]:
        parts = values.elts if isinstance(values, (ast.Tuple, ast.List)) else [values]
        if isinstance(node, (ast.Name, ast.Subscript)):
            with suppress(ValueError):
                subject, name = self.subject(node), self.column(node)
                literals = [self.constant(part, name) for part in parts]
                return ("in", subject, literals, negate)
        if not parts:
            raise ValueError("where IN needs at least one value")
        found = self.joined("or", (self.compared(node, "==", part) for part in parts))
        return ("not", found) if negate else found

    def is_missing(self, node: Any, negate: bool) -> tuple[Any, ...]:
        if isinstance(node, (ast.Name, ast.Subscript)):
            return ("isnull", self.subject(node), negate)
        return ("undefined", self.formula(node), negate)

    def formula(self, node: Any) -> tuple[Any, ...]:
        """What has a number in each row."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return ("number", node.value)
        if isinstance(node, ast.Name):
            name = self.name(node)
            if name.upper() in {"NULL", "NONE"}:
                raise ValueError("where computes nothing with NULL; use IS NULL")
            return self.subject(node) if self.is_in_cells else ("column", name)
        if isinstance(node, ast.Subscript):
            return cast("tuple[Any, ...]", self.subject(node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            number = self.formula(node.operand)
            if isinstance(node.op, ast.UAdd):
                return number
            is_known = number[0] == "number"
            return ("number", -number[1]) if is_known else ("neg", number)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitXor):
                raise ValueError("where has no '^'; a power is A ** 2")
            if (sign := _SIGNS.get(type(node.op))) is None:
                raise ValueError(f"where computes with {' '.join(_SIGNS.values())}")
            return (sign, self.formula(node.left), self.formula(node.right))
        if name := self.called(node):
            called = self.name(node.func).lower()
            if name == "count":
                # The argument can have a fault of its own.
                self.in_cells(self.answer, node)
                raise ValueError(
                    "count() stands beside a whole number, as in count(MAGS < 20) > 2"
                )
            if name in _OF_CELLS and (name not in _FUNCTIONS or len(node.args) == 1):
                return (_OF_CELLS[name], self.in_cells(self.formula, node))
            if name in _FOLDS:
                raise ValueError(_NO_NUMBER)
            if name not in _FUNCTIONS:
                known = ", ".join({**_FUNCTIONS, **_OF_CELLS})
                raise ValueError(f"where has no function {called}(), only {known}")
            if len(node.args) != _FUNCTIONS[name] or node.keywords:
                raise ValueError(f"{called}() takes {_FUNCTIONS[name]} numbers")
            return (name, *map(self.formula, node.args))
        if isinstance(node, ast.Constant):
            raise ValueError(
                f"where computes with numbers, and not with {node.value!r}"
            )
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            raise ValueError(_NO_NUMBER)
        raise ValueError("where expects a column identifier before comparison operator")


def place_in(name: str, places: tuple[int, ...], shape: _Shape) -> int:
    """The number of a value in a cell of this shape, for a place on each axis. One
    place counts through the whole cell, as a read without ``shape_cells=`` gives it."""
    axes = (math.prod(shape),) if len(places) == 1 and shape else shape
    asked = f"{name}[{', '.join(map(str, places))}]"
    if not axes:
        raise ValueError(f"where asks for {asked}, and '{name}' has one value in a row")
    if len(axes) != len(places):
        raise ValueError(
            f"where asks for {asked}, and the cells of column '{name}' have the shape "
            f"{shape}; give one place, or one for each axis"
        )
    found = 0
    for place, count in zip(places, axes):
        if not -count <= place < count:
            raise ValueError(
                f"where asks for {asked}, and the cells of column '{name}' have the "
                f"shape {shape}, counted from 0"
            )
        found = found * count + place % count
    return found


@functools.lru_cache(maxsize=1024)
def _read_where(
    where: str,
    numbers: frozenset[str] = frozenset(),
    shapes: tuple[tuple[str, _Shape], ...] = (),
) -> tuple[tuple[Any, ...], tuple[str, ...], tuple[str, ...]]:
    """The tuples of a condition, the words in it that are a column if the table has one
    with this name, and the columns of whose cells it takes single values."""
    if not isinstance(where, str) or not where.strip():
        raise ValueError("where must be a non-empty string expression")
    prefix = "_tf_"
    while prefix in where:
        prefix += "_"
    reader = _Reader(prefix, numbers, dict(shapes))
    try:
        node = ast.parse(_as_python(where, prefix), mode="eval")
        return reader.answer(node.body), tuple(reader.words), tuple(reader.vectors)
    except SyntaxError as e:
        if "nested" in str(e):
            reason = "Too many parts are nested in where expression"
        elif any(where.count(a) != where.count(b) for a, b in ("()", "[]")):
            reason = "Unbalanced parentheses in where expression"
        elif "end of" in str(e) or "EOF" in str(e) or "unexpected EOF" in str(e):
            reason = "Unexpected end of where expression"
        else:
            reason = "Unexpected trailing tokens in where expression"
        raise ValueError(_where_error_text(reason, where)) from None
    except (RecursionError, MemoryError):
        reason = "Too many parts are nested in where expression"
        raise ValueError(_where_error_text(reason, where)) from None
    except ValueError as e:
        raise ValueError(_where_error_text(str(e), where)) from None


def _parse_where_expression(where: str) -> tuple[Any, ...]:
    return _read_where(where)[0]


def _where_error_text(reason: str, where: str) -> str:
    """``reason`` plus the expression and a reminder of the grammar."""
    return (
        f"{reason}: where={where!r}. A where= expression compares columns with "
        'literals, columns or formulas, e.g. "MAG < 20 AND FLAG & 4 == 0", '
        '"BAND IN (\'g\', \'r\')", "Z BETWEEN 0.1 AND 0.5", "FLUX / ERR > 5", '
        '"ERR IS NOT NULL" (see the where= grammar in the table docs)'
    )


def parse_for(
    where: str,
    known: Container[str],
    numbers: Callable[[], Iterable[str]],
    shape: Callable[[str], _Shape],
) -> tuple[Any, ...]:
    """The tuples of a condition for a table with the columns ``known``, of which those
    in ``numbers()`` have numbers. ``shape()`` gives the shape of the cells of a column,
    where each text counts as one value."""
    test, words, vectors = _read_where(where)
    has_words = any(word in known for word in words)
    if not has_words and not vectors:
        return test
    of_numbers = frozenset(numbers()) if has_words else frozenset()
    return _read_where(where, of_numbers, tuple((v, shape(v)) for v in vectors))[0]


def columns_for(where: str, known: Container[str]) -> list[str]:
    """The columns that a condition can need of a table that has the columns ``known``."""
    test, words, _ = _read_where(where)
    names = _where_columns_from_ast(test)
    return list(dict.fromkeys([*names, *(word for word in words if word in known)]))


def _where_columns_from_ast(ast: tuple[Any, ...]) -> List[str]:
    names = (name if isinstance(name, str) else name[1] for name in subjects_of(ast))
    return list(dict.fromkeys(names))


def subjects_of(ast: tuple[Any, ...]) -> list[Any]:
    """What a condition asks about, each once: names of columns, and the tuples that
    stand for one value of a cell or for each."""
    found: dict[Any, None] = {}
    left = [ast]
    while left:
        node = left.pop()
        kind = node[0]
        if kind in {"cmp", "in", "between", "isnull", "holds", "column"}:
            found[node[1]] = None
        elif kind in ("element", "each"):
            found[node] = None
        elif kind == "compare":
            left += (node[3], node[1])
        elif kind in {"not", "undefined", "any", "all", "count"}:
            left.append(node[1])
        elif kind in {"and", "or"} or kind in _FORMULAS:
            left += reversed(node[1:])
        elif kind != "number":
            raise ValueError("Invalid where AST")
    return list(found)


_FORMULAS = {*_SIGNS.values(), *_FUNCTIONS, *_OF_CELLS.values(), "neg"}

# Public aliases used by _table/read.py (WHERE predicate parsing + column extraction).
parse_where_expression = _parse_where_expression
where_columns_from_ast = _where_columns_from_ast
