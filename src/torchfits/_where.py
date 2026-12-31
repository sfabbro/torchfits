import ast
import functools
import keyword
import math
import re
from collections.abc import Callable, Container, Iterable
from contextlib import suppress
from typing import Any, List, Tuple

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
_CALLS_WITH_ANSWERS = {"between", "not_between", "isnull", "isnotnull"}

# The functions of a formula, and how many numbers each takes.
_FUNCTIONS = {
    **dict.fromkeys(("abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan"), 1),
    **dict.fromkeys(("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh"), 1),
    **dict.fromkeys(("floor", "ceil", "round"), 1),
    **dict.fromkeys(("arctan2", "min", "max"), 2),
    "angsep": 4,
}
_OTHER_NAMES = {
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
        elif text == "(":
            is_call = at > 0 and tokens[at - 1].lastgroup == "word"
            groups.append(_Group(tokens[at - 1].group() if is_call else ""))
            out.append(text)
        elif text == ")":
            end()
            if len(groups) > 1:
                groups.pop()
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
    is_sign = tokens[-1].lastgroup == "sign" and last != ")"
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
    """

    def __init__(self, prefix: str, numbers: frozenset[str]) -> None:
        self.prefix = prefix
        self.numbers = numbers
        self.words: dict[str, None] = {}

    def name(self, node: ast.Name) -> str:
        return node.id.removeprefix(self.prefix)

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
        if isinstance(node, ast.Name):
            return ("holds", self.name(node))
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
            if isinstance(one, ast.Name) and self.constant(one) is not None:
                with suppress(ValueError):
                    return (
                        "cmp",
                        self.name(one),
                        turned,
                        self.constant(other, self.name(one)),
                    )
        return self.compared(left, sign, right)

    def compared(self, left: Any, sign: str, right: Any) -> tuple[Any, ...]:
        """The comparison of two formulas."""
        found = ("compare", self.formula(left), sign, self.formula(right))
        if not any(isinstance(n, ast.Name) for x in (left, right) for n in ast.walk(x)):
            raise ValueError(
                "where expects a column identifier before comparison operator"
            )
        return found

    def between(self, node: Any, low: Any, high: Any, negate: bool) -> tuple[Any, ...]:
        if isinstance(node, ast.Name):
            name = self.name(node)
            with suppress(ValueError):
                bounds = (self.constant(low, name), self.constant(high, name))
                return ("between", name, *bounds, negate)
        both = ("and", self.compared(node, ">=", low), self.compared(node, "<=", high))
        return ("not", both) if negate else both

    def one_of(self, node: Any, values: Any, negate: bool) -> tuple[Any, ...]:
        parts = values.elts if isinstance(values, (ast.Tuple, ast.List)) else [values]
        if isinstance(node, ast.Name):
            name = self.name(node)
            with suppress(ValueError):
                literals = [self.constant(part, name) for part in parts]
                return ("in", name, literals, negate)
        if not parts:
            raise ValueError("where IN needs at least one value")
        found = self.joined("or", (self.compared(node, "==", part) for part in parts))
        return ("not", found) if negate else found

    def is_missing(self, node: Any, negate: bool) -> tuple[Any, ...]:
        if isinstance(node, ast.Name):
            return ("isnull", self.name(node), negate)
        return ("undefined", self.formula(node), negate)

    def formula(self, node: Any) -> tuple[Any, ...]:
        """What has a number in each row."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return ("number", node.value)
        if isinstance(node, ast.Name):
            name = self.name(node)
            if name.upper() in {"NULL", "NONE"}:
                raise ValueError("where computes nothing with NULL; use IS NULL")
            return ("column", name)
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
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called = node.func.id.lower()
            name = _OTHER_NAMES.get(called, called)
            if name not in _FUNCTIONS:
                known = ", ".join(_FUNCTIONS)
                raise ValueError(f"where has no function {called}(), only {known}")
            if len(node.args) != _FUNCTIONS[name] or node.keywords:
                raise ValueError(f"{called}() takes {_FUNCTIONS[name]} numbers")
            return (name, *map(self.formula, node.args))
        if isinstance(node, ast.Constant):
            raise ValueError(
                f"where computes with numbers, and not with {node.value!r}"
            )
        raise ValueError("where expects a column identifier before comparison operator")


@functools.lru_cache(maxsize=1024)
def _read_where(
    where: str, numbers: frozenset[str]
) -> tuple[tuple[Any, ...], tuple[str, ...]]:
    """The tuples of a condition, and the words in it that are a column if the table has
    one with this name."""
    if not isinstance(where, str) or not where.strip():
        raise ValueError("where must be a non-empty string expression")
    prefix = "_tf_"
    while prefix in where:
        prefix += "_"
    reader = _Reader(prefix, numbers)
    try:
        node = ast.parse(_as_python(where, prefix), mode="eval")
        return reader.answer(node.body), tuple(reader.words)
    except SyntaxError as e:
        if "nested" in str(e):
            reason = "Too many parts are nested in where expression"
        elif where.count("(") != where.count(")"):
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
    return _read_where(where, frozenset())[0]


def _where_error_text(reason: str, where: str) -> str:
    """``reason`` plus the expression and a reminder of the grammar."""
    return (
        f"{reason}: where={where!r}. A where= expression compares columns with "
        'literals, columns or formulas, e.g. "MAG < 20 AND FLAG & 4 == 0", '
        '"BAND IN (\'g\', \'r\')", "Z BETWEEN 0.1 AND 0.5", "FLUX / ERR > 5", '
        '"ERR IS NOT NULL" (see the where= grammar in the table docs)'
    )


def parse_for(
    where: str, known: Container[str], numbers: Callable[[], Iterable[str]]
) -> tuple[Any, ...]:
    """The tuples of a condition for a table with the columns ``known``, of which those
    in ``numbers()`` have a number in each row."""
    test, words = _read_where(where, frozenset())
    if any(word in known for word in words):
        return _read_where(where, frozenset(numbers()))[0]
    return test


def columns_for(where: str, known: Container[str]) -> list[str]:
    """The columns that a condition can need of a table that has the columns ``known``."""
    test, words = _read_where(where, frozenset())
    names = _where_columns_from_ast(test)
    return list(dict.fromkeys([*names, *(word for word in words if word in known)]))


def _where_columns_from_ast(ast: tuple[Any, ...]) -> List[str]:
    found: dict[str, None] = {}
    left = [ast]
    while left:
        node = left.pop()
        kind = node[0]
        if kind in {"cmp", "in", "between", "isnull", "holds", "column"}:
            found[node[1]] = None
        elif kind == "compare":
            left += (node[3], node[1])
        elif kind in {"not", "undefined"}:
            left.append(node[1])
        elif kind in {"and", "or"} or kind in _FORMULAS:
            left += reversed(node[1:])
        elif kind != "number":
            raise ValueError("Invalid where AST")
    return list(found)


_FORMULAS = {*_SIGNS.values(), *_FUNCTIONS, "neg"}

# Public aliases used by _table/read.py (WHERE predicate parsing + column extraction).
parse_where_expression = _parse_where_expression
where_columns_from_ast = _where_columns_from_ast
