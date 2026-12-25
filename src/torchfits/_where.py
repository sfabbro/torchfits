from functools import lru_cache
import re
import ast
from typing import Any, Callable, List, Tuple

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
    """Translate C-style logical operators, and SQL's ``=``, before parsing.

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


def _normalize_logical_operators(where: str) -> str:
    parts: list[str] = re.split(_QUOTED_SEGMENT, where)
    for i in range(0, len(parts), 2):
        s = parts[i]
        s = re.sub(r"\bAND\b", "and", s, flags=re.IGNORECASE)
        s = re.sub(r"\bOR\b", "or", s, flags=re.IGNORECASE)
        s = re.sub(r"\bNOT\b", "not", s, flags=re.IGNORECASE)
        s = re.sub(r"\bIN\b", "in", s, flags=re.IGNORECASE)
        parts[i] = s
    return "".join(parts)


# Numeric literal or bare-word pattern used for BETWEEN boundary values.
# Prefer explicit numeric/word matching over bare \S+ to avoid accidentally
# capturing comparison operators or parentheses in pathological expressions.
_BOUNDARY_VALUE = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\w+)"

# Quoted string literal (with backslash escapes) captured so the keyword
# rewrites below can leave literal content verbatim. Odd indices of
# ``re.split(_QUOTED_SEGMENT, ...)`` are literals; even indices are syntax.
_QUOTED_SEGMENT = r"('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")"


def _rewrite_outside_quotes(where: str, rewrite: Callable[[str], str]) -> str:
    parts = re.split(_QUOTED_SEGMENT, where)
    for i in range(0, len(parts), 2):
        parts[i] = rewrite(parts[i])
    return "".join(parts)


def _normalize_between(where: str) -> str:
    # Quoted bounds are swapped for placeholder words first so the rewrite
    # sees the whole BETWEEN clause; splitting on the quotes hid them. The
    # placeholder prefix is one the expression does not contain, so a bare
    # word spelled like a placeholder stays that word.
    literals: list[str] = []
    prefix = "__tf_where_lit"
    while prefix in where:
        prefix += "_"

    def _stash(match: "re.Match[str]") -> str:
        literals.append(match.group(0))
        return f"{prefix}{len(literals) - 1}__"

    def _restore(text: str) -> str:
        return re.sub(
            re.escape(prefix) + r"(\d+)__", lambda m: literals[int(m.group(1))], text
        )

    def _rewrite(text: str) -> str:
        text = re.sub(
            r"\b(\w+)\s+NOT\s+BETWEEN\s+"
            + _BOUNDARY_VALUE
            + r"\s+AND\s+"
            + _BOUNDARY_VALUE,
            r"not_between(\1, \2, \3)",
            text,
            flags=re.IGNORECASE,
        )
        return re.sub(
            r"\b(\w+)\s+BETWEEN\s+" + _BOUNDARY_VALUE + r"\s+AND\s+" + _BOUNDARY_VALUE,
            r"between(\1, \2, \3)",
            text,
            flags=re.IGNORECASE,
        )

    return _restore(_rewrite(re.sub(_QUOTED_SEGMENT, _stash, where)))


def _normalize_nulls(where: str) -> str:
    def _rewrite(text: str) -> str:
        text = re.sub(
            r"\b(\w+)\s+IS\s+NOT\s+NULL\b", r"isnotnull(\1)", text, flags=re.IGNORECASE
        )
        text = re.sub(
            r"\b(\w+)\s+NOT\s+NULL\b", r"isnotnull(\1)", text, flags=re.IGNORECASE
        )
        return re.sub(
            r"\b(\w+)\s+IS\s+NULL\b", r"isnull(\1)", text, flags=re.IGNORECASE
        )

    return _rewrite_outside_quotes(where, _rewrite)


def _get_constant_val(node: Any) -> Any:
    if isinstance(node, ast.Constant):
        # Quoted literals are literal values, never NULL keywords: only bare
        # words (ast.Name) follow the none/null -> None convention.
        return node.value
    if isinstance(node, ast.Name):
        if node.id.upper() in {"NULL", "NONE"}:
            return None
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _get_constant_val(node.operand)
        if isinstance(val, (int, float)):
            return -val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _get_constant_val(node.operand)
    raise ValueError("Expected a constant value")


def _extract_literals(node: Any) -> list[Any]:
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_get_constant_val(el) for el in node.elts]
    return [_get_constant_val(node)]


def _to_custom_ast(node: Any) -> tuple[Any, ...]:
    if isinstance(node, ast.Expression):
        return _to_custom_ast(node.body)

    if isinstance(node, ast.BoolOp):
        op_name = "and" if isinstance(node.op, ast.And) else "or"
        current = _to_custom_ast(node.values[0])
        for val in node.values[1:]:
            current = (op_name, current, _to_custom_ast(val))
        return current

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ("not", _to_custom_ast(node.operand))

    if isinstance(node, ast.Compare):
        left = node.left
        if not isinstance(left, ast.Name):
            raise ValueError(
                "where expects a column identifier before comparison operator"
            )
        col_name = left.id

        if len(node.ops) != 1:
            raise ValueError("Unsupported complex comparison")

        op = node.ops[0]
        comparator = node.comparators[0]

        if isinstance(op, ast.In):
            literals = _extract_literals(comparator)
            return ("in", col_name, literals, False)

        if isinstance(op, ast.NotIn):
            literals = _extract_literals(comparator)
            return ("in", col_name, literals, True)

        op_map = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Lt: "<",
            ast.LtE: "<=",
        }
        if type(op) not in op_map:
            raise ValueError(f"Unsupported operator: {op}")

        literal = _get_constant_val(comparator)
        return ("cmp", col_name, op_map[type(op)], literal)

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in {"_between", "_not_between", "between", "not_between"}:
                if len(node.args) != 3 or not isinstance(node.args[0], ast.Name):
                    raise ValueError("Invalid between call")
                col_name = node.args[0].id
                low = _get_constant_val(node.args[1])
                high = _get_constant_val(node.args[2])
                negate = func_name in {"_not_between", "not_between"}
                return ("between", col_name, low, high, negate)

            if func_name in {"_isnull", "_isnotnull", "isnull", "isnotnull"}:
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                    raise ValueError("Invalid null check call")
                col_name = node.args[0].id
                negate = func_name in {"_isnotnull", "isnotnull"}
                return ("isnull", col_name, negate)
    raise ValueError(
        "where expects a comparison operator or IN/BETWEEN/IS NULL variants after column identifier"
    )


@lru_cache(maxsize=1024)
def _parse_where_expression(where: str) -> tuple[Any, ...]:
    if not isinstance(where, str) or not where.strip():
        raise ValueError("where must be a non-empty string expression")
    try:
        where_normalized = _normalize_where_syntax(where)
        where_normalized = _normalize_logical_operators(where_normalized)
        where_normalized = _normalize_between(where_normalized)
        where_normalized = _normalize_nulls(where_normalized)

        node = ast.parse(where_normalized.strip(), mode="eval")
        return _to_custom_ast(node)
    except SyntaxError as e:
        if where.count("(") != where.count(")"):
            reason = "Unbalanced parentheses in where expression"
        elif "end of" in str(e) or "EOF" in str(e) or "unexpected EOF" in str(e):
            reason = "Unexpected end of where expression"
        else:
            reason = "Unexpected trailing tokens in where expression"
        raise ValueError(_where_error_text(reason, where)) from None
    except ValueError as e:
        raise ValueError(_where_error_text(str(e), where)) from None


def _where_error_text(reason: str, where: str) -> str:
    """``reason`` plus the expression and a reminder of the grammar."""
    return (
        f"{reason}: where={where!r}. A where= expression compares columns with "
        "literals, e.g. \"MAG < 20 AND FLAG == 0\", \"BAND IN ('g', 'r')\", "
        '"Z BETWEEN 0.1 AND 0.5", "ERR IS NOT NULL" (see the where= '
        "grammar in the table docs)"
    )


def _where_columns_from_ast(ast: tuple[Any, ...]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()

    def _visit(node: tuple[Any, ...]) -> None:
        kind = node[0]
        if kind in {"cmp", "in", "between", "isnull"}:
            name = node[1]
            if name not in seen:
                seen.add(name)
                out.append(name)
        elif kind == "and" or kind == "or":
            _visit(node[1])
            _visit(node[2])
        elif kind == "not":
            _visit(node[1])
        else:
            raise ValueError("Invalid where AST")

    _visit(ast)
    return out


# Public aliases used by _table/read.py (WHERE predicate parsing + column extraction).
parse_where_expression = _parse_where_expression
where_columns_from_ast = _where_columns_from_ast
