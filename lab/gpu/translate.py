"""Turns PTX into C++, so that emulate.cpp can run what the compiler made of kernels.cu.

This tests what kernels.cu itself cannot test on a CPU: the instructions that are written in PTX there, and the
compiler. It knows the instructions that occur in these kernels, and refuses all others.
"""

import re

HELPERS = """#include <algorithm>
template <class T, class S> static inline T as(S x) { // the same bits, or a number of another size
    if constexpr (sizeof(T) == sizeof(S)) {
        T y;
        memcpy(&y, &x, sizeof y);
        return y;
    } else
        return static_cast<T>(x);
}
// Shifts by the width or more shift everything out.
template <class T> static inline T shl(T x, uint32_t by) { return by < 8 * sizeof x ? x << by : 0; }
template <class T> static inline T shr(T x, uint32_t by) {
    const uint32_t most = 8 * sizeof x - 1;
    return by > most ? x >> most >> 1 : x >> by;
}
static inline uint32_t bfind(uint32_t x) { return x ? 31 - __builtin_clz(x) : 0xffffffff; }
static inline int32_t bfe(int32_t x, uint32_t start, uint32_t size) {
    return shr(as<int32_t>(shl(as<uint32_t>(x), 32 - size - start)), 32 - size);
}
template <class T> static inline T bfi(T field, T x, uint32_t start, uint32_t size) {
    const T mask = shl(static_cast<T>(shl(static_cast<T>(1), size) - 1), start);
    return (x & ~mask) | (shl(field, start) & mask);
}
template <class T, int N> static inline T *at(uint64_t address) { // the hardware wants whole vectors aligned
    if (address % (N * sizeof(T)))
        abort();
    return reinterpret_cast<T *>(address);
}
"""

TYPES = {"pred": "bool", "s16": "int16_t", "u32": "uint32_t", "s32": "int32_t", "b32": "uint32_t", "u64": "uint64_t"}
TYPES |= {"s64": "int64_t", "b64": "uint64_t", "f32": "float", "f64": "double"}
SPECIAL = {"%tid": "threadIdx", "%ntid": "blockDim", "%ctaid": "blockIdx", "%nctaid": "gridDim"}
SPECIAL |= {"%clock64": "clock64()", "%globaltimer": "nanoseconds()"}
COMPARE = {"eq": "a == b", "ne": "a != b", "neu": "a != b", "nan": "a != a || b != b"}
COMPARE |= {"lt": "a < b", "le": "a <= b", "gt": "a > b", "ge": "a >= b"}

# Instructions, and what they compute from a, b, c and d. The group is the type of these, and of the result.
RESULTS = {
    r"mov\.(\w+)|cvta\.to\.global\.(u64)": "a",
    r"add\.(?:rn\.|rz\.)?(\w+)": "a + b",
    r"sub\.(?:rn\.)?(\w+)": "a - b",
    r"mul\.(?:rn|lo)\.(\w+)": "a * b",
    r"mad\.lo\.(\w+)": "a * b + c",
    r"fma\.rn\.(f32)": "fmaf(a, b, c)",
    r"div\.(u32)": "a / b",
    r"min\.(u32)": "std::min(a, b)",
    r"neg\.(f32)": "-a",
    r"abs\.(f32)": "fabsf(a)",
    r"sqrt\.rn\.(f32)": "sqrtf(a)",
    r"rcp\.(?:rn|approx\.ftz)\.(f32)": "1 / a",
    r"lg2\.approx\.(f32)": "log2f(a)",
    r"and\.(\w+)": "a & b",
    r"or\.(\w+)": "a | b",
    r"xor\.(\w+)": "a ^ b",
    r"shl\.(\w+)": "shl(a, b)",
    r"shr\.(\w+)": "shr(a, b)",
    r"prmt\.(b32)": "__byte_perm(a, b, c)",
    r"bfind\.(u32)": "bfind(a)",
    r"bfe\.(s32)": "bfe(a, b, c)",
    r"bfi\.(b32|b64)": "bfi(a, b, c, d)",
}


def value(text):
    """An operand that is read: a register, a number, or the place of a thread."""
    if text[:2] in ("0f", "0d"):
        return f"as<float>(0x{text[2:]}u)" if text[1] == "f" else f"as<double>(0x{text[2:]}ull)"
    name, dot, axis = text.partition(".")
    return SPECIAL[name] + dot + axis if name in SPECIAL else text.lstrip("%")


def statement(line):
    """One instruction as C++."""
    guard = re.match(r"@(!?)%(p\d+)\s+(.*)", line)
    if guard:
        return f"if ({guard[1]}{guard[2]}) {statement(guard[3])}"
    name, _, rest = line.partition(" ")
    words = [w.strip() for w in re.findall(r"\{.*?\}|\[.*?\]|[^,\s][^,]*", rest)]

    if name in ("bra", "bra.uni"):
        return f"goto {words[0].lstrip('$')};"
    if name == "ret":
        return "return;"
    if name.startswith("ld.param."):
        return f"{value(words[0])} = {words[1].strip('[]')};"
    if found := re.fullmatch(r"(ld|st)(?:\.global)?(?:\.nc)?(?:\.v([24]))?\.(\w+)", name):
        load, n, kind = found[1] == "ld", int(found[2] or 1), TYPES[found[3]]
        registers, address = words if load else words[::-1]
        place = f"at<{kind}, {n}>({address.strip('[]').lstrip('%')})"
        each = [value(r.strip()) for r in registers.strip("{}").split(",")]
        moves = (f"{r} = {place}[{i}];" if load else f"{place}[{i}] = as<{kind}>({r});" for i, r in enumerate(each))
        return " ".join(moves)
    if found := re.fullmatch(r"atom\.global\.add\.(\w+)", name):
        kind = TYPES[found[1]]
        return f"atomicAdd(at<{kind}, 1>({words[1].strip('[]').lstrip('%')}), as<{kind}>({value(words[2])}));"

    result, *operands = map(value, words)
    result_type = f"decltype({result})"

    def compute(formula, kind):
        typed = {letter: f"as<{TYPES[kind]}>({v})" for letter, v in zip("abcd", operands)}
        return re.sub(r"\b[abcd]\b", lambda found: typed[found[0]], formula)

    if found := re.fullmatch(r"setp\.(\w+)\.(\w+)", name):
        return f"{result} = {compute(COMPARE[found[1]], found[2])};"
    if found := re.fullmatch(r"selp\.(\w+)", name):
        a, b = (f"as<{TYPES[found[1]]}>({v})" for v in operands[:2])
        return f"{result} = {operands[2]} ? {a} : {b};"
    if name == "mul.wide.u32":
        return f"{result} = {compute('uint64_t{a} * b', 'u32')};"
    if found := re.fullmatch(r"cvt\.(?:rn\.)?(\w+)\.(\w+)", name):
        converted = f"static_cast<{TYPES[found[1]]}>(as<{TYPES[found[2]]}>({operands[0]}))"
        return f"{result} = as<{result_type}>({converted});"
    for pattern, formula in RESULTS.items():
        if found := re.fullmatch(pattern, name):
            return f"{result} = as<{result_type}>({compute(formula, found[found.lastindex])});"
    raise ValueError(f"PTX instruction without a translation: {line}")


def translate(ptx):
    """All kernels of a PTX file as C++ functions of the same names. emulate.cpp has what they need besides."""
    out = [HELPERS]
    text = re.sub(r"//.*", "", ptx.decode())
    for name, parameters, body in re.findall(r"\.entry (\w+)\((.*?)\).*?\n\{(.*?)\n\}", text, re.DOTALL):
        declared = re.findall(r"\.param \.(\w+)\s+(\w+)", parameters)
        declared = ", ".join(f"[[maybe_unused]] {TYPES[kind]} {parameter}" for kind, parameter in declared)
        out.append(f"static void {name}({declared}) {{")
        for kind, prefix, n in re.findall(r"\.reg \.(\w+)\s+%(\w+)<(\d+)>;", body):
            out.append(f"[[maybe_unused]] {TYPES[kind]} {', '.join(f'{prefix}{i} = 0' for i in range(int(n)))};")
        for line in re.sub(r"\.(reg|pragma) .*", "", body).replace(":", ":;").split(";"):
            line = " ".join(line.split())
            if line:
                out.append(line.lstrip("$") + ";" if line.endswith(":") else statement(line))
        out.append("}")
    return "\n".join(out) + "\n"
