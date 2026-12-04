"""Final answers of MATH-style solutions: the last \\boxed{...}, a normal form, and an equivalence check.

    extract(text)        -> content of the last \\boxed{...} (also \\fbox{...} and "\\boxed 5"), nested
                            braces kept; None if there is none or it is cut off
    normalize(answer)    -> string normal form
    is_equiv(pred, gold) -> True when the answers are the same

The normal form follows `strip_string` of Hendrycks et al. (2021, the MATH paper's checker) and
the unit removal of Lewkowycz et al. (2022, Minerva): \\dfrac and \\tfrac become \\frac, \\frac12
becomes \\frac{1}{2}, \\sqrt3 becomes \\sqrt{3}, \\left / \\right, spacing commands, spaces, dollar
signs, percent signs, degrees and a trailing unit (a \\text{...} or a unit word after a number) go,
\\text{...} around a word is unwrapped, "x = 5" becomes "5", thousands separators go.

Equivalence, in order: equal normal forms; the same words up to case; tuples, intervals and
matrices compared item by item (brackets must match), bare comma lists and \\{...\\} sets as
unordered lists; equal numbers (integers, decimals, fractions, mixed numbers; relative tolerance
1e-6, so 0.5 = \\frac{1}{2} but 0.33 != \\frac{1}{3}); last, sympy decides whether the difference
simplifies to zero. The sympy step parses only a whitelisted subset (digits, single-letter
variables, sqrt, pi, trig, log; no towers of powers), runs under a time limit and only in the main
thread (SIGALRM); anything else counts as not equal.
"""

from __future__ import annotations

import re
import signal
import threading
from contextlib import contextmanager
from fractions import Fraction

# --- extraction -----------------------------------------------------------------------------


def _braced(text: str, start: int) -> tuple[str, int] | None:
    """Content of the {...} group opening at text[start], and the index after it; escaped braces skipped."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return None


def extract(text: str | None) -> str | None:
    """Content of the last \\boxed{...} or \\fbox{...} of the text."""
    if not text:
        return None
    starts = [(text.rfind(cmd), cmd) for cmd in ("\\boxed", "\\fbox")]
    start, cmd = max(starts)
    if start < 0:
        return None
    after = start + len(cmd)
    i = after
    while i < len(text) and text[i] == " ":
        i += 1
    if i < len(text) and text[i] == "{":
        found = _braced(text, i)
        if found is None:
            return None  # cut off before the closing brace
        return found[0].strip() or None
    if i > after:  # "\boxed 5"
        match = re.match(r"[^\s$]+", text[i:])
        return match.group(0) if match else None
    return None


# --- normal form ----------------------------------------------------------------------------

UNIT_WORDS = (
    "square units", "square inches", "square feet", "square meters", "square centimeters", "square cm", "sq units",
    "cubic units", "cubic inches", "cubic feet", "cubic centimeters", "units", "unit", "inches", "inch", "feet", "foot",
    "ft", "yards", "miles", "mph", "meters", "meter", "cm", "mm", "km", "degrees", "degree", "radians",
    "dollars", "dollar", "cents", "cent", "hours", "hour", "minutes", "minute", "seconds", "second", "days", "day",
    "weeks", "years", "pounds", "ounces", "gallons", "liters", "points", "ways", "people", "students", "integers",
    "numbers", "digits", "times", "pairs", "outfits", "games", "edges", "faces", "vertices", "sides", "rows",
)
_UNIT_RE = re.compile(r"^(.*?\d.*?)\s*(?:\\,|\\ |~)*\s*(?:" + "|".join(sorted(map(re.escape, UNIT_WORDS), key=len, reverse=True)) + r")(?:\^\{?[23]\}?)?\.?$")
_TEXT_CMD = r"\\(?:text|textbf|textit|textrm|mbox|mathrm|mathbf|mathit|operatorname)"
_TRAILING_TEXT = re.compile(r"^(.*?\d.*?)\s*" + _TEXT_CMD + r"\{\s*[A-Za-z][A-Za-z .]*\}(?:\^\{?[23]\}?)?$")
_THOUSANDS = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def _unwrap(s: str, command: str) -> str:
    """'\\text{abc} x' -> 'abc x' for every occurrence of the command (regex) followed by a braced group."""
    out = []
    i = 0
    pattern = re.compile(command)
    while True:
        m = pattern.search(s, i)
        if m is None:
            out.append(s[i:])
            return "".join(out)
        j = m.end()
        while j < len(s) and s[j] == " ":
            j += 1
        group = _braced(s, j)
        if group is None:
            out.append(s[i : m.end()])
            i = m.end()
            continue
        out.append(s[i : m.start()])
        out.append(group[0])
        i = group[1]


def _fix_fracs(s: str) -> str:
    """'\\frac12' -> '\\frac{1}{2}', '\\frac1{2}' -> '\\frac{1}{2}', '\\frac{1}2' -> '\\frac{1}{2}'."""
    parts = s.split("\\frac")
    out = parts[0]
    for part in parts[1:]:
        out += "\\frac"
        if part.startswith("{"):
            group = _braced(part, 0)
            if group is None:
                out += part
                continue
            num, rest = "{" + group[0] + "}", part[group[1] :]
        elif part:
            num, rest = "{" + part[0] + "}", part[1:]
        else:
            continue
        if rest.startswith("{") or not rest:
            out += num + rest
        else:
            out += num + "{" + rest[0] + "}" + rest[1:]
    return out


def _fix_sqrt(s: str) -> str:
    """'\\sqrt3' -> '\\sqrt{3}' (one character after \\sqrt without braces)."""
    return re.sub(r"\\sqrt(?![\[{])([0-9a-zA-Z])", r"\\sqrt{\1}", s)


def _fix_slash(s: str) -> str:
    """'3/4' -> '\\frac{3}{4}' when both sides are integers."""
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def normalize(answer: str | None) -> str:
    if answer is None:
        return ""
    s = str(answer).strip()
    s = s.replace("\n", " ").replace("−", "-").replace("∞", "\\infty").replace("°", "^\\circ").replace("π", "\\pi")
    s = s.replace(",\\!", "").replace("\\!", "").replace("{,}", "")  # ",\\!" is MATH's thousands separator
    s = re.sub(r"\\(?:text|mbox)\{\s*(?:and|or)\s*\}", ",", s)
    for cmd in ("\\displaystyle", "\\left", "\\right", "\\big", "\\Big", "\\bigl", "\\bigr"):
        s = re.sub(re.escape(cmd) + r"(?![a-zA-Z])", "", s)
    for spacing in ("\\,", "\\;", "\\:", "\\quad", "\\qquad", "~"):
        s = s.replace(spacing, " ")
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac)", r"\\frac", s)
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("\\degree", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.strip()
    # A unit after a number: "5\text{ cm}^2", "10 inches", "30 degrees".
    for _ in range(2):
        m = _TRAILING_TEXT.match(s) or _UNIT_RE.match(s)
        if m:
            s = m.group(1).strip()
    s = _unwrap(s, _TEXT_CMD).strip()
    s = s.rstrip(".").strip()
    # "x = 5", "k=3": drop a short left side.
    sides = s.split("=")
    if len(sides) == 2 and len(sides[0].strip()) <= 2 and sides[1].strip():
        s = sides[1].strip()
    s = re.sub(r"^[a-zA-Z]\s*\\in\s*", "", s)
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if s.startswith("-."):
        s = "-0" + s[1:]
    s = re.sub(r"(?<=\d)\s+(?:and|or)\s+(?=-?\d)", ",", s)
    s = s.replace(" ", "")
    s = re.sub(r"_\{(\w+)\}", r"_\1", s)  # base subscripts: 1011_{2} -> 1011_2
    s = _fix_sqrt(s)
    s = _fix_fracs(s)
    if _THOUSANDS.match(s):
        s = s.replace(",", "")
    s = _fix_slash(s)
    if re.fullmatch(r"-?\d+\.\d*?0+", s) and "." in s:  # "2.50" -> "2.5", "3.0" -> "3"
        s = s.rstrip("0").rstrip(".")
    return s


# --- equivalence ----------------------------------------------------------------------------

_OPEN, _CLOSE = "([{", ")]}"


def _split_top(s: str) -> list[str]:
    """Split at commas outside (), [], {}."""
    items, depth, current = [], 0, ""
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] in "{}":
            current += s[i : i + 2]
            depth += 1 if s[i + 1] == "{" else -1
            i += 2
            continue
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        if ch == "," and depth == 0:
            items.append(current)
            current = ""
        else:
            current += ch
        i += 1
    items.append(current)
    return items


def _brackets(s: str) -> tuple[str, str, str] | None:
    """('(', inner, ']') when the whole string is one bracketed group, else None."""
    if len(s) < 2 or s[0] not in "([" or s[-1] not in ")]":
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return None
    return s[0], s[1:-1], s[-1]


def _set_body(s: str) -> str | None:
    if s.startswith("\\{") and s.endswith("\\}"):
        return s[2:-2]
    return None


def _number(s: str) -> Fraction | None:
    """Exact value of an integer, decimal, fraction or mixed number in normal form, else None."""
    sign = 1
    if s.startswith("-"):
        sign, s = -1, s[1:]
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return sign * Fraction(s)
    m = re.fullmatch(r"(\d+)?\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m and Fraction(m.group(3)) != 0:
        value = Fraction(m.group(2)) / Fraction(m.group(3))
        if m.group(1):
            value = Fraction(m.group(1)) + value  # mixed number 2\frac{1}{2}
        return sign * value
    return None


def _numbers_equal(a: str, b: str) -> bool:
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return False
    return abs(x - y) <= Fraction(1, 10**6) * max(1, abs(y))


def is_equiv(pred: str | None, gold: str | None, seconds: float = 2.0) -> bool:
    if pred is None or gold is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if not a or not b:
        return False
    return _equiv(a, b, seconds)


def _equiv(a: str, b: str, seconds: float) -> bool:
    if a == b:
        return True
    if re.fullmatch(r"[A-Za-z ]+", a) and re.fullmatch(r"[A-Za-z ]+", b):
        return a.lower() == b.lower()
    # unions of intervals: the pieces in order
    if "\\cup" in a or "\\cup" in b:
        pa, pb = a.split("\\cup"), b.split("\\cup")
        return len(pa) == len(pb) and all(_equiv(x, y, seconds) for x, y in zip(pa, pb))
    # matrices: same environment, same shape, entries equal
    ma = re.fullmatch(r"\\begin\{([pbv]?matrix)\}(.*)\\end\{\1\}", a)
    mb = re.fullmatch(r"\\begin\{([pbv]?matrix)\}(.*)\\end\{\1\}", b)
    if ma or mb:
        if not (ma and mb):
            return False
        rows_a = [r.split("&") for r in ma.group(2).split("\\\\")]
        rows_b = [r.split("&") for r in mb.group(2).split("\\\\")]
        if [len(r) for r in rows_a] != [len(r) for r in rows_b]:
            return False
        return all(_equiv(normalize(x), normalize(y), seconds) for ra, rb in zip(rows_a, rows_b) for x, y in zip(ra, rb))
    # tuples and intervals: brackets must match, items in order
    ba, bb = _brackets(a), _brackets(b)
    if ba and bb and len(_split_top(ba[1])) > 1:
        ia, ib = _split_top(ba[1]), _split_top(bb[1])
        return ba[0] == bb[0] and ba[2] == bb[2] and len(ia) == len(ib) and all(_equiv(normalize(x), normalize(y), seconds) for x, y in zip(ia, ib))
    if (ba and len(_split_top(ba[1])) > 1) != (bb and len(_split_top(bb[1])) > 1):
        return False
    # bare lists and sets: unordered
    la, lb = _set_body(a), _set_body(b)
    ia = _split_top(la if la is not None else a)
    ib = _split_top(lb if lb is not None else b)
    if len(ia) > 1 or len(ib) > 1:
        if len(ia) != len(ib):
            return False
        left = [normalize(y) for y in ib]
        for x in ia:
            x = normalize(x)
            match = next((k for k, y in enumerate(left) if _equiv(x, y, seconds)), None)
            if match is None:
                return False
            left.pop(match)
        return True
    if la is not None or lb is not None:
        return _equiv(normalize(la if la is not None else a), normalize(lb if lb is not None else b), seconds)
    # equations with the same left side
    if a.count("=") == 1 and b.count("=") == 1:
        (la_, ra_), (lb_, rb_) = a.split("="), b.split("=")
        return la_ == lb_ and _equiv(ra_, rb_, seconds)
    if _numbers_equal(a, b):
        return True
    return _sympy_equal(a, b, seconds)


# --- sympy ----------------------------------------------------------------------------------

_FUNCS = {"sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "log", "exp", "pi", "oo", "I", "E", "abs"}
_LATEX_NAMES = {
    "\\pi": " pi ", "\\infty": " oo ", "\\cdot": "*", "\\times": "*", "\\div": "/", "\\ln": " log", "\\log": " log",
    "\\sin": " sin", "\\cos": " cos", "\\tan": " tan", "\\cot": " cot", "\\sec": " sec", "\\csc": " csc", "\\exp": " exp",
}


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float):
    def handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _latex_to_python(s: str) -> str | None:
    """A Python expression for sympy, or None if the string uses anything outside the whitelist."""
    out = s
    # \frac{a}{b} and \sqrt[n]{a}, \sqrt{a}, innermost first
    for _ in range(20):
        m = re.search(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", out)
        if m:
            out = out[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + out[m.end() :]
            continue
        m = re.search(r"\\sqrt\[([^\[\]{}]*)\]\{([^{}]*)\}", out)
        if m:
            out = out[: m.start()] + f"(({m.group(2)})**(1/({m.group(1)})))" + out[m.end() :]
            continue
        m = re.search(r"\\sqrt\{([^{}]*)\}", out)
        if m:
            out = out[: m.start()] + f"sqrt({m.group(1)})" + out[m.end() :]
            continue
        break
    for name, value in _LATEX_NAMES.items():
        out = re.sub(re.escape(name) + r"(?![a-zA-Z])", value, out)
    if "\\" in out:
        return None
    out = out.replace("{", "(").replace("}", ")").replace("^", "**")
    out = re.sub(r"(?<![A-Za-z])i(?![A-Za-z])", "I", out)  # the imaginary unit
    out = re.sub(r"\|([^|]*)\|", r"abs(\1)", out)
    if len(out) > 200 or not re.fullmatch(r"[0-9A-Za-z+\-*/().,\s]*", out) or re.search(r"\.[A-Za-z]", out):
        return None
    for word in re.findall(r"[A-Za-z]+", out):
        if len(word) > 1 and word not in _FUNCS:
            return None
    if re.search(r"\*\*\s*\(?\s*[\d.]+\s*\)?\s*\*\*", out) or out.count("**") > 4:
        return None  # towers of powers can run for ever outside the time limit
    if any(len(num) > 6 for num in re.findall(r"\*\*\s*\(?(\d+)", out)):
        return None
    return out


def _sympy_equal(a: str, b: str, seconds: float) -> bool:
    if threading.current_thread() is not threading.main_thread():
        return False  # no SIGALRM time limit outside the main thread
    pa, pb = _latex_to_python(a), _latex_to_python(b)
    if pa is None or pb is None or "," in pa or "," in pb:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations

        names = {name: getattr(sympy, name) for name in ("sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "log", "exp", "pi", "oo", "I", "E")}
        names["abs"] = sympy.Abs
        transformations = standard_transformations + (implicit_multiplication_application,)
        with _time_limit(seconds):
            x = parse_expr(pa, local_dict=dict(names), transformations=transformations)
            y = parse_expr(pb, local_dict=dict(names), transformations=transformations)
            if x.has(sympy.oo, -sympy.oo) or y.has(sympy.oo, -sympy.oo):
                return x == y
            difference = sympy.simplify(x - y)
            if difference == 0:
                return True
            if difference.free_symbols:
                return False
            value = complex(sympy.N(difference))
            scale = max(1.0, abs(complex(sympy.N(y))))
            return abs(value) <= 1e-9 * scale
    except Exception:  # parse errors, timeouts, anything sympy raises
        return False
