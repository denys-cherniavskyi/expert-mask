"""Check generated code against the tests of HumanEval and MBPP, in a separate sandboxed process.

The answer of a chat model is prose around fenced code. The code is the fenced block that defines the function the
tests call (the first fenced block otherwise, the whole text when there is no fence). The program is then:
- HumanEval: the problem's prompt (its imports and helper functions, the stub of the function), the code (which
  redefines the function; a bare body is appended to the stub instead), the test, `check(entry_point)`;
- MBPP: the code, the setup code, the asserts of `test_list` (the three shown in the prompt).

Each program runs in its own `python -I -B` under macOS `sandbox-exec`: no network, no writes outside its temporary
directory, a CPU limit and a wall-clock timeout. Right means the process exits with 0 within the time.
"""

import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
TIMEOUT_S = 10
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))
"""


def extract_code(text, function=None):
    blocks = [body for lang, body in FENCE.findall(text) if lang.lower() in ("", "python", "py", "python3")]
    if not blocks:
        return text
    if function:
        defining = [b for b in blocks if re.search(rf"^\s*def\s+{re.escape(function)}\s*\(", b, re.M)]
        if defining:
            return defining[0]
    return blocks[0]


def humaneval_program(item, text):
    code = extract_code(text, item["entry_point"])
    if re.search(rf"^\s*def\s+{re.escape(item['entry_point'])}\s*\(", code, re.M):
        body = item["prompt"] + "\n\n" + code
    else:
        body = item["prompt"] + code
    return body + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"


def mbpp_function(item):
    match = re.search(r"assert\s+(?:not\s+)?\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", item["test_list"][0])
    return match.group(1) if match else None


def mbpp_program(item, text):
    code = extract_code(text, mbpp_function(item))
    return code + "\n\n" + (item.get("test_setup_code") or "") + "\n\n" + "\n".join(item["test_list"]) + "\n"


def program(task, item, text):
    return humaneval_program(item, text) if task == "humaneval" else mbpp_program(item, text)


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S + 1))
    os.setsid()


def run(source, timeout=TIMEOUT_S):
    """-> (passed, short reason)."""
    with tempfile.TemporaryDirectory(prefix="code_check_") as tmp:
        tmp = os.path.realpath(tmp)
        path = os.path.join(tmp, "program.py")
        with open(path, "w") as f:
            f.write(source)
        command = ["/usr/bin/sandbox-exec", "-p", PROFILE.format(tmp=tmp), sys.executable, "-I", "-B", path]
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp, "PYTHONHASHSEED": "0"}
        try:
            done = subprocess.run(command, cwd=tmp, env=env, capture_output=True, timeout=timeout, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if done.returncode == 0:
            return True, "passed"
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        return False, (lines[-1] if lines else f"exit {done.returncode}")[:200]


def check_all(task, items, texts, workers=4):
    """-> list of (passed, reason) in the order of items."""
    sources = [program(task, item, text) for item, text in zip(items, texts)]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, sources))
