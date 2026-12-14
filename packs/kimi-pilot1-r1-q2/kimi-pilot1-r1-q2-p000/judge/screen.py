"""AST screen for model-written kernels, applied before any of them runs.

A kernel is skipped (never executed) unless every import is under jax, numpy, functools, math, typing or dataclasses (plus
`from __future__ import ...`, which only changes parsing), and it names none of open, exec, eval, compile, __import__, os, sys,
subprocess, socket, shutil, pathlib, importlib, ctypes, and touches no dunder attribute. getattr/setattr/delattr, globals, locals,
vars, breakpoint and input are refused too: they reach the same places by string. Pure stdlib, no JAX.
"""
import ast

ALLOWED_ROOTS = frozenset({"jax", "numpy", "functools", "math", "typing", "dataclasses", "__future__"})
BANNED_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess", "socket", "shutil",
                          "pathlib", "importlib", "ctypes", "getattr", "setattr", "delattr", "globals", "locals", "vars",
                          "breakpoint", "input", "__builtins__", "__loader__", "__spec__"})


def _dunder(s: str) -> bool:
    return len(s) > 4 and s.startswith("__") and s.endswith("__")


def screen(code: str) -> str:
    """'' when the code may run, else the first reason it may not."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e.msg} (line {e.lineno})"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad = [a.name for a in n.names if a.name.split(".")[0] not in ALLOWED_ROOTS]
            if bad:
                return f"import {bad[0]}"
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in ALLOWED_ROOTS:
                return f"from {'.' * n.level}{n.module or ''} import"
        elif isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            return f"name {n.id}"
        elif isinstance(n, ast.Attribute) and (n.attr in BANNED_NAMES or _dunder(n.attr)):
            return f"attribute .{n.attr}"
        elif isinstance(n, ast.alias) and n.asname in BANNED_NAMES:
            return f"alias {n.asname}"
    return ""


if __name__ == "__main__":  # self-check: each planted line must be refused, plain kernel imports accepted
    for bad in ("import os", "from subprocess import run", "x = open('f')", "y = ().__class__", "import jax as os",
                "from . import x", "getattr(a, 'b')", "import collections"):
        assert screen(bad), bad
    for ok in ("import jax\nfrom jax.experimental import pallas as pl\nimport functools, math\nimport numpy as np",
               "from __future__ import annotations\nif __name__ == '__main__':\n    pass"):
        assert screen(ok) == "", screen(ok)
    print("screen self-check ok")
