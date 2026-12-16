"""`python -m om_sampling`: list the command-line tools of the package with the first line of their docstring
(2026-12-16, TODOLIST 1215 H79). Reads the module files' docstrings with `ast` (nothing is imported, so the listing
is instant and needs neither torch nor OpenMM). `python -m om_sampling <group>` lists one group (runtime | analysis |
diagnostics); every tool runs as `python -m om_sampling.<group>.<name> --help`.
"""
from __future__ import annotations

import ast
import os
import sys

GROUPS = ("runtime", "analysis", "diagnostics")


def tools(group: str) -> list:
    """[(module, first docstring line)] of the modules in `group` that define main()."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), group)
    out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        src = open(os.path.join(d, fn), encoding="utf-8").read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
            continue
        doc = (ast.get_docstring(tree) or "").strip().splitlines()
        out.append((f"om_sampling.{group}.{fn[:-3]}", doc[0] if doc else ""))
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    groups = [g for g in argv if g in GROUPS] or list(GROUPS)
    for g in groups:
        print(f"[{g}]")
        for mod, line in tools(g):
            print(f"  python -m {mod:42s} {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
