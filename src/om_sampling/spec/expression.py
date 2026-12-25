"""Lepton-style expressions for the `custom` CV (2026-12-16, TODOLIST 1215 H132; PLUMED CUSTOM / MATHEVAL).

Syntax: numbers, the variables, + - * / and ^ (or **; right associative, as Lepton), unary minus, parentheses, the
Lepton constants (pi, e, log2e, log10e, ln2, ln10, pi_2, pi_4, sqrt2, sqrt1_2; plumed-2.10.1 lepton/Parser.cpp) and the
functions in FUNCS (Lepton names and semantics: step(x) = 1 if x >= 0 else 0, select(c, a, b) = a if c != 0 else b,
sec / csc / cot = 1 / cos / sin / tan, square, cube, recip). delta, nandelta, floor, ceil and the inverse hyperbolic /
reciprocal-trig inverses are not supported (refused).

compile_program(func, var) -> (ops, iargs, consts): a postfix program run by backends.torch.custom_cv (TorchScript);
evaluate(func, var, values) evaluates the parsed tree with Python's math (the numpy reference; independent of the
program); to_lepton(func) writes the tree back fully parenthesised in Lepton syntax (PLUMED CUSTOM FUNC=).
"""
from __future__ import annotations

import ast
import math

CONSTANTS = {"e": math.exp(1.0), "log2e": 1.0 / math.log(2.0), "log10e": 1.0 / math.log(10.0), "ln2": math.log(2.0),
             "ln10": math.log(10.0), "pi": 3.14159265358979323844, "pi_2": 3.14159265358979323844 * 0.5,
             "pi_4": 3.14159265358979323844 * 0.25, "sqrt2": math.sqrt(2.0), "sqrt1_2": math.sqrt(0.5)}
UNARY = ("neg", "sqrt", "exp", "log", "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "sinh", "cosh",
         "tanh", "erf", "erfc", "step", "square", "cube", "recip", "abs")
BINARY = ("add", "sub", "mul", "div", "pow", "atan2", "min", "max")
FUNCS = {**{f: 1 for f in UNARY if f != "neg"}, "atan2": 2, "min": 2, "max": 2, "select": 3}
OP_VAR, OP_CONST = 0, 1
OPCODE = {**{f: 10 + k for k, f in enumerate(UNARY)}, **{f: 50 + k for k, f in enumerate(BINARY)}, "select": 90,
          "then": 91, "else": 92}            # then / else: markers before the two branches of select, not functions
_BINOP = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}
_LEPTON_OP = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^"}


def parse(func: str, var) -> ast.AST:
    """The checked expression tree (ast.Expression body); ValueError on anything outside the syntax above."""
    if not isinstance(func, str) or not func.strip():
        raise ValueError("custom func must be a non-empty string")
    var = list(var)
    clash = [v for v in var if v in CONSTANTS or v in FUNCS]
    if clash or len(set(var)) != len(var) or not all(isinstance(v, str) and v.isidentifier() for v in var):
        raise ValueError(f"custom var must be distinct identifiers that are not constants or functions, got {var}")
    try:
        tree = ast.parse(func.replace("^", "**"), mode="eval").body
    except SyntaxError as e:
        raise ValueError(f"custom func {func!r}: {e.msg}") from None
    used = set()

    def check(n):
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOP:
            check(n.left), check(n.right)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            check(n.operand)
        elif isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            pass
        elif isinstance(n, ast.Name):
            if n.id not in var and n.id not in CONSTANTS:
                raise ValueError(f"custom func {func!r}: unknown name {n.id!r} (variables {var})")
            used.add(n.id)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id not in FUNCS:
                raise ValueError(f"custom func {func!r}: unsupported function {n.func.id!r} (supported {sorted(FUNCS)})")
            if len(n.args) != FUNCS[n.func.id]:
                raise ValueError(f"custom func {func!r}: {n.func.id} takes {FUNCS[n.func.id]} arguments")
            for a in n.args:
                check(a)
        else:
            raise ValueError(f"custom func {func!r}: unsupported syntax {ast.dump(n)[:60]}")
    check(tree)
    return tree


def compile_program(func: str, var):
    """(ops, iargs, consts): postfix opcodes; iargs[k] = the variable index (OP_VAR) or the constant index (OP_CONST).
    select(c, a, b) is emitted as c, then, a, else, b, select."""
    var = list(var)
    tree = parse(func, var)
    ops, iargs, consts = [], [], []

    def emit(n):
        if isinstance(n, ast.BinOp):
            emit(n.left), emit(n.right)
            ops.append(OPCODE[_BINOP[type(n.op)]]), iargs.append(0)
        elif isinstance(n, ast.UnaryOp):
            emit(n.operand)
            if isinstance(n.op, ast.USub):
                ops.append(OPCODE["neg"]), iargs.append(0)
        elif isinstance(n, ast.Constant) or (isinstance(n, ast.Name) and n.id in CONSTANTS):
            consts.append(float(n.value) if isinstance(n, ast.Constant) else CONSTANTS[n.id])
            ops.append(OP_CONST), iargs.append(len(consts) - 1)
        elif isinstance(n, ast.Name):
            ops.append(OP_VAR), iargs.append(var.index(n.id))
        else:
            for k, a in enumerate(n.args):
                if n.func.id == "select" and k > 0:
                    ops.append(OPCODE["then" if k == 1 else "else"]), iargs.append(0)
                emit(a)
            ops.append(OPCODE[n.func.id]), iargs.append(0)
    emit(tree)
    return ops, iargs, consts


def _safe(f, *a):
    try:
        return float(f(*a))
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan


_MATH = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos, "tan": math.tan,
         "sec": lambda x: 1.0 / math.cos(x), "csc": lambda x: 1.0 / math.sin(x), "cot": lambda x: 1.0 / math.tan(x),
         "asin": math.asin, "acos": math.acos, "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh,
         "tanh": math.tanh, "erf": math.erf, "erfc": math.erfc, "step": lambda x: 1.0 if x >= 0 else 0.0,
         "square": lambda x: x * x, "cube": lambda x: x * x * x, "recip": lambda x: 1.0 / x, "abs": abs,
         "atan2": math.atan2, "min": min, "max": max, "select": lambda c, a, b: a if c != 0 else b}


def evaluate(func: str, var, values) -> float:
    """The expression at values (one float per variable), with Python's math (host reference)."""
    var = list(var)
    env = dict(zip(var, (float(v) for v in values)))

    def ev(n):
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            op = _BINOP[type(n.op)]
            return (a + b if op == "add" else a - b if op == "sub" else a * b if op == "mul" else
                    _safe(lambda: a / b) if op == "div" else _safe(math.pow, a, b))
        if isinstance(n, ast.UnaryOp):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            return CONSTANTS[n.id] if n.id in CONSTANTS else env[n.id]
        return _safe(_MATH[n.func.id], *[ev(a) for a in n.args])
    return ev(parse(func, var))


def to_lepton(func: str, var) -> str:
    """The expression in Lepton syntax, fully parenthesised (numbers as repr(float))."""
    def w(n):
        if isinstance(n, ast.BinOp):
            return f"({w(n.left)}{_LEPTON_OP[_BINOP[type(n.op)]]}{w(n.right)})"
        if isinstance(n, ast.UnaryOp):
            return f"(-{w(n.operand)})" if isinstance(n.op, ast.USub) else w(n.operand)
        if isinstance(n, ast.Constant):
            return repr(float(n.value))
        if isinstance(n, ast.Name):
            return n.id
        return f"{n.func.id}({','.join(w(a) for a in n.args)})"
    return w(parse(func, var))
