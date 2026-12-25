"""custom CV block (2026-12-16, TODOLIST 1215 H132; spec/cv.py "custom", PLUMED CUSTOM / MATHEVAL).

forward(s (n_cv,)) -> value (1,): the postfix program of spec.expression.compile_program run on s[args] in s's dtype.
The program (opcodes, operand indices) is a pair of int lists fixed at construction (TorchScript constants of the
loop; no tensor -> host reads), the numeric constants a buffer: no host sync, CUDA-Graph friendly. Forces come from
autograd through the torch operations (step / select / min / max: torch's subgradients, step has zero derivative as
in Lepton).

select (2026-12-23): both branches run, and torch.where alone would send 0 * inf = NaN back through a branch that is not
selected (sqrt(-x) at x > 0). Inside a branch that is off, every operator therefore gets 0.5 as its operands
(masked_fill: zero gradient to what is before it); all operators here are finite with finite derivatives at 0.5. The
selected branch is untouched, its domain errors stay NaN. Programs without select run as before.
"""
from typing import List

import numpy as np
import torch

from ...spec.expression import OP_CONST, OP_VAR, OPCODE, compile_program

_U = {k: v for k, v in OPCODE.items()}


class CustomBlock(torch.nn.Module):
    ops: List[int]
    iargs: List[int]

    def __init__(self, func: str, var, args, out_slot: int):
        super().__init__()
        ops, iargs, consts = compile_program(func, var)
        self.ops = [int(o) for o in ops]
        self.iargs = [int(i) for i in iargs]
        self.register_buffer("consts", torch.tensor(np.asarray(consts + [0.0], dtype=np.float64)))
        self.register_buffer("args_t", torch.tensor(np.asarray(args, dtype=np.int64), dtype=torch.long))
        self.register_buffer("out_t", torch.tensor([int(out_slot)], dtype=torch.long))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = s.index_select(0, self.args_t)
        c = self.consts.to(s.dtype)
        st: List[torch.Tensor] = []
        off: List[torch.Tensor] = []                        # enclosing select branches: true = not selected
        for k in range(len(self.ops)):
            op = self.ops[k]
            if op == 0:                                     # OP_VAR
                st.append(x[self.iargs[k]])
            elif op == 1:                                   # OP_CONST
                st.append(c[self.iargs[k]])
            elif op < 50:                                   # unary
                a = st.pop()
                if len(off) > 0:
                    a = a.masked_fill(off[-1], 0.5)
                if op == 10:
                    r = -a
                elif op == 11:
                    r = torch.sqrt(a)
                elif op == 12:
                    r = torch.exp(a)
                elif op == 13:
                    r = torch.log(a)
                elif op == 14:
                    r = torch.sin(a)
                elif op == 15:
                    r = torch.cos(a)
                elif op == 16:
                    r = torch.tan(a)
                elif op == 17:
                    r = 1.0 / torch.cos(a)
                elif op == 18:
                    r = 1.0 / torch.sin(a)
                elif op == 19:
                    r = 1.0 / torch.tan(a)
                elif op == 20:
                    r = torch.asin(a)
                elif op == 21:
                    r = torch.acos(a)
                elif op == 22:
                    r = torch.atan(a)
                elif op == 23:
                    r = torch.sinh(a)
                elif op == 24:
                    r = torch.cosh(a)
                elif op == 25:
                    r = torch.tanh(a)
                elif op == 26:
                    r = torch.erf(a)
                elif op == 27:
                    r = torch.erfc(a)
                elif op == 28:
                    r = (a >= 0).to(a.dtype)
                elif op == 29:
                    r = a * a
                elif op == 30:
                    r = a * a * a
                elif op == 31:
                    r = 1.0 / a
                else:
                    r = torch.abs(a)
                st.append(r)
            elif op < 90:                                   # binary
                b = st.pop()
                a = st.pop()
                if len(off) > 0:
                    a = a.masked_fill(off[-1], 0.5)
                    b = b.masked_fill(off[-1], 0.5)
                if op == 50:
                    r = a + b
                elif op == 51:
                    r = a - b
                elif op == 52:
                    r = a * b
                elif op == 53:
                    r = a / b
                elif op == 54:
                    r = torch.pow(a, b)
                elif op == 55:
                    r = torch.atan2(a, b)
                elif op == 56:
                    r = torch.minimum(a, b)
                else:
                    r = torch.maximum(a, b)
                st.append(r)
            elif op == 91:                                  # then: a of select(c, a, b) follows, c on top of st
                m = st[-1] == 0
                off.append(m if len(off) == 0 else m | off[-1])
            elif op == 92:                                  # else: b follows, c below a
                off.pop()
                m = st[-2] != 0
                off.append(m if len(off) == 0 else m | off[-1])
            else:                                           # select(c, a, b)
                off.pop()
                b = st.pop()
                a = st.pop()
                cnd = st.pop()
                st.append(torch.where(cnd != 0, a, b))
        return st[0].reshape(1)


def _check_opcodes():
    """The literal opcodes in forward follow spec.expression.OPCODE (import-time check)."""
    names = ["neg", "sqrt", "exp", "log", "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "sinh",
             "cosh", "tanh", "erf", "erfc", "step", "square", "cube", "recip", "abs"]
    want = {**{n: 10 + k for k, n in enumerate(names)},
            **{n: 50 + k for k, n in enumerate(["add", "sub", "mul", "div", "pow", "atan2", "min", "max"])},
            "select": 90, "then": 91, "else": 92}
    if not (OP_VAR == 0 and OP_CONST == 1 and want == _U):
        raise RuntimeError("custom_cv opcodes out of sync with spec.expression")


_check_opcodes()
