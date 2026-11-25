"""CV-space path (kind cvpath, docs/design_ptp1b_base.md §2, B2; PLUMED FUNCPATHGENERAL): s or z of K reference
frames in the space of m other CVs. D_i = sum_j c_j^2 wrap(x_j - f_ij)^2; the exponentials take D - D_min (contract
§1.2), so s = sum_i i w_i / sum w and z = D_min - ln(sum w) / lambda with w_i = exp(-lambda (D_i - D_min)). TorchScript,
no host sync (torch.min is a device reduction)."""

import torch

from .geometry import periodic_wrap


class CVPathBlock(torch.nn.Module):
    layer: int        # derived-CV depth: evaluated in that layer of CVSet, after the layer's combine rows
    out: int          # output slot in s
    is_s: bool
    lam: float

    def __init__(self, arg_slots, frames, coefficients, periods, lam: float, component: str, layer: int, out: int):
        super().__init__()
        f64 = lambda v: torch.tensor(v, dtype=torch.float64)
        self.register_buffer("arg", torch.tensor(list(arg_slots), dtype=torch.long))
        self.register_buffer("F", f64([list(f) for f in frames]))
        self.register_buffer("c2", f64([c * c for c in coefficients]))
        self.register_buffer("per", f64(list(periods)))
        self.register_buffer("idx", torch.arange(1, len(frames) + 1, dtype=torch.float64))
        self.lam = float(lam)
        self.is_s = component == "s"
        self.layer = int(layer)
        self.out = int(out)
        self.register_buffer("out_t", torch.tensor([int(out)], dtype=torch.long))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = s.index_select(0, self.arg)
        d = periodic_wrap(x.unsqueeze(0) - self.F.to(s.dtype), self.per.to(s.dtype).unsqueeze(0))
        D = (self.c2.to(s.dtype).unsqueeze(0) * d * d).sum(dim=1)
        dmin = D.min()
        w = torch.exp(-self.lam * (D - dmin))
        z = w.sum()
        if self.is_s:
            return (self.idx.to(s.dtype) * w).sum() / z
        return dmin - torch.log(z) / self.lam
