"""Separable per-CV bias terms in one TorchScript module (semantics: om_sampling.spec.bias).

forward(s (n_cv,), params (n_params,)) -> energy (scalar). kappa / at are read from `params` (the TorchForce global
parameters, in BiasModel.param_names order); exp / eps / offset are constants.
"""
from typing import List

import numpy as np
import torch

from .cvset import _f64, _long
from .geometry import periodic_wrap


class BiasSet(torch.nn.Module):
    def __init__(self, biases: list, cvs: list):
        super().__init__()
        slot = {c.name: i for i, c in enumerate(cvs)}
        period = {c.name: c.period for c in cvs}
        self.param_names: List[str] = []
        pidx = {}
        for b in biases:
            for g in b.global_parameters():
                if g in pidx:
                    raise ValueError(f"duplicate global parameter {g}")
                pidx[g] = len(self.param_names)
                self.param_names.append(g)
        harm, walls = [], []
        for b in biases:
            for i, cv in enumerate(b.cvs):
                row = (slot[cv], pidx[b.global_name("kappa", cv)], pidx[b.global_name("at", cv)], period[cv])
                if b.kind == "harmonic":
                    harm.append(row)
                else:
                    p = b.parameters
                    walls.append(row + (p["exp"][i], p["eps"][i], p["offset"][i], b.kind == "upper_wall"))
        self.n_harm, self.n_wall = len(harm), len(walls)
        for pre, rows in (("h", harm), ("w", walls)):
            self.register_buffer(f"{pre}_slot", _long([r[0] for r in rows]))
            self.register_buffer(f"{pre}_k", _long([r[1] for r in rows]))
            self.register_buffer(f"{pre}_at", _long([r[2] for r in rows]))
            self.register_buffer(f"{pre}_period", _f64([r[3] for r in rows]))
        self.register_buffer("w_exp", _f64([r[4] for r in walls]))
        self.register_buffer("w_eps", _f64([r[5] for r in walls]))
        self.register_buffer("w_off", _f64([r[6] for r in walls]))
        self.register_buffer("w_upper", torch.tensor(np.array([r[7] for r in walls], dtype=bool)))

    def forward(self, s: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        e = torch.zeros((), dtype=s.dtype, device=s.device)
        if self.n_harm > 0:
            d = periodic_wrap(s.index_select(0, self.h_slot) - params.index_select(0, self.h_at), self.h_period.to(s.dtype))
            e = e + 0.5 * (params.index_select(0, self.h_k) * d * d).sum()
        if self.n_wall > 0:
            d = periodic_wrap(s.index_select(0, self.w_slot) - params.index_select(0, self.w_at), self.w_period.to(s.dtype))
            off, eps = self.w_off.to(s.dtype), self.w_eps.to(s.dtype)
            u = torch.where(self.w_upper, (d + off) / eps, (off - d) / eps)  # > 0 where the wall is active
            active = u > 0
            u_safe = torch.where(active, u, torch.ones_like(u))  # no pow(0, exp-1) in the backward pass
            k = params.index_select(0, self.w_k)
            e = e + torch.where(active, k * torch.pow(u_safe, self.w_exp.to(s.dtype)), torch.zeros_like(u)).sum()
        return e


class BiasModel(torch.nn.Module):
    """U(R, box; params) = BiasSet(CVSet(R, box), params)."""

    def __init__(self, cvset: torch.nn.Module, biasset: BiasSet):
        super().__init__()
        self.cv = cvset
        self.bias = biasset

    def forward(self, positions: torch.Tensor, box: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return self.bias(self.cv(positions, box), params)
