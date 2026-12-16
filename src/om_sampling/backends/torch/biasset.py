"""Separable per-CV bias terms in one TorchScript module (semantics: om_sampling.spec.bias).

forward(s (n_cv,), params (n_params,)) -> energy (scalar). kappa / at are read from `params` (the TorchForce global
parameters, in BiasModel.param_names order); exp / eps / offset are constants.
"""
from typing import List

import numpy as np
import torch

from .cvset import _f64, _long
from .geometry import periodic_wrap


class ExternalGrid(torch.nn.Module):
    """spec/bias.py external: kappa * V(s) on a 1-D / 2-D grid, Catmull-Rom per axis (bias/reference.external_value
    is the numpy reference). Index arithmetic stays on the device (no host sync)."""

    def __init__(self, grid: dict, slots: List[int], kidx: int):
        super().__init__()
        self.dim = len(slots)
        self.register_buffer("slots", _long(slots))
        self.register_buffer("values", _f64(np.asarray(grid["values"], dtype=np.float64).reshape(-1)))
        self.lo = [float(v) for v in grid["lo"]]
        self.dx = [float(v) for v in grid["dx"]]
        self.n = [int(v) for v in grid["n"]]
        self.periodic = [bool(v) for v in grid["periodic"]]
        self.kidx = kidx
        self.register_buffer("offs", _long([-1, 0, 1, 2]))

    def _axis(self, x: torch.Tensor, k: int):
        n = self.n[k]
        u = (x - self.lo[k]) / self.dx[k]
        if self.periodic[k]:
            i = torch.floor(u)
            t = u - i
            idx = torch.remainder(i.long() + self.offs, n)
        else:
            u = torch.clamp(u, 0.0, n - 1.0)
            i = torch.clamp(torch.floor(u), max=float(n - 2))
            t = u - i
            idx = torch.clamp(i.long() + self.offs, 0, n - 1)
        t2 = t * t
        t3 = t2 * t
        w = 0.5 * torch.stack([-t + 2.0 * t2 - t3, 2.0 - 5.0 * t2 + 3.0 * t3, t + 4.0 * t2 - 3.0 * t3, -t2 + t3])
        return idx, w

    def forward(self, s: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        x = s.index_select(0, self.slots)
        v = self.values.to(s.dtype)
        ia, wa = self._axis(x[0], 0)
        if self.dim == 1:
            val = (v.index_select(0, ia) * wa).sum()
        else:
            ib, wb = self._axis(x[1], 1)
            flat = (ia.unsqueeze(1) * self.n[1] + ib.unsqueeze(0)).reshape(-1)
            val = (v.index_select(0, flat).reshape(4, 4) * wa.unsqueeze(1) * wb.unsqueeze(0)).sum()
        return params[self.kidx] * val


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
        harm, walls, funnels, abmds, lins = [], [], [], [], []
        flats = []
        ext = []
        for b in biases:
            if b.kind == "external":                 # spec/bias.py external: kappa * V(s) on a grid
                from ...bias.reference import external_grid
                ext.append(ExternalGrid(external_grid(b, period), [slot[cv] for cv in b.cvs],
                                        pidx[b.global_name("kappa", b.cvs[0])]))
                continue
            if b.kind == "funnel":                   # (z, r): spec/bias.py funnel
                p = b.parameters
                funnels.append((slot[b.cvs[0]], slot[b.cvs[1]], pidx[b.global_name("kappa", b.cvs[1])], p["z_cc"],
                                float(np.tan(p["alpha"])), p["r_cyl"]))
                continue
            if b.kind == "abmd":                     # spec/bias.py abmd: rho = d^2 vs the Sidecar's rhomin
                for cv in b.cvs:
                    abmds.append((slot[cv], pidx[b.global_name("kappa", cv)], pidx[b.global_name("at", cv)],
                                  pidx[b.global_name("rhomin", cv)], period[cv]))
                continue
            for i, cv in enumerate(b.cvs):
                row = (slot[cv], pidx[b.global_name("kappa", cv)], pidx[b.global_name("at", cv)], period[cv])
                if b.kind == "harmonic":
                    harm.append(row)
                elif b.kind == "linear":                 # kappa * d (spec/bias.py linear)
                    lins.append(row)
                elif b.kind == "flat_bottom":            # 0.5 k (|d| - w)^2 outside the flat region (H73)
                    flats.append(row + (b.parameters["width"][i],))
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
        self.n_lin = len(lins)
        for k, col in (("l_slot", 0), ("l_k", 1), ("l_at", 2)):
            self.register_buffer(k, _long([r[col] for r in lins]))
        self.register_buffer("l_period", _f64([r[3] for r in lins]))
        self.n_abmd = len(abmds)
        for k, col in (("a_slot", 0), ("a_k", 1), ("a_at", 2), ("a_rm", 3)):
            self.register_buffer(k, _long([r[col] for r in abmds]))
        self.register_buffer("a_period", _f64([r[4] for r in abmds]))
        self.externals = torch.nn.ModuleList(ext)
        self.n_flat = len(flats)
        for k, col in (("fb_slot", 0), ("fb_k", 1), ("fb_at", 2)):
            self.register_buffer(k, _long([r[col] for r in flats]))
        self.register_buffer("fb_period", _f64([r[3] for r in flats]))
        self.register_buffer("fb_w", _f64([r[4] for r in flats]))
        self.n_funnel = len(funnels)
        self.register_buffer("f_z", _long([r[0] for r in funnels]))
        self.register_buffer("f_r", _long([r[1] for r in funnels]))
        self.register_buffer("f_k", _long([r[2] for r in funnels]))
        self.register_buffer("f_zcc", _f64([r[3] for r in funnels]))
        self.register_buffer("f_tan", _f64([r[4] for r in funnels]))
        self.register_buffer("f_rcyl", _f64([r[5] for r in funnels]))
        # harmonic fast path (fewer kernels per step, identical values): the periodic wrap with its period resolved at
        # construction (periodic_wrap's `safe` / mask precomputed, float32 copy for mixed precision), no wrap at all
        # when no harmonic CV is periodic, and no gather when the harmonic terms are the CVs in declaration order.
        hp = np.array([r[3] for r in harm], dtype=np.float64)
        self.h_any_periodic = bool((hp > 0).any())
        self.h_all_periodic = bool(len(hp) > 0 and (hp > 0).all())
        self.h_identity = [r[0] for r in harm] == list(range(len(cvs)))
        self.register_buffer("h_safe", _f64(np.where(hp > 0, hp, 1.0)))
        self.register_buffer("h_safe_f32", _f64(np.where(hp > 0, hp, 1.0)).float())
        self.register_buffer("h_isper", torch.tensor(hp > 0, dtype=torch.bool))

    def forward(self, s: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        if self.n_harm > 0:
            sh = s if self.h_identity else s.index_select(0, self.h_slot)
            d = sh - params.index_select(0, self.h_at)
            if self.h_any_periodic:
                safe = self.h_safe_f32 if s.dtype == torch.float32 else self.h_safe.to(s.dtype)
                wrapped = torch.remainder(d + 0.5 * safe, safe) - 0.5 * safe
                d = wrapped if self.h_all_periodic else torch.where(self.h_isper, wrapped, d)
            e = 0.5 * (params.index_select(0, self.h_k) * d * d).sum()
        else:
            e = torch.zeros((), dtype=s.dtype, device=s.device)
        if self.n_wall > 0:
            d = periodic_wrap(s.index_select(0, self.w_slot) - params.index_select(0, self.w_at), self.w_period.to(s.dtype))
            off, eps = self.w_off.to(s.dtype), self.w_eps.to(s.dtype)
            u = torch.where(self.w_upper, (d + off) / eps, (off - d) / eps)  # > 0 where the wall is active
            active = u > 0
            u_safe = torch.where(active, u, torch.ones_like(u))  # no pow(0, exp-1) in the backward pass
            k = params.index_select(0, self.w_k)
            e = e + torch.where(active, k * torch.pow(u_safe, self.w_exp.to(s.dtype)), torch.zeros_like(u)).sum()
        if self.n_lin > 0:                           # linear: kappa * d
            d = periodic_wrap(s.index_select(0, self.l_slot) - params.index_select(0, self.l_at),
                              self.l_period.to(s.dtype))
            e = e + (params.index_select(0, self.l_k) * d).sum()
        if self.n_abmd > 0:                          # abmd: 0.5 k (rho - rhomin)^2 where rho > rhomin
            d = periodic_wrap(s.index_select(0, self.a_slot) - params.index_select(0, self.a_at),
                              self.a_period.to(s.dtype))
            ex = torch.clamp(d * d - params.index_select(0, self.a_rm), min=0.0)
            e = e + 0.5 * (params.index_select(0, self.a_k) * ex * ex).sum()
        if self.n_funnel > 0:                        # R(z) = r_cyl + max(z_cc - z, 0) tan(alpha); 0.5 k (r - R)^2 if r > R
            z, r = s.index_select(0, self.f_z), s.index_select(0, self.f_r)
            R = self.f_rcyl.to(s.dtype) + torch.clamp(self.f_zcc.to(s.dtype) - z, min=0.0) * self.f_tan.to(s.dtype)
            d = torch.clamp(r - R, min=0.0)
            e = e + 0.5 * (params.index_select(0, self.f_k) * d * d).sum()
        if self.n_flat > 0:                          # flat_bottom: 0.5 k max(|d| - w, 0)^2
            d = periodic_wrap(s.index_select(0, self.fb_slot) - params.index_select(0, self.fb_at),
                              self.fb_period.to(s.dtype))
            ex = torch.clamp(torch.abs(d) - self.fb_w.to(s.dtype), min=0.0)
            e = e + 0.5 * (params.index_select(0, self.fb_k) * ex * ex).sum()
        for g in self.externals:
            e = e + g(s, params)
        return e


class BiasModel(torch.nn.Module):
    """U(R, box; params) = BiasSet(CVSet(R, box), params)."""

    def __init__(self, cvset: torch.nn.Module, biasset: BiasSet):
        super().__init__()
        self.cv = cvset
        self.bias = biasset

    def forward(self, positions: torch.Tensor, box: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return self.bias(self.cv(positions, box), params)
