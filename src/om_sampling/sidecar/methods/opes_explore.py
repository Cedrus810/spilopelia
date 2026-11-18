"""OPES_METAD_EXPLORE on the Sidecar, PLUMED 2.10 semantics (src/opes/OPESmetad.cpp, the mode::explore template
instance; design docs/design_opes_explore.md, user decisions OE1-OE5 2026-11-18). Subclass of OPESMethod: the kernel
list, compression, Zed machinery and the path-B table are shared; only the explore-specific constants, the kernel
height, KDEnorm and the bias prefactor differ. numpy + math only (the Sidecar does not import torch).

EXPLORE estimates the well-tempered TARGET distribution p_WT(s) ~ [P(s)]^(1/gamma) with UNWEIGHTED kernels (plain
KDE), while OPES_METAD estimates the unbiased P(s) with kernels weighted by exp(V/kT). Differences ported from
OPESmetad.cpp (line numbers of the 2.10.1 source):
  * bias prefactor gamma - 1 instead of 1 - 1/gamma (:401-405); BIASFACTOR=inf refused (:402);
  * V = (gamma-1) kT log(p_WT/Zed + epsilon) (:966-976, same calculate(), prefactor from the attribute);
  * kernel height 1 (plain KDE, :1044) times prod(sigma0/sigma) (:1100-1103); log_weight = V/kbt is still computed
    and written to the KERNELS log (:1012-1017, :1108) but does not enter the height; sum_weights still accumulates
    exp(V/kT) (:1032-1034) - only rct/neff use it;
  * KDEnorm = counter (:1043, :720, :812) instead of sum_weights;
  * the user SIGMA is the kernel width divided by sqrt(gamma): sigma0 = sigma_user * sqrt(gamma) (:426-430);
  * epsilon = exp(-BARRIER/((gamma-1) kT)) (:437, via the prefactor) and KERNEL_CUTOFF = sqrt(2 BARRIER/kT) without
    the prefactor (:446-450);
  * with ADAPTIVE sigma the variance would not be divided by gamma (:1049) - not ported (fixed sigma only, OE3).
Fixed SIGMA only (OE3): sigma = sigma0 everywhere, so height = prod(sigma0/sigma) = 1. Deposition timing, compression,
Zed and the D1 table commit are OPES_METAD's (contract §5.1); rct is a reference estimate, do NOT reweight with it
(official documentation).
"""
from __future__ import annotations

import math

import numpy as np

from .metad import KB_PLUMED, PlumedGrid
from .opes import OPESMethod


def opes_explore_constants(p: dict) -> dict:
    """OPESmetad<explore>'s derived constants from the bias parameters (spec.bias kind opes_explore), in PLUMED's
    operation order. gamma must be finite and > 1 (BIASFACTOR=inf is refused in EXPLORE mode, :402)."""
    kbt = KB_PLUMED * float(p["temperature"])
    barrier = float(p["barrier"])
    bf = p.get("biasfactor")
    biasfactor = barrier / kbt if bf is None else float(bf)
    if not biasfactor > 1.0:
        raise ValueError(f"opes_explore: biasfactor {biasfactor!r} must be > 1 (barrier / kT when not given); "
                         "BIASFACTOR=inf is not compatible with EXPLORE mode (:402)")
    prefactor = biasfactor - 1.                                   # :404 (not 1 - 1/gamma)
    epsilon = float(p["epsilon"]) if p.get("epsilon") is not None else math.exp(-barrier / prefactor / kbt)
    if not epsilon > 0:
        raise ValueError("opes_explore: epsilon must be > 0 (is the barrier too high?)")
    cutoff = float(p["kernel_cutoff"]) if p.get("kernel_cutoff") is not None else math.sqrt(2. * barrier / kbt)
    if not cutoff > 0:
        raise ValueError("opes_explore: kernel_cutoff must be > 0")
    thr = float(p.get("compression_threshold", 1.0))
    threshold2 = thr * thr
    if threshold2 != 0 and not (0 < threshold2 < cutoff * cutoff):
        raise ValueError("opes_explore: compression_threshold must be smaller than kernel_cutoff")
    return {"kbt": kbt, "biasfactor": biasfactor, "prefactor": prefactor, "epsilon": epsilon, "cutoff": cutoff,
            "cutoff2": cutoff * cutoff, "val_at_cutoff": math.exp(-0.5 * (cutoff * cutoff)), "threshold2": threshold2}


class OPESExploreMethod(OPESMethod):
    """Sidecar method "opes_explore": one bias of kind "opes_explore", one walker (OE3, fixed SIGMA only).

    Deposition at every update sample that is not the initial one, as OPES_METAD (PACE = segment_steps *
    update_stride). Target at an update boundary b: {bias name: V at the grid nodes} including the kernel of b;
    the MD commits it at b + 1 (D1). The state (kernels, counter, sum_weights, sum_weights2, Zed) is the parent's;
    KDEnorm = counter is derived on load.
    """

    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "opes_explore"]
        if len(bs) != 1:
            raise ValueError(f"method opes_explore needs exactly one bias of kind 'opes_explore', "
                             f"got {[b.name for b in bs]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method opes_explore: one walker only (decision OE3, 2026-11-18)")
        self.bias = b = bs[0]
        p = b.parameters
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]  # the sample carries every CV of the config
        self.d = len(b.cvs)
        self.periodic = [period[cv] > 0 for cv in b.cvs]
        c = opes_explore_constants(p)
        self.kbt, self.biasfactor, self.prefactor = c["kbt"], c["biasfactor"], c["prefactor"]
        self.epsilon, self.cutoff2, self.val_at_cutoff = c["epsilon"], c["cutoff2"], c["val_at_cutoff"]
        self.threshold2 = c["threshold2"]
        # OE2 (PLUMED :426-430): the user SIGMA is the width of the unbiased-fluctuation kernel; the kernels of the
        # target estimate are broader by sqrt(gamma).
        self.sigma0 = [float(s) * math.sqrt(self.biasfactor) for s in p["sigma"]]
        self.sigma_min = [float(s) for s in p["sigma_min"]] if p.get("sigma_min") is not None else None
        if self.sigma_min is not None and any(m > s for m, s in zip(self.sigma_min, self.sigma0)):
            raise ValueError("opes_explore: sigma_min must not exceed sigma * sqrt(gamma) (PLUMED checks it against "
                             "the scaled sigma0)")
        self.fixed_sigma = True   # the only mode (OE3); PLUMED's EXPLORE size for sigma rescaling would be counter
        self.no_zed = bool(p.get("no_zed", False))
        self.recursive_merge = not bool(p.get("recursive_merge_off", False))
        self.grid_args = (list(p["grid_min"]), list(p["grid_max"]), [int(n) for n in p["grid_bin"]], self.periodic)
        self.grid = PlumedGrid(*self.grid_args)
        self.track_decisions = bool((options or {}).get("track_decisions", False))  # tests: merge-decision margins
        self._reset()

    def _reset(self) -> None:
        super()._reset()
        self.kdenorm = float(self.counter)    # EXPLORE: KDEnorm = counter (:1043), not sum_weights

    def load(self, state: dict) -> None:
        super().load(state)
        self.kdenorm = float(self.counter)

    def _deposit(self, step: int, time_ps: float, center, walker: int = 0) -> None:
        """OPESmetad<explore>::update's deposition (:1008-1110): unweighted kernel, KDEnorm = counter. The sum_weights
        bookkeeping still runs on exp(V/kT) (:1032-1034) - only rct/neff read it - and log_weight still goes into the
        KERNELS log (:1108)."""
        bias, _ = self.bias_and_derivatives(center)          # calculate() of this step, before the update
        old_kdenorm, old_nker = self.kdenorm, len(self.kernels)
        self.delta, self._margins = [], []
        log_weight = bias / self.kbt
        height = math.exp(log_weight)                        # only for the sum_weights bookkeeping
        sum_heights, sum_heights2 = height, height * height
        self.counter += 1
        self.sum_weights += sum_heights
        self.sum_weights2 += sum_heights2
        neff = math.pow(1 + self.sum_weights, 2) / (1 + self.sum_weights2)
        self.kdenorm = float(self.counter)                   # :1043
        height = 1.0                                         # :1044 plain KDE
        sigma = list(self.sigma0)                            # fixed SIGMA (OE3): no rescaling branch
        for i in range(self.d):                              # :1100-1103 (identity here: sigma = sigma0)
            height *= (self.sigma0[i] / sigma[i])
        merges = self._add_kernel(height, center, sigma)
        if not self.no_zed:
            ks, ds = len(self.kernels), len(self.delta)
            if ks * ks < (3 * ks * ds + 2 * ds * ds * 1 + 100):  # few_kernels (NumParallel_ = 1)
                sum_uprob = 0.0
                for k in range(ks):
                    ck = self.kernels[k][1]
                    for kk in range(ks):
                        sum_uprob += self._kernel(self.kernels[kk], ck)
            else:
                delta_sum_uprob = 0.0
                for k in range(ks):
                    for dk in self.delta:
                        sign = -1 if dk[0] < 0 else 1
                        delta_sum_uprob += self._kernel(dk, self.kernels[k][1]) + sign * self._kernel(self.kernels[k], dk[1])
                for dk in self.delta:
                    sign = -1 if dk[0] < 0 else 1
                    for ddk in self.delta:
                        delta_sum_uprob -= sign * self._kernel(ddk, dk[1])
                sum_uprob = self.zed * old_kdenorm * old_nker + delta_sum_uprob
            self.zed = sum_uprob / self.kdenorm / len(self.kernels)
        self.last = {"step": step, "bias": bias, "rct": self.kbt * math.log(self.sum_weights / self.counter),
                     "zed": self.zed, "neff": neff, "nker": len(self.kernels), "merges": merges,
                     "decision_margin": min(self._margins, default=None)}
        self.new_hills.append({"step": step, "time_ps": time_ps, "center": list(center), "sigma": sigma,
                               "height": height, "logweight": log_weight, "walker": walker, "nker": len(self.kernels),
                               "zed": self.zed})
        self.delta = []


__all__ = ["OPESExploreMethod", "opes_explore_constants"]
