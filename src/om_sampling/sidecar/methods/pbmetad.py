"""PBMetaD (parallel-bias metadynamics) on the Sidecar, PLUMED 2.10 semantics (src/bias/PBMetaD.cpp; design
docs/design_pbmetad.md, user decisions PB1-PB5 2026-11-18). numpy + math only (the Sidecar does not import torch).

One bias of kind "pbmetad" with N cvs (N >= 1, no upper limit, PB5): every CV gets its own one-dimensional metad
bias V_i(s_i) held as a PlumedGrid built from its hills (the metad.py port: PLUMED layout, Hermite spline) with
PBMetaD's own kernel: the Gaussian truncated at dp2 = 6.25 WITHOUT MetaD's stretch (PBMetaD.cpp keeps stretchA = 1,
stretchB = 0, :306-307, and never sets them; checked 2026-11-18: with the stretch the replay misses PLUMED PBMETAD by
1e-4 relative after one hill, without it the N = 1 case equals PLUMED's PBMETAD, while MetaD's stretched kernel equals
PLUMED's METAD on the same samples). Fixed sigma per CV (PB1). The MD sees N one-dimensional tables combined by a log-sum-exp (the runtime side,
PathBPBMetaD); this module owns the deposition history and the heights.

What is ported from PLUMED 2.10 (PBMetaD.cpp, line numbers of the 2.10.1 source):
  * combination (calculate, :1205-1254): bmin = min_i V_i; ene = sum_i exp((-V_i + bmin)/kT); the force on CV i is
    -exp((-V_i+bmin)/kT)/ene * dV_i/ds_i (a softmax weight times that dimension's own bias derivative, :1240); the
    bias value is V_pb = -kT*(ln ene - ln N) + bmin (:1252). The bmin shift cancels analytically.
  * kernel (evaluateGaussian, :1160-1203): h*exp(-dp2) for dp2 < 6.25 (dp = difference/sigma), 0 beyond; no stretch.
  * deposition (update, :1277-1367), every PACE steps and none on the first step (isFirstStep_, as MetaD): V_i are
    read before any hill of the round is added (:1287-1301); h_i = exp((-V_i+bmin)/kT) (:1304); norm = sum h_i;
    height_i = h_i * height0 / norm (:1310) - HEIGHT is one scalar shared by all dimensions and one round deposits
    exactly height0 in total, split by the softmax; well-tempered (BIASFACTOR, :528-537) multiplies
    exp(-V_i/(kT*(gamma-1))) with the dimension's OWN V_i (:1311-1313); then one hill per dimension, centre s_i,
    sigma = sigma0_i (:1354-1366). The bias value V_pb is evaluated at every sample with PLUMED's arithmetic.
  * INTERVAL / PF families / ADAPTIVE / TAU / SELECTOR / disk walkers are not supported (PB1-PB4), and neither is
    PLUMED's grid-less mode: the grids are required (the path B tables are built from them).

Scalar sums run in PLUMED's order with math.exp (libm), so the deposition history matches PLUMED up to rounding (the
replay test, tests/pbmetad, compares against `plumed driver` PBMETAD with a rounding-derived tolerance, as tests/metad).
Multi-walker: not in this version (PB4; the on_round semantics are written down in design_pbmetad.md §2 for the
second wave - no rescale round trip, unlike MetaD's WALKERS_MPI HILLS handling).

Config: one bias with kind "pbmetad" (spec.bias). The table committed to the MD is the concatenation of the N family
tables in CV order; the node counts are the family grids' table shapes (periodic axis: nbin + 1 nodes).
"""
from __future__ import annotations

import math

import numpy as np

from ._logs import HillsLog
from .metad import KB_PLUMED, PlumedGrid

NO_STRETCH = (1.0, 0.0)  # PBMetaD.cpp stretchA / stretchB (:306-307): PBMETAD does not stretch its kernel


class PBMetaDMethod(HillsLog):
    """Sidecar method "pbmetad" (sidecar.methods). One bias of kind "pbmetad", one walker (PB4).

    Deposition: one hill in every dimension at every update sample that is not the initial one (the MD flags update
    boundaries every update_stride segments, so PACE = segment_steps * update_stride; the initial sample of a fresh
    run is PLUMED's first step, which deposits nothing). Target at an update boundary b: the concatenated tables
    {bias name: [family 0 nodes, family 1 nodes, ...]} including the hills of b.
    """

    def __init__(self, config, options: dict):
        pb = [b for b in config.biases if b.kind == "pbmetad"]
        if len(pb) != 1:
            raise ValueError(f"method pbmetad needs exactly one bias of kind 'pbmetad', got {[b.name for b in pb]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method pbmetad: one walker only in this version (decision PB4, 2026-11-18; the "
                             "on_round semantics are in docs/design_pbmetad.md §2)")
        self.bias = b = pb[0]
        p = b.parameters
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]  # the sample carries every CV of the config
        self.n = len(self.idx)
        self.sigma = [float(s) for s in p["sigma"]]
        self.height0 = float(p["height"])
        self.biasfactor = p.get("biasfactor")
        self.welltemp = self.biasfactor is not None
        self.kbt = KB_PLUMED * float(p["temperature"])
        self.grid_args = [([p["grid_min"][k]], [p["grid_max"][k]], [int(p["grid_bin"][k])], [period[b.cvs[k]] > 0])
                          for k in range(self.n)]
        self.grids = [PlumedGrid(*ga) for ga in self.grid_args]
        self.hills = []      # [step, time_ps, family, centre, height, walker] in deposition order
        self.new_hills = []  # dicts since the worker last collected them (hills.jsonl, with the family tag)
        self.last_v_pb = None  # V_pb of the most recent sample (PLUMED's arithmetic; for the log / reweighting)

    def _v_pb(self, v) -> float:
        """PLUMED PBMetaD::calculate's bias value (:1228-1252), in its operation order."""
        bmin = min(v)
        ene = 0.0
        for x in v:
            ene += math.exp((-x + bmin) / self.kbt)
        return -self.kbt * (math.log(ene) - math.log(self.n)) + bmin

    def _readout(self, sample: dict):
        """Per-family centres (Value::applyPeriodicity, as MetaD) and V_i = V_i(s_i) before any hill of this boundary."""
        s = [float(sample["cv"][i]) for i in self.idx]
        centers = [self.grids[k].bring_back(0, s[k]) for k in range(self.n)]
        v = [self.grids[k].get_value([centers[k]]) for k in range(self.n)]
        return centers, v

    def on_sample(self, sample: dict) -> None:
        """Single walker. V_pb is evaluated at every sample (PLUMED evaluates calculate() every step); hills are
        deposited at update samples that are not the initial one."""
        centers, v = self._readout(sample)
        self.last_v_pb = self._v_pb(v)
        if not (sample["update"] and not sample["initial"]):
            return
        bmin = min(v)
        h = [math.exp((-v[k] + bmin) / self.kbt) for k in range(self.n)]
        norm = 0.0
        for x in h:                       # PLUMED accumulates norm in argument order (:1303-1307)
            norm += x
        heights = [h[k] * (self.height0 / norm) for k in range(self.n)]
        if self.welltemp:
            if self.biasfactor > 1.0:
                for k in range(self.n):   # the WT suppression uses the dimension's own V_i (:1311-1313)
                    heights[k] *= math.exp(-v[k] / (self.kbt * (self.biasfactor - 1.0)))
            else:                         # biasfactor == 1: as MetaD's convention (height() in methods/metad.py)
                for k in range(self.n):
                    heights[k] *= math.exp(-v[k] / self.kbt)
        step, t, walker = int(sample["step"]), float(sample["sim_time_ps"]), int(sample.get("walker_id", 0))
        for k in range(self.n):           # PLUMED adds the hills in argument order (:1354-1366)
            self.grids[k].add_hill([centers[k]], [self.sigma[k]], heights[k], stretch=NO_STRETCH)
            rec = [step, t, k, [centers[k]], heights[k], walker]
            self.hills.append(rec)
            self.new_hills.append({"step": step, "time_ps": t, "family": k, "cv": self.bias.cvs[k],
                                   "center": [centers[k]], "height": heights[k], "walker": walker})

    def prepare(self, step: int) -> dict:
        """The N family tables concatenated in CV order; the runtime splits them by the per-family node counts."""
        # 2026-11-27 (C1): one float64 ndarray (the families' tables back to back, as before)
        return {self.bias.name: np.concatenate([g.table_values() for g in self.grids])}

    def summary(self, target: dict) -> dict:
        """What the results log keeps instead of the full concatenated table."""
        return {"hills": len(self.hills), "families": self.n, "table_points": len(target[self.bias.name])}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"hills": self.hills}

    def load(self, state: dict) -> None:
        self.grids = [PlumedGrid(*ga) for ga in self.grid_args]
        self.hills = []
        for rec in state["hills"]:
            step, t, fam, center, h = rec[:5]
            self.grids[fam].add_hill([center[0]], [self.sigma[fam]], h, stretch=NO_STRETCH)
            self.hills.append([step, t, fam, list(center), h, rec[5] if len(rec) > 5 else 0])
        self.new_hills = []
        self.last_v_pb = None
