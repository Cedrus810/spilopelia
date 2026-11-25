"""OPES_EXPANDED with ECV_UMBRELLAS_LINE on the Sidecar, PLUMED 2.10 semantics (src/opes/OPESexpanded.cpp,
ECVumbrellasLine.cpp; design docs/design_opes_expanded.md, EX1-EX6 drafted by Claude with the user's authorisation
2026-11-18, §7 review). numpy + math only.

One bias of kind "opes_expanded" on 1-3 CVs. The umbrellas (ECVumbrellasLine): L = |CV_MAX - CV_MIN|, n = 1 +
round(L / (SIGMA * SPACING)) centres evenly on the line from CV_MIN to CV_MAX (the midpoint if n = 1); when every CV is
periodic and spans its full period the last centre (= the first) is dropped; ADD_P0 adds a state with Delta u = 0 in
front. Delta u_k(s) = sum_j 0.5 (difference(c_jk, s_j) / SIGMA)^2 (dimensionless; periodic differences wrapped).

Bias (OPESexpanded::calculate): diff_k = -Delta u_k(s) + DeltaF_k / kT, V = -kT (diffMax + log(sum_k e^{diff_k -
diffMax} / N)); before the initialisation there is no bias (the table is all zeros).
Timeline (OPESexpanded::update): the first step is skipped (unless OBSERVATION_STEPS = 1); at every PACE step the CVs are
observed until OBSERVATION_STEPS observations, then init_fromObs (first observation's Delta u clamped at BARRIER / kT;
DeltaF_k = kT Delta u_k(x_0); then the running log-mean-exp over the other observations, line by line) and counter = 1;
that step does no update. Afterwards every PACE step: updateDeltaF(V(s) with the DeltaF before the update) - counter++,
arg = (V - rct)/kT - log(counter - 1), increment = kT log(1 + e^arg), DeltaF_k += increment - kT log(1 + e^{diff}),
diff = -Delta u_k + (V - rct + DeltaF_k)/kT - log(counter - 1), rct += increment + kT log1p(-1/counter) (the log1p
branches for positive arguments as PLUMED).
"""
from __future__ import annotations

import itertools
import math

from ._logs import HillsLog
from .metad import KB_PLUMED, PlumedGrid


def _round_half_away(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))   # std::round


def _softplus_terms(d: float) -> float:
    """log(1 + e^d) with PLUMED's overflow branch."""
    return d + math.log1p(math.exp(-d)) if d > 0 else math.log1p(math.exp(d))


class OPESExpandedMethod(HillsLog):
    """Sidecar method "opes_expanded" (sidecar.methods). One bias of kind "opes_expanded", one walker."""

    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "opes_expanded"]
        if len(bs) != 1:
            raise ValueError(f"method opes_expanded needs exactly one bias of kind 'opes_expanded', got "
                             f"{[b.name for b in bs]}")
        if int((options or {}).get("walkers", 1)) > 1:
            raise ValueError("method opes_expanded: one walker only in this version (docs/design_opes_expanded.md §6)")
        self.bias = b = bs[0]
        p = b.parameters
        byname = {c.name: c for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]
        self.ncv = len(b.cvs)
        self.periodic = [byname[cv].period > 0 for cv in b.cvs]
        # periodic CVs: PLUMED's domain [-pi, pi]; applyPeriodicity + Value::difference from the MetaD port
        self.dom = [PlumedGrid([-math.pi], [math.pi], [1], [True]) if per else None for per in self.periodic]
        self.kbt = KB_PLUMED * float(p["temperature"])
        self.sigma = float(p["sigma"])
        self.barrier = float(p["barrier"]) if p.get("barrier") is not None else math.inf
        self.obs_steps = int(p["observation_steps"])
        self.add_p0 = bool(p.get("add_p0", False))
        cmin, cmax = [float(x) for x in p["cv_min"]], [float(x) for x in p["cv_max"]]
        for j, cv in enumerate(b.cvs):
            if self.periodic[j] and (cmin[j] < -math.pi or cmax[j] > math.pi):
                raise ValueError(f"opes_expanded {b.name}: periodic CV {cv} needs cv_min / cv_max within [-pi, pi] "
                                 "(as PLUMED ECV_UMBRELLAS_LINE)")
        length = 0.0
        for j in range(self.ncv):
            length += math.pow(cmax[j] - cmin[j], 2)
        length = math.sqrt(length)
        n = 1 + _round_half_away(length / (self.sigma * float(p["spacing"])))
        cen = [[0.0] * n for _ in range(self.ncv)]
        full = 0
        for j in range(self.ncv):
            if n > 1:
                for k in range(n):
                    cen[j][k] = cmin[j] + k * (cmax[j] - cmin[j]) / (n - 1)
            else:
                cen[j][0] = (cmin[j] + cmax[j]) / 2.0
            if self.periodic[j] and cmin[j] == -math.pi and cmax[j] == math.pi:
                full += 1
        if full == self.ncv and n > 1:
            n -= 1
            cen = [c[:-1] for c in cen]
        self.centers = cen
        self.n_umb = n
        self.n_states = n + (1 if self.add_p0 else 0)
        self.gshape = [int(x) + 1 for x in p["grid_bin"]]
        self.gmin = [float(x) for x in p["grid_min"]]
        self.gmax = [float(x) for x in p["grid_max"]]
        self._reset()

    def _reset(self):
        self.deltaF = None       # None during the observation phase (PLUMED deltaF_size_ == 0)
        self.counter = 0
        self.rct = 0.0
        self.obs = []
        self.new_hills = []

    # ---- expansion
    def _bring(self, j, x):
        return self.dom[j].bring_back(0, x) if self.dom[j] is not None else float(x)

    def ecvs(self, s, clamp_barrier=False):
        """Delta u_k(s) for every state (ADD_P0 state first, 0), summed over the CVs (getExpansion)."""
        per_cv = []
        for j in range(self.ncv):
            row = [0.0] * self.n_states
            off = 1 if self.add_p0 else 0
            for k in range(off, self.n_states):
                c = self.centers[j][k - off]
                d = (float(self.dom[j].difference(0, c, s[j])) if self.dom[j] is not None else s[j] - c) / self.sigma
                v = 0.5 * math.pow(d, 2)
                if clamp_barrier:
                    v = min(self.barrier / self.kbt, v)
                row[k] = v
            per_cv.append(row)
        out = []
        for k in range(self.n_states):
            e = 0.0
            for j in range(self.ncv):
                e += per_cv[j][k]
            out.append(e)
        return out

    def bias_value(self, s) -> float:
        if self.deltaF is None:
            return 0.0
        s = [self._bring(j, x) for j, x in enumerate(s)]
        u = self.ecvs(s)
        diff = [-u[k] + self.deltaF[k] / self.kbt for k in range(self.n_states)]
        dmax = max(diff)
        tot = 0.0
        for d in diff:
            tot += math.exp(d - dmax)
        return -self.kbt * (dmax + math.log(tot / self.n_states))

    def _init_from_obs(self):
        u0 = self.ecvs(self.obs[0], clamp_barrier=True)
        self.deltaF = [0.0 + self.kbt * u0[k] for k in range(self.n_states)]
        for t in range(1, len(self.obs)):
            u = self.ecvs(self.obs[t])
            for k in range(self.n_states):
                d = -u[k] + self.deltaF[k] / self.kbt - math.log(t)
                if d > 0:
                    self.deltaF[k] -= self.kbt * (d + math.log1p(math.exp(-d)) + math.log1p(-1.0 / (1.0 + t)))
                else:
                    self.deltaF[k] -= self.kbt * (math.log1p(math.exp(d)) + math.log1p(-1.0 / (1.0 + t)))
        self.obs = []

    def _update_deltaF(self, bias, s):
        self.counter += 1
        arg = (bias - self.rct) / self.kbt - math.log(self.counter - 1.0)
        increment = self.kbt * _softplus_terms(arg)
        u = self.ecvs(s)
        for k in range(self.n_states):
            d = -u[k] + (bias - self.rct + self.deltaF[k]) / self.kbt - math.log(self.counter - 1.0)
            if d > 0:
                self.deltaF[k] += increment - self.kbt * (d + math.log1p(math.exp(-d)))
            else:
                self.deltaF[k] += increment - self.kbt * math.log1p(math.exp(d))
        self.rct += increment + self.kbt * math.log1p(-1.0 / self.counter)

    # ---- method interface
    def on_sample(self, sample: dict) -> None:
        if sample["initial"] and self.obs_steps != 1:     # isFirstStep_ (observation_steps 1: go on)
            return
        if not sample["update"]:                          # PLUMED acts only at step % PACE == 0
            return
        s = [self._bring(j, float(sample["cv"][i])) for j, i in enumerate(self.idx)]
        step, t = int(sample["step"]), float(sample["sim_time_ps"])
        if self.deltaF is None:
            self.obs.append(s)
            self.counter += 1
            if self.counter == self.obs_steps:
                self._init_from_obs()
                self.counter = 1
                self.new_hills.append({"step": step, "time_ps": t, "event": "init", "counter": self.counter,
                                       "rct": self.rct, "deltaF": list(self.deltaF)})
            return
        self._update_deltaF(self.bias_value(s), s)
        self.new_hills.append({"step": step, "time_ps": t, "event": "update", "counter": self.counter,
                               "rct": self.rct, "deltaF": list(self.deltaF)})

    def table(self) -> list:
        """V at the path B table nodes (first CV fastest; a periodic axis' last node = its first)."""
        axes = [[lo + i * (hi - lo) / (n - 1) for i in range(n)] for lo, hi, n in zip(self.gmin, self.gmax, self.gshape)]
        out = []
        for idx in itertools.product(*[range(len(a)) for a in reversed(axes)]):
            idx = tuple(reversed(idx))
            pt = [axes[k][0] if (self.periodic[k] and idx[k] == len(axes[k]) - 1) else axes[k][idx[k]]
                  for k in range(self.ncv)]
            out.append(self.bias_value(pt))
        return out

    def prepare(self, step: int) -> dict:
        return {self.bias.name: self.table()}

    def summary(self, target: dict) -> dict:
        return {"states": self.n_states, "initialised": self.deltaF is not None, "counter": self.counter,
                "table_points": len(target[self.bias.name])}

    def on_commit(self, msg: dict) -> None:
        pass

    def state(self) -> dict:
        return {"deltaF": self.deltaF, "counter": self.counter, "rct": self.rct, "obs": self.obs}

    def load(self, state: dict) -> None:
        self._reset()
        self.deltaF = None if state["deltaF"] is None else list(state["deltaF"])
        self.counter, self.rct = int(state["counter"]), float(state["rct"])
        self.obs = [list(x) for x in state["obs"]]
