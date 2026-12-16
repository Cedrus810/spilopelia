"""OPES_METAD on the Sidecar, PLUMED 2.10 semantics (src/opes/OPESmetad.cpp; design docs/design_opes.md, user
decisions P1-P4 2026-10-19; contract docs/physics_contract.md §5). numpy + math only (the Sidecar does not import torch).

Canonical state = the compressed kernel list (height, center, sigma) in PLUMED's order plus the counters (counter,
sum_weights, sum_weights2, Zed). The deposition weight exp(V/kT) is computed by summing the kernels directly, not on a
grid, exactly as PLUMED does; the grid is only the representation committed to the MD (path B table, decision P3).

What is ported (OPESmetad.cpp, line numbers of the 2.10.1 source):
  * constructor (:366-560): gamma = BARRIER/kT unless BIASFACTOR (> 1, or inf); prefactor 1 - 1/gamma (1 for inf);
    epsilon = exp(-BARRIER/prefactor/kT); kernel cutoff sqrt(2 BARRIER/prefactor/kT); COMPRESSION_THRESHOLD 1;
    sum_weights = epsilon^prefactor (NO_ZED: 1), sum_weights2 = its square; counter 1; Zed 1;
  * calculate (:944-978): V(s) = kT prefactor log(P(s)/Zed + epsilon), P = sum of kernels / KDEnorm, KDEnorm =
    sum_weights; the bias force on the CVs is PLUMED's -kT prefactor/(P/Zed + eps) * dP/ds / Zed, with dP/ds the sum of
    -dist/sigma * (shifted kernel value) (:1688), which is not exactly -dV/ds (design §1);
  * update (:981-1245), every update sample except the first one (isFirstStep_): log weight = V(s_b)/kT (the bias of
    this step, before the new kernel); counter += 1, sum_weights += w, sum_weights2 += w^2, neff = (1 + sw)^2 /
    (1 + sw2), KDEnorm = sum_weights; sigma = sigma0 * (neff (d + 2)/4)^(-1/(4 + d)) unless FIXED_SIGMA, then at least
    SIGMA_MIN; height = w * prod(sigma0/sigma); add the kernel with compression; Zed = mean over kernel centres of the
    unnormalised probability / KDEnorm, by a full double sum or by delta kernels (PLUMED's few_kernels switch);
  * addKernel / getMergeableKernel / mergeKernels (:1311-1456, :1681-1702): merge into the nearest kernel (distance in
    the taker's sigma) if closer than the threshold, conserving height, first and second moments; recursively merge the
    merged kernel (unless RECURSIVE_MERGE_OFF); periodic centres through Value::bringBackInPbc;
  * kernel (:1649-1679): h (exp(-|d/sigma|^2/2) - exp(-cutoff^2/2)), 0 beyond the cutoff.
Scalar sums run in PLUMED's order with math.exp (libm), so the history matches PLUMED up to rounding (the replay test,
tests/opes, compares against `plumed driver`). The grid values (the MD table) are evaluated vectorised with numpy.

Not supported (decision P1/P2): SIGMA=ADAPTIVE, NLIST, EXCLUDED_REGION, EXTRA_BIAS, CALC_WORK, EXPLORE. Several
walkers: on_round (WALKERS_MPI semantics, docs/design_multibias.md §3)
(no on_round). A CV value outside the grid stops the run (CVOutsideGridError), as for MetaD: the MD table cannot
represent it (contract §5, N1).
"""
from __future__ import annotations

import ctypes
import math
import os

import numpy as np

from ._logs import HillsLog
from .metad import KB_PLUMED, CVOutsideGridError, PlumedGrid

TABLE_CHUNK = 1 << 22   # grid nodes x kernels evaluated per numpy block (memory bound, ~100 MB of float64 temporaries)
TABLE_BLOCK = 128       # 2026-11-25: kernels per cached block of node sums (grid_values)

# 2026-11-27 (1126-03, user "如果c++快 那就c++"; docs/design_boundary_binary.md): the per-kernel loops (prob_and_derivatives,
# _mergeable, the Zed sums) run in libost_opes_host.so (backends/molink/ost_opes_host.cpp), bitwise the Python code
# below (same operations and order, libm exp). OM_ES_OPES_IMPL=python runs the Python loops (cross-checks). The library
# is looked up as the MOLINK modules are (OM_ES_MOLINK_MODULES, default <repo>/build/molink); missing -> error.
_LIB = {}
_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int)


OPES_GPU_KINDS = ("opes_metad", "opes_explore")


def opes_gpu_table_env() -> bool:
    """docs/design_opes_gpu_table.md D1: the OPES table is computed on the GPU unless OM_ES_OPES_TABLE=cpu (or the 0.8.21
    device fit is off, OM_ES_TABLE_FIT=host: the kernels feed the device fit)."""
    mode = os.environ.get("OM_ES_OPES_TABLE", "gpu")
    if mode not in ("gpu", "cpu"):
        raise ValueError(f"OM_ES_OPES_TABLE must be 'gpu' or 'cpu', got {mode!r}")
    return mode == "gpu" and os.environ.get("OM_ES_TABLE_FIT", "device") == "device"


def opes_gpu_table_on(config, bias) -> bool:
    """Sidecar side of design_opes_gpu_table.md: send the kernels instead of the node table when the MD runs the MOLINK
    leg (run.force_backend, as the api resolved it) and the bias is a 2D non-periodic OPES table (the MD side,
    PathBMolink, applies the same rule; a mismatch is refused there)."""
    run = dict((getattr(config, "extra", None) or {}).get("run", {}) or {})
    if not opes_gpu_table_env() or run.get("force_backend", "torch") != "molink" or bias.kind not in OPES_GPU_KINDS:
        return False
    period = {c.name: c.period for c in config.cvs}
    return len(bias.cvs) == 2 and not any(period[cv] > 0 for cv in bias.cvs)


def _opes_impl() -> str:
    mode = os.environ.get("OM_ES_OPES_IMPL", "c")
    if mode not in ("c", "python"):
        raise ValueError(f"OM_ES_OPES_IMPL must be 'c' or 'python', got {mode!r}")
    return mode


def _opes_lib():
    if "lib" not in _LIB:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
        d = os.environ.get("OM_ES_MOLINK_MODULES", os.path.join(root, "build", "molink"))
        path = os.path.join(d, "libost_opes_host.so")
        if not os.path.isfile(path):
            raise RuntimeError(f"{path} not found: run src/om_sampling/backends/molink/build.sh "
                               "(or OM_ES_OPES_IMPL=python)")
        lib = ctypes.CDLL(path)
        lib.ost_opes_prob.argtypes = [ctypes.c_int, ctypes.c_int, _D, _D, _I, _D, _D, ctypes.c_double, ctypes.c_double,
                                      _D, _D]
        lib.ost_opes_mergeable.argtypes = [ctypes.c_int, ctypes.c_int, _D, _D, ctypes.c_int, ctypes.c_double, _I, _D,
                                           _D]
        lib.ost_opes_zed.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _D, _D, ctypes.c_int, _I, _D, _D,
                                     ctypes.c_double, ctypes.c_double]
        lib.ost_opes_zed.restype = ctypes.c_double
        _LIB["lib"] = lib
    return _LIB["lib"]


def opes_constants(p: dict) -> dict:
    """PLUMED's derived constants from the bias parameters (spec.bias kind opes_metad), in PLUMED's operation order."""
    kbt = KB_PLUMED * float(p["temperature"])
    barrier = float(p["barrier"])
    bf = p.get("biasfactor")
    if bf == "inf":
        biasfactor, prefactor = math.inf, 1.0
    else:
        biasfactor = barrier / kbt if bf is None else float(bf)
        if not biasfactor > 1.0:
            raise ValueError(f"opes_metad: biasfactor {biasfactor!r} must be > 1 (barrier / kT when not given; "
                             "'inf' for a uniform target)")
        prefactor = 1 - 1. / biasfactor
    epsilon = float(p["epsilon"]) if p.get("epsilon") is not None else math.exp(-barrier / prefactor / kbt)
    if not epsilon > 0:
        raise ValueError("opes_metad: epsilon must be > 0 (is the barrier too high?)")
    cutoff = float(p["kernel_cutoff"]) if p.get("kernel_cutoff") is not None else math.sqrt(2. * barrier / prefactor / kbt)
    if not cutoff > 0:
        raise ValueError("opes_metad: kernel_cutoff must be > 0")
    thr = float(p.get("compression_threshold", 1.0))
    threshold2 = thr * thr
    if threshold2 != 0 and not (0 < threshold2 < cutoff * cutoff):
        raise ValueError("opes_metad: compression_threshold must be smaller than kernel_cutoff")
    return {"kbt": kbt, "biasfactor": biasfactor, "prefactor": prefactor, "epsilon": epsilon, "cutoff": cutoff,
            "cutoff2": cutoff * cutoff, "val_at_cutoff": math.exp(-0.5 * (cutoff * cutoff)), "threshold2": threshold2}


class OPESMethod(HillsLog):
    """Sidecar method "opes": one bias of kind "opes_metad"; several walkers share it through on_round (PLUMED
    WALKERS_MPI, docs/design_multibias.md §3; the single-walker decision P2 of 2026-10-19 was lifted by 1120-08).

    Deposition at every update sample that is not the initial one (PACE = segment_steps * update_stride, as MetaD).
    Target at an update boundary b: {bias name: V at the grid nodes} including the kernel of b; the MD commits it at
    b + 1 (D1, as MetaD).
    """

    def __init__(self, config, options: dict):
        bs = [b for b in config.biases if b.kind == "opes_metad"]
        if len(bs) != 1:
            raise ValueError(f"method opes needs exactly one bias of kind 'opes_metad', got {[b.name for b in bs]}")
        self.bias = b = bs[0]
        p = b.parameters
        period = {c.name: c.period for c in config.cvs}
        names = [c.name for c in config.cvs]
        self.idx = [names.index(cv) for cv in b.cvs]  # the sample carries every CV of the config
        # excluded_region (OPES flooding, 2026-12-16, TODOLIST 1215 H18): a sample inside this box (closed intervals on
        # any CVs of the config) is skipped entirely - no kernel, no counter / weight update (PLUMED OPES_METAD
        # EXCLUDED_REGION returns from update() before anything when its argument is nonzero; here the region is a box)
        ex = b.parameters.get("excluded_region") or ()
        bad = [e[0] for e in ex if e[0] not in names]
        if bad:
            raise ValueError(f"opes {b.name}: excluded_region CVs {bad} are not CVs of this config")
        self.excluded = [(names.index(e[0]), e[1], e[2]) for e in ex]
        self.d = len(b.cvs)
        self.periodic = [period[cv] > 0 for cv in b.cvs]
        c = opes_constants(p)
        self.kbt, self.biasfactor, self.prefactor = c["kbt"], c["biasfactor"], c["prefactor"]
        self.epsilon, self.cutoff2, self.val_at_cutoff = c["epsilon"], c["cutoff2"], c["val_at_cutoff"]
        self.threshold2 = c["threshold2"]
        self.sigma0 = [float(s) for s in p["sigma"]]
        self.sigma_min = [float(s) for s in p["sigma_min"]] if p.get("sigma_min") is not None else None
        self.fixed_sigma = bool(p.get("fixed_sigma", False))
        self.no_zed = bool(p.get("no_zed", False))
        self.recursive_merge = not bool(p.get("recursive_merge_off", False))
        self.calc_work = bool(p.get("calc_work", False))    # PLUMED CALC_WORK (TODOLIST 1215 H107)
        # extra_bias (PLUMED EXTRA_BIAS, TODOLIST 1215 H108): static biases of this config whose energy at the sample's
        # CVs enters the log-weight; spec kappa / at (a bias driven by update_schedule would need the MD's values)
        from ...spec.bias import STATIC_KINDS
        byname = {x.name: x for x in config.biases}
        self.extra = []
        for nm in p.get("extra_bias") or ():
            x = byname.get(nm)
            if x is None or x.kind not in STATIC_KINDS or x.update_schedule:
                raise ValueError(f"opes {b.name}: extra_bias {nm!r} must be a static bias of this config without "
                                 "update_schedule")
            self.extra.append(x)
        self._names, self._periods = names, period
        self._extra_e = {}       # (step, walker) -> extra bias energy of the samples being deposited
        # the grid: table geometry (PLUMED's GRID_* layout, as MetaD) and the PLUMED periodic difference of each CV
        # (a periodic CV needs the grid [-pi, pi], so the grid range is the CV's domain)
        self.grid_args = (list(p["grid_min"]), list(p["grid_max"]), [int(n) for n in p["grid_bin"]], self.periodic)
        self.grid = PlumedGrid(*self.grid_args)
        self.track_decisions = bool((options or {}).get("track_decisions", False))  # tests: merge-decision margins
        self._init_impl()
        self._gpu_table = opes_gpu_table_on(config, b)   # design_opes_gpu_table.md: send kernels, not the table
        self._reset()

    def _init_impl(self) -> None:
        """C++ loops (default) or Python ones (OM_ES_OPES_IMPL=python); the axes as the C++ code takes them."""
        self._c = _opes_impl() == "c"
        if self._c:
            self._lib = _opes_lib()
            self._ax_per = np.array([1 if p_ else 0 for p_ in self.periodic], dtype=np.intc)
            self._ax_inv = np.array([float(self.grid.inv_mmm[i]) for i in range(self.d)], dtype=np.float64)
            self._ax_mmm = np.array([float(self.grid.mmm[i]) for i in range(self.d)], dtype=np.float64)

    # ----------------------------------------------------------------------------------------------------- state
    def _reset(self) -> None:
        self.kernels = []        # [height, center (list), sigma (list)], PLUMED's kernels_ order
        self.counter = 1
        if self.no_zed:
            self.sum_weights, self.sum_weights2 = 1.0, 1.0
        else:
            self.sum_weights = self.epsilon ** self.prefactor   # PLUMED: start with w0 = exp(beta V0) to avoid NaNs
            self.sum_weights2 = self.sum_weights * self.sum_weights
        self.zed = 1.0
        self.work = {}           # calc_work: walker -> accumulated work; not in state(): PLUMED restarts it at 0
        self.kdenorm = self.sum_weights
        self.new_hills = []      # kernels deposited since the worker last collected them (KERNELS log)
        self.last = None         # diagnostics of the last deposition (bias, rct, zed, neff, nker, merges)
        self._table_cache = None  # grid_values: kernel arrays and per-block node sums of the last call
        self._K = np.zeros((0, 1 + 2 * self.d))   # 1126-03: self.kernels as rows [h, centre, sigma], kept in step

    def state(self) -> dict:
        # 2026-11-27 C3 (docs/design_boundary_binary.md): the kernels as one float64 array n x (1 + 2d) (rows
        # [h, centre, sigma], PLUMED order; a copy), so the molink runtime moves them as binary frames / npz instead of
        # JSON (a 50 ns PTP1B state: ~4 JSON round trips of 11,609 kernels per checkpoint). load() takes both forms.
        return {"kernels": np.array(self._K, dtype=np.float64), "counter": self.counter,
                "sum_weights": self.sum_weights, "sum_weights2": self.sum_weights2, "zed": self.zed}

    def load(self, state: dict) -> None:
        self._reset()
        ks = state["kernels"]
        flat = isinstance(ks, np.ndarray) or (len(ks) > 0 and not isinstance(ks[0][1], (list, tuple)))
        if flat:   # C3 form: rows [h, centre, sigma] (an array, or its JSON list of flat rows); the same doubles
            d = self.d
            rows = np.asarray(ks, dtype=np.float64).reshape(-1, 1 + 2 * d).tolist()
            self.kernels = [[r[0], r[1:1 + d], r[1 + d:]] for r in rows]
        else:
            self.kernels = [[float(h), [float(x) for x in c], [float(s) for s in sg]] for h, c, sg in ks]
        self.counter = int(state["counter"])
        self.sum_weights, self.sum_weights2 = float(state["sum_weights"]), float(state["sum_weights2"])
        self.zed = float(state["zed"])
        self.kdenorm = self.sum_weights
        self._K = np.array([self._row(k) for k in self.kernels], dtype=np.float64).reshape(len(self.kernels), 1 + 2 * self.d)

    # ------------------------------------------------------------------------------------------- PLUMED helpers
    def _diff(self, i: int, a: float, b: float) -> float:
        """Value::difference(a, b) = b - a, wrapped (Tools::pbc, round-toward-zero branch) for periodic CVs."""
        if not self.periodic[i]:
            return b - a
        s = (b - a) * float(self.grid.inv_mmm[i])
        y = s + 100.0
        s = y - int(y + 0.5) if y >= 0 else y - int(y - 0.5)
        return s * float(self.grid.mmm[i])

    def _bring_back(self, i: int, x: float) -> float:
        """Value::bringBackInPbc: min + (max-min)/2 + difference(min + (max-min)/2, x) (used by mergeKernels)."""
        mid = float(self.grid.min[i]) + float(self.grid.mmm[i]) / 2.
        return mid + self._diff(i, mid, x)

    @staticmethod
    def _row(k) -> list:
        return [k[0], *k[1], *k[2]]

    def _ptrs(self):
        return self._ax_per.ctypes.data_as(_I), self._ax_inv.ctypes.data_as(_D), self._ax_mmm.ctypes.data_as(_D)

    def _zed_sum(self, old_kdenorm: float, old_nker: int) -> float:
        """sum_uprob of the Zed update after a deposition (PLUMED's few_kernels test, NumParallel_ = 1): the full
        double sum for few kernels, else the incremental one from self.delta."""
        ks, ds = len(self.kernels), len(self.delta)
        few = ks * ks < (3 * ks * ds + 2 * ds * ds * 1 + 100)
        if self._c:
            Dl = np.array([self._row(k) for k in self.delta], dtype=np.float64).reshape(ds, 1 + 2 * self.d)
            K = np.ascontiguousarray(self._K)
            s = self._lib.ost_opes_zed(ks, ds, self.d, K.ctypes.data_as(_D), Dl.ctypes.data_as(_D), 1 if few else 0,
                                       *self._ptrs(), self.cutoff2, self.val_at_cutoff)
            return s if few else self.zed * old_kdenorm * old_nker + s
        if few:
            sum_uprob = 0.0
            for k in range(ks):
                ck = self.kernels[k][1]
                for kk in range(ks):
                    sum_uprob += self._kernel(self.kernels[kk], ck)
            return sum_uprob
        delta_sum_uprob = 0.0
        for k in range(ks):
            for dk in self.delta:
                sign = -1 if dk[0] < 0 else 1
                delta_sum_uprob += self._kernel(dk, self.kernels[k][1]) + sign * self._kernel(self.kernels[k], dk[1])
        for dk in self.delta:
            sign = -1 if dk[0] < 0 else 1
            for ddk in self.delta:
                delta_sum_uprob -= sign * self._kernel(ddk, dk[1])
        return self.zed * old_kdenorm * old_nker + delta_sum_uprob

    def _kernel(self, k, x) -> float:
        """evaluateKernel(G, x) without derivatives."""
        h, c, s = k
        norm2 = 0.0
        for i in range(self.d):
            di = self._diff(i, c[i], x[i]) / s[i]
            norm2 += di * di
            if norm2 >= self.cutoff2:
                return 0.0
        return h * (math.exp(-0.5 * norm2) - self.val_at_cutoff)

    def prob_and_derivatives(self, x):
        """getProbAndDerivatives (no NLIST, one thread): (P(x), dP/dx), both normalised by KDEnorm."""
        if self._c:
            pr, dr = np.zeros(1), np.zeros(self.d)
            K = np.ascontiguousarray(self._K)
            xa = np.array([float(v) for v in x], dtype=np.float64)
            self._lib.ost_opes_prob(len(K), self.d, K.ctypes.data_as(_D), xa.ctypes.data_as(_D), *self._ptrs(),
                                    self.cutoff2, self.val_at_cutoff, pr.ctypes.data_as(_D), dr.ctypes.data_as(_D))
            prob = float(pr[0]) / self.kdenorm
            return prob, [float(g) / self.kdenorm for g in dr]
        prob, der = 0.0, [0.0] * self.d
        dist = [0.0] * self.d
        for h, c, s in self.kernels:
            norm2, out = 0.0, False
            for i in range(self.d):
                dist[i] = self._diff(i, c[i], x[i]) / s[i]
                norm2 += dist[i] * dist[i]
                if norm2 >= self.cutoff2:
                    out = True
                    break
            if out:
                continue
            val = h * (math.exp(-0.5 * norm2) - self.val_at_cutoff)
            for i in range(self.d):
                der[i] -= dist[i] / s[i] * val
            prob += val
        prob /= self.kdenorm
        return prob, [g / self.kdenorm for g in der]

    def bias_and_derivatives(self, x):
        """calculate(): V(x) and PLUMED's dV/dx (= -output force) from the direct kernel sum."""
        prob, dp = self.prob_and_derivatives(x)
        q = prob / self.zed + self.epsilon
        v = self.kbt * self.prefactor * math.log(q)
        return v, [self.kbt * self.prefactor / q * g / self.zed for g in dp]

    def _mergeable(self, giver_center, giver_k: int) -> int:
        """getMergeableKernel: index of the nearest kernel (distance in its own sigma) closer than the threshold, or
        len(kernels). Ties keep the lowest index (strict <), as PLUMED with one thread."""
        if self._c and not self.track_decisions:
            K = np.ascontiguousarray(self._K)
            g = np.array([float(v) for v in giver_center], dtype=np.float64)
            return int(self._lib.ost_opes_mergeable(len(K), self.d, K.ctypes.data_as(_D), g.ctypes.data_as(_D),
                                                    int(giver_k), self.threshold2, *self._ptrs()))
        min_k, min_norm2 = len(self.kernels), self.threshold2
        for k, (h, c, s) in enumerate(self.kernels):
            if k == giver_k:
                continue
            norm2 = 0.0
            for i in range(self.d):
                di = self._diff(i, giver_center[i], c[i]) / s[i]
                norm2 += di * di
                if norm2 >= min_norm2:
                    break
            if norm2 < min_norm2:
                min_norm2, min_k = norm2, k
        if self.track_decisions:
            self._margins.append(self._decision_margin(giver_center, giver_k))
        return min_k

    def _decision_margin(self, giver_center, giver_k: int) -> float:
        """How far this merge decision is from flipping, relative to threshold^2: the smallest of |norm2 - threshold^2|
        over all candidates and the gap between the two nearest candidates below the threshold (diagnostics only)."""
        n2 = []
        for k, (h, c, s) in enumerate(self.kernels):
            if k != giver_k:
                n2.append(sum((self._diff(i, giver_center[i], c[i]) / s[i]) ** 2 for i in range(self.d)))
        if not n2:
            return math.inf
        m = min(abs(v - self.threshold2) for v in n2)
        below = sorted(v for v in n2 if v < self.threshold2)
        if len(below) > 1:
            m = min(m, below[1] - below[0])
        return m / self.threshold2

    def _merge(self, k1, k2) -> None:
        """mergeKernels(k1, k2): merge k2 into k1 (in place)."""
        h = k1[0] + k2[0]
        for i in range(self.d):
            if self.periodic[i]:
                k1[1][i] = k2[1][i] + self._diff(i, k2[1][i], k1[1][i])  # fix PBC
            c_i = (k1[0] * k1[1][i] + k2[0] * k2[1][i]) / h
            ss_k1 = k1[0] * (k1[2][i] * k1[2][i] + k1[1][i] * k1[1][i])
            ss_k2 = k2[0] * (k2[2][i] * k2[2][i] + k2[1][i] * k2[1][i])
            ss_i = (ss_k1 + ss_k2) / h - c_i * c_i
            k1[1][i] = self._bring_back(i, c_i) if self.periodic[i] else c_i
            k1[2][i] = math.sqrt(ss_i)
        k1[0] = h

    def _add_kernel(self, height, center, sigma) -> list:
        """addKernel with compression; returns the merge decisions [(giver, taker), ...] ('new' = the new kernel)."""
        merges = []
        if self.threshold2 != 0:
            taker = self._mergeable(center, len(self.kernels))
            if taker < len(self.kernels):
                kt = self.kernels[taker]
                self.delta.append([-kt[0], list(kt[1]), list(kt[2])])
                self._merge(kt, [height, list(center), list(sigma)])
                self._K[taker] = self._row(kt)
                self.delta.append([kt[0], list(kt[1]), list(kt[2])])
                merges.append(("new", taker))
                if self.recursive_merge:
                    giver = taker
                    taker = self._mergeable(self.kernels[giver][1], giver)
                    while taker < len(self.kernels):
                        self.delta.pop()
                        kt = self.kernels[taker]
                        self.delta.append([-kt[0], list(kt[1]), list(kt[2])])
                        merges.append((giver, taker))
                        if taker > giver:  # PLUMED keeps the lower index (saves time when erasing)
                            taker, giver = giver, taker
                        self._merge(self.kernels[taker], self.kernels[giver])
                        kt = self.kernels[taker]
                        self._K[taker] = self._row(kt)
                        self.delta.append([kt[0], list(kt[1]), list(kt[2])])
                        del self.kernels[giver]
                        self._K = np.delete(self._K, giver, axis=0)
                        giver = taker
                        taker = self._mergeable(self.kernels[giver][1], giver)
                return merges
        self.kernels.append([height, list(center), list(sigma)])
        self._K = np.vstack([self._K, [self._row(self.kernels[-1])]])
        self.delta.append([height, list(center), list(sigma)])
        return merges

    # ------------------------------------------------------------------------------------------ method interface
    def on_sample(self, sample: dict) -> None:
        """One walker (or async multi-walker: each walker's kernel as its sample arrives)."""
        self.on_round([sample], rescale=False)

    def on_round(self, samples, rescale: bool = False) -> None:
        """One deposition round (PLUMED OPES_METAD with WALKERS_MPI, OPESmetad.cpp:1007-1235; docs/design_multibias.md
        §3): every walker's log-weight is its V(s_w) under the bias before the round; sum_weights / sum_weights2 grow
        by the sum over walkers and counter by the number of walkers, so neff and the rescaled sigma are common; the
        kernels are added in the order given (walker order) with compression, and Zed is updated once after the round.
        One sample = the single-walker update (same operations in the same order). rescale is MetaD's height round
        trip; OPES has none (the flag is accepted for the MultiWorker interface)."""
        dep = [s for s in samples if s["update"] and not s["initial"]]
        excluded = getattr(self, "excluded", ())     # opes_explore has its own __init__ and no excluded_region
        if excluded:
            dep = [s for s in dep if not all(lo <= float(s["cv"][i]) <= hi for i, lo, hi in excluded)]
        if not dep:
            return
        recs = []
        extra = getattr(self, "extra", ())
        if extra:
            from ...bias.reference import energy
            self._extra_e = {(int(s["step"]), int(s.get("walker_id", 0))):
                             energy(extra, dict(zip(self._names, (float(v) for v in s["cv"]))), self._periods)
                             for s in dep}
        for s in dep:
            x = [self.grid.bring_back(k, float(s["cv"][i])) for k, i in enumerate(self.idx)]
            self.grid.cell(x)  # outside the grid: the MD table cannot hold this region (contract §5, N1)
            recs.append((int(s["step"]), float(s["sim_time_ps"]), x, int(s.get("walker_id", 0))))
        if len(recs) == 1:
            self._deposit(*recs[0])   # subclasses (opes_explore) override the single deposition
        else:
            self._deposit_round(recs)

    def _deposit(self, step: int, time_ps: float, center, walker: int = 0) -> None:
        self._deposit_round([(step, time_ps, center, walker)])

    def _deposit_round(self, recs) -> None:
        # calculate() of this step on every walker, all before the update
        biases = [self.bias_and_derivatives(center)[0] for _, _, center, _ in recs]
        old_kdenorm, old_nker = self.kdenorm, len(self.kernels)
        self.delta, self._margins = [], []
        ex = getattr(self, "_extra_e", None) or {}       # PLUMED: log_weight += extra bias / kT (OPESmetad.cpp)
        log_weights = [(bias + ex.get((st, w), 0.0)) / self.kbt for bias, (st, _, _, w) in zip(biases, recs)]
        heights = [math.exp(lw) for lw in log_weights]
        sum_heights, sum_heights2 = heights[0], heights[0] * heights[0]
        for h in heights[1:]:   # multi_sim_comm.Sum
            sum_heights += h
            sum_heights2 += h * h
        self.counter += len(recs)
        self.sum_weights += sum_heights
        self.sum_weights2 += sum_heights2
        neff = math.pow(1 + self.sum_weights, 2) / (1 + self.sum_weights2)
        self.kdenorm = self.sum_weights
        sigma = list(self.sigma0)
        if not self.fixed_sigma:
            s_rescaling = math.pow(neff * (self.d + 2.) / 4., -1. / (4 + self.d))
            sigma = [s * s_rescaling for s in sigma]
            if self.sigma_min is not None:
                sigma = [max(s, m) for s, m in zip(sigma, self.sigma_min)]
        for w in range(len(recs)):
            for i in range(self.d):
                heights[w] *= (self.sigma0[i] / sigma[i])
        merges, nkers = [], []
        for (_, _, center, _), height in zip(recs, heights):
            merges += self._add_kernel(height, center, sigma)
            nkers.append(len(self.kernels))
        if not self.no_zed:
            self.zed = self._zed_sum(old_kdenorm, old_nker) / self.kdenorm / len(self.kernels)
        if self.calc_work:      # PLUMED OPESmetad.cpp: work += V_new(s) - V_old(s) at the deposition point
            for (_, _, center, walker), old in zip(recs, biases):
                self.work[walker] = self.work.get(walker, 0.0) + self.bias_and_derivatives(center)[0] - old
        step = recs[0][0]
        self.last = {"step": step, "bias": biases[0] if len(biases) == 1 else biases,
                     "rct": self.kbt * math.log(self.sum_weights / self.counter),
                     "zed": self.zed, "neff": neff, "nker": len(self.kernels), "merges": merges,
                     "decision_margin": min(self._margins, default=None)}
        if self.calc_work:
            self.last["work"] = self.work.get(recs[0][3], 0.0)
        for (st, time_ps, center, walker), height, lw, nk in zip(recs, heights, log_weights, nkers):
            self.new_hills.append({"step": st, "time_ps": time_ps, "center": list(center), "sigma": sigma,
                                   "height": height, "logweight": lw, "walker": walker, "nker": nk,
                                   "zed": self.zed})
        self.delta = []

    def grid_values(self) -> np.ndarray:
        """V at every grid node in PLUMED's column-major layout.

        Each kernel is evaluated only on the nodes of its cutoff box (_kernel_sums). 2026-11-25 (user "修一修"; the
        table rebuild of a 50 ns PTP1B pilot took ~80 ms per update at 2,390 kernels, on the MD's critical path in
        strict mode; experiments/2026-11-25_ptp1b_job_async/RESULTS.md): the kernels are cut into blocks of
        TABLE_BLOCK by index; each block's node sums run in kernel order and are cached; the table sums the blocks in
        order. A call recomputes only the blocks whose kernels changed since the previous call (a merge changes one
        kernel in place, a recursive merge deletes one and shifts the rest, a new kernel is appended), so
        the result is the same deterministic function of the kernel list as a rebuild from scratch (an exact resume
        rebuilds it bit for bit). Up to 2026-11-24 the per-node sum ran over all kernels in one sequence: the values
        differ from those at the rounding level (another grouping of the same positive terms)."""
        g = self.grid
        size = int(np.prod(g.nbin))
        n = len(self.kernels)
        # 2026-11-27 (1126-03, user "开干"): one flat list -> one array (the same doubles)
        d = self.d
        flat = np.array([x for k in self.kernels for x in (k[0], *k[1], *k[2])], dtype=np.float64).reshape(n, 1 + 2 * d)
        H, C, S = flat[:, 0].copy(), flat[:, 1:1 + d].copy(), flat[:, 1 + d:].copy()
        cache, B = self._table_cache, TABLE_BLOCK
        same = np.zeros(n, dtype=bool)        # kernel j identical (height, centre, sigma) to the cached kernel j
        old_n = 0
        if cache is not None:
            old_n = len(cache["H"])
            m = min(n, old_n)
            same[:m] = (H[:m] == cache["H"][:m]) & (C[:m] == cache["C"][:m]).all(axis=1) \
                & (S[:m] == cache["S"][:m]).all(axis=1)
        sums = []
        for b in range((n + B - 1) // B):
            lo, hi = b * B, min(n, (b + 1) * B)
            # reuse a block only if it holds exactly the same kernels as before (same extent, every row unchanged); a
            # merge changes one block, a deletion shifts every later one, a new kernel changes the last one
            if cache is not None and hi <= old_n and (hi == (b + 1) * B or old_n == n) and same[lo:hi].all():
                sums.append(cache["sums"][b])
            else:
                sums.append(self._support(self._kernel_sums(H[lo:hi], C[lo:hi], S[lo:hi], size)))
        self._table_cache = {"H": H, "C": C, "S": S, "sums": sums}
        # 2026-11-27 (1126-03): each block adds only its support box. A block sum is +0.0 outside the cutoff boxes of
        # its kernels and x + (+0.0) == x for every x >= +0 (the running sums are sums of non-negative terms from +0.0),
        # so skipping those additions leaves every node's additions, and their order, as in the former
        # "p = 0; p += blk for every block": bitwise the same table (the full re-add of 91 blocks was ~60% of
        # grid_values at 11,609 kernels; experiments/2026-11-27_boundary_perf/RESULTS.md).
        p = np.zeros(tuple(reversed(g.nbin)))
        for blk in sums:
            if blk is not None:
                p[blk[0]] += blk[1]
        p = p.reshape(size)
        prob = p / self.kdenorm
        return self.kbt * self.prefactor * np.log(prob / self.zed + self.epsilon)

    def _support(self, blk: np.ndarray):
        """A block's node sums as (bounding box of its non-zero nodes in the C-order view [..., i1, i0], the values in
        that box), or None if all are zero (1126-03)."""
        a = blk.reshape(tuple(reversed(self.grid.nbin)))
        nz = a != 0.0
        if not nz.any():
            return None
        box = []
        for ax in range(a.ndim):
            idx = np.flatnonzero(nz.any(axis=tuple(i for i in range(a.ndim) if i != ax)))
            box.append(slice(int(idx[0]), int(idx[-1]) + 1))
        box = tuple(box)
        return box, a[box].copy()

    def _kernel_sums(self, H, C, S, size: int) -> np.ndarray:
        """Node sums of the given kernels, in kernel order (np.bincount, sequential). Each kernel is evaluated only on
        the nodes of its cutoff box: per axis the nodes within ceil(cutoff * max sigma_i / dx_i) of the kernel's cell
        (wrapped on periodic axes, the whole axis when the box would wrap onto itself), which holds every node with
        |d_i / sigma_i| < cutoff and so every node where the kernel is non-zero (the other box nodes add +0.0 to a
        non-negative sum: no effect). Cost O(kernels x box) instead of O(nodes x kernels) (2026-11-02,
        experiments/2026-11-02_perf_sidecar)."""
        g = self.grid
        p = np.zeros(size)
        if len(H):
            cutoff = math.sqrt(self.cutoff2)
            offs = []    # per axis: node offsets of the box, or None for the whole axis
            for i in range(self.d):
                nn = int(math.ceil(cutoff * float(S[:, i].max()) / float(g.dx[i])))
                offs.append(None if 2 * nn + 1 >= g.nbin[i] else np.arange(-nn, nn + 1))
            lengths = [g.nbin[i] if o is None else len(o) for i, o in enumerate(offs)]
            box = math.prod(lengths)
            step = max(1, TABLE_CHUNK // box)
            for a in range(0, len(H), step):
                h, c, s = H[a:a + step], C[a:a + step], S[a:a + step]
                k = len(h)
                # Axis 0 is fastest. Broadcast each axis over the box without materializing tiled axis arrays.
                shape = (k, *reversed(lengths))
                flat = np.zeros(shape, dtype=np.int64)
                valid = np.ones(shape, dtype=bool)
                norm2 = np.zeros(shape)
                stride = 1
                for i, length in enumerate(lengths):
                    n = g.nbin[i]
                    if offs[i] is None:
                        idx = np.broadcast_to(np.arange(n), (k, n))
                    else:
                        cell = np.floor((c[:, i] - g.min[i]) / g.dx[i]).astype(np.int64)
                        idx = cell[:, None] + offs[i][None, :]
                    if g.periodic[i]:
                        ok = np.ones(idx.shape, dtype=bool)
                        idx = idx % n
                    else:
                        ok = (idx >= 0) & (idx < n)
                        idx = np.where(ok, idx, 0)
                    axis_shape = (k,) + (1,) * (self.d - 1 - i) + (length,) + (1,) * i
                    di = g.difference(i, c[:, i, None], g.axes[i][idx]) / s[:, i, None]
                    norm2 += (di * di).reshape(axis_shape)
                    flat += (idx * stride).reshape(axis_shape)
                    valid &= ok.reshape(axis_shape)
                    stride *= n
                val = h.reshape((k,) + (1,) * self.d) * (np.exp(-0.5 * norm2) - self.val_at_cutoff)
                val = np.where(valid & (norm2 < self.cutoff2), val, 0.0)
                p += np.bincount(flat.ravel(), weights=val.ravel(), minlength=size)
        return p

    def prepare(self, step: int) -> dict:
        if self._gpu_table:   # design_opes_gpu_table.md B1: the MD's module computes the table from these
            return {self.bias.name: {"kernels": np.array(self._K, dtype=np.float64), "zed": float(self.zed),
                                     "kdenorm": float(self.kdenorm)}}
        g = self.grid
        g.value = self.grid_values()
        return {self.bias.name: g.table_values()}

    def summary(self, target: dict) -> dict:
        t = target[self.bias.name]
        return {"kernels": len(self.kernels), "deposited": self.counter - 1, "zed": self.zed,
                "rct": self.kbt * math.log(self.sum_weights / self.counter),
                "neff": math.pow(1 + self.sum_weights, 2) / (1 + self.sum_weights2),
                "table_points": None if isinstance(t, dict) else len(t), "gpu_table": isinstance(t, dict),
                **({"work": {str(w): v for w, v in sorted(self.work.items())}} if self.calc_work else {})}

    def on_commit(self, msg: dict) -> None:
        pass


__all__ = ["OPESMethod", "opes_constants", "CVOutsideGridError"]
