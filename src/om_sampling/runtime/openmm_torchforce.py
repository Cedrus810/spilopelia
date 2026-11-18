"""OpenMM TorchForce runtime.
  path A (v0.3 §4.1): one TorchForce = all CVs + all static / scheduled biases (PathABias);
  path B (v0.3 §4.2): MetaD = CustomCVForce over one TorchForce per CV + a table (PathBMetaD), whose grid comes
          from the Sidecar's hills (method "metad") or OPES kernels (method "opes") and is committed with
          updateParametersInContext.

  bias = PathABias(cvs, biases, system, topology)   # resolves atoms, builds + scripts the module, adds the TorchForce
  runner = SegmentRunner(context, bias, segment_steps=500, outdir="out/")
  runner.run(total_steps)                           # resumable: same call continues from the last checkpoint

  metad = PathBMetaD(bias, metad_spec, system)      # MetaD / OPES: also needs SidecarRunner(..., metad=metad), method
                                                    # metad / opes

Facts this relies on (measured, see experiments/):
  * TorchForce passes global parameters positionally after (positions[, boxvectors]), each as a shape-(1,) tensor in the
    positions dtype (float32 mixed, float64 double) -> the forward signature is generated per parameter count
    (experiments/2026-10-15_phase1/probe_codegen.py).
  * CUDA wraps whole molecules back into the box, so cross-molecule CVs need minimum image (smoke 4); pbc is on by
    default for every CV of a periodic System.
  * Context.setParameter between step() calls governs every step after the call, also with CUDA Graphs (path A test C):
    the parameter version committed at boundary b governs steps (b, b + n].
  * Repeating setPositions with identical coordinates changes a DeterministicForces trajectory, so restart goes through
    Context.createCheckpoint / loadCheckpoint (path A side finding; restart test in tests/restart).
"""
from __future__ import annotations

import json
import linecache
import math
import os
import threading
import time

import numpy as np
import openmm as mm
import openmm.unit as u
import torch
from openmmtorch import TorchForce

from ..backends.torch import BiasModel, BiasSet, CVSet
from ..cv.selection import resolve
from ..sidecar.methods.metad import KB_PLUMED, CVOutsideGridError, PlumedGrid
from ..sidecar.process import SidecarProcess
from ..spec.bias import STATIC_KINDS, TABLE_KINDS
from ..spec.config import Config, dump_config
from ..transport import protocol as P
from ..transport.zmq import default_endpoint
from .sidecar_client import SidecarClient, SidecarError, SidecarStateConflict
from .sidecar_client import _alive as _pid_alive
from .trajectory import DCDTrajectory

# diagnostics (S1 cost ledger, 2026-11-02): with OM_ES_TIMING set, SidecarRunner writes one line per waited RESULT to
# <outdir>/md_timing.jsonl (time.monotonic(), comparable with the Sidecar's timing.jsonl on the same host); off by default
TIMING = bool(os.environ.get("OM_ES_TIMING"))

_WRAPPERS: dict = {}


def _wrapper_class(n_params: int, pbc: bool):
    """TorchScript needs an explicit forward signature: (positions[, boxvectors], p0, ..., p{n-1})."""
    key = (n_params, pbc)
    if key in _WRAPPERS:
        return _WRAPPERS[key]
    name = f"TorchForceWrapper_{n_params}_{int(pbc)}"
    box_arg = ", boxvectors: torch.Tensor" if pbc else ""
    args = "".join(f", p{i}: torch.Tensor" for i in range(n_params))
    box = "boxvectors" if pbc else "torch.zeros((3, 3), dtype=positions.dtype, device=positions.device)"
    if n_params:
        params = f"torch.cat([{', '.join(f'p{i}.reshape(1)' for i in range(n_params))}]).to(positions.dtype)"
    else:
        params = "torch.zeros((0,), dtype=positions.dtype, device=positions.device)"
    src = (f"class {name}(torch.nn.Module):\n"
           f"    def __init__(self, model):\n"
           f"        super().__init__()\n"
           f"        self.model = model\n\n"
           f"    def forward(self, positions: torch.Tensor{box_arg}{args}) -> torch.Tensor:\n"
           f"        return self.model(positions, {box}, {params})\n")
    filename = f"<om_sampling generated {name}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)  # TorchScript reads source via inspect
    ns = {"torch": torch, "__name__": "om_sampling.runtime.generated"}
    exec(compile(src, filename, "exec"), ns)
    _WRAPPERS[key] = ns[name]
    return ns[name]


class PathABias:
    """Builds the path A TorchForce for a set of CVs and the static biases (harmonic / walls) and adds it to `system`.
    Biases of other kinds (metad) are ignored here (path B: PathBMetaD). Without static biases no force is added; the
    object still provides the §5.5 CV readout.

    Attributes: force (TorchForce or None), cvs (resolved CVSpecs), biases (static), param_names (global parameters,
    forward order), use_pbc, masses, readout (scripted float64 CVSet for §5.5 CV readout).
    """

    def __init__(self, cvs, biases, system: mm.System, topology=None, *, cuda_graphs: bool = True,
                 force_group: int | None = None, readout_device: str | None = None, add_to_system: bool = True):
        self.cvs = resolve(cvs, topology, system.getNumParticles())
        self.biases = [b for b in biases if b.kind in STATIC_KINDS]
        names = {c.name for c in self.cvs}
        for b in self.biases:
            if set(b.cvs) - names:
                raise ValueError(f"bias {b.name}: unknown CVs {sorted(set(b.cvs) - names)}")
        self.use_pbc = bool(system.usesPeriodicBoundaryConditions())
        masses = [system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())]
        self.masses = masses
        self.initial_parameters = {g: v for b in self.biases for g, v in b.global_parameters().items()}
        self.module = self.force = self.force_index = None
        self.param_names = []
        if self.biases:  # no static bias (e.g. MetaD only): no path A force, readout only
            biasset = BiasSet(self.biases, self.cvs)
            self.param_names = list(biasset.param_names)
            model = BiasModel(CVSet(self.cvs, masses, self.use_pbc), biasset)
            self.module = torch.jit.script(_wrapper_class(len(self.param_names), self.use_pbc)(model))
            self.force = TorchForce(self.module)
            self.force.setUsesPeriodicBoundaryConditions(self.use_pbc)
            for g in self.param_names:
                self.force.addGlobalParameter(g, self.initial_parameters[g])
            if cuda_graphs:
                self.force.setProperty("useCUDAGraphs", "true")
            if force_group is not None:
                self.force.setForceGroup(force_group)
            if add_to_system:
                self.force_index = system.addForce(self.force)
        if readout_device is None:
            readout_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.readout_device = torch.device(readout_device)
        self.readout = torch.jit.script(CVSet(self.cvs, masses, self.use_pbc)).to(self.readout_device)
        self.cv_names = [c.name for c in self.cvs]

    @classmethod
    def from_config(cls, config: Config, system, topology=None, **kw):
        return cls(config.cvs, config.biases, system, topology, **kw)

    # ---- CV readout at segment boundaries (v0.3 §5.5, path A): positions from the Context, same CV graph, float64
    def evaluate_cvs(self, positions_nm: np.ndarray, box_nm: np.ndarray | None) -> np.ndarray:
        x = torch.as_tensor(np.asarray(positions_nm, dtype=np.float64), device=self.readout_device)
        b = torch.zeros((3, 3), dtype=torch.float64, device=self.readout_device) if box_nm is None else \
            torch.as_tensor(np.asarray(box_nm, dtype=np.float64), device=self.readout_device)
        with torch.no_grad():
            return self.readout(x, b).cpu().numpy()

    def cv_values(self, context: mm.Context) -> np.ndarray:
        return self.cv_values_from_state(context.getState(getPositions=True))

    def cv_values_from_state(self, st: mm.State) -> np.ndarray:
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if self.use_pbc else None
        return self.evaluate_cvs(st.getPositions(asNumpy=True).value_in_unit(u.nanometer), box)

    def metric_from_state(self, st: mm.State) -> np.ndarray:
        """CV metric tensor M_ab = sum_k (1/m_k) dtheta_a/dx_k . dtheta_b/dx_k at the State's positions (float64 CVSet
        graph, autograd; restrained string, docs/design_string.md S3). Particles of mass 0 (fixed) do not contribute."""
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if self.use_pbc else None
        x = torch.as_tensor(np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer), dtype=np.float64),
                            device=self.readout_device).clone().requires_grad_(True)
        b = torch.zeros((3, 3), dtype=torch.float64, device=self.readout_device) if box is None else \
            torch.as_tensor(np.asarray(box, dtype=np.float64), device=self.readout_device)
        s = self.readout(x, b)
        rows = [torch.autograd.grad(s[a], x, retain_graph=a < len(s) - 1)[0].reshape(-1) for a in range(len(s))]
        jac = torch.stack(rows).detach().cpu().numpy()                     # (d, 3N)
        m = np.asarray(self.masses, dtype=np.float64)
        inv = np.where(m > 0, 1.0 / np.where(m > 0, m, 1.0), 0.0).repeat(3)
        return (jac * inv[None, :]) @ jac.T

    # ---- global parameters
    def parameters(self, context: mm.Context) -> dict:
        return {g: context.getParameter(g) for g in self.param_names}

    def set_parameters(self, context: mm.Context, values: dict) -> None:
        bad = set(values) - set(self.param_names)
        if bad:
            raise KeyError(f"unknown global parameters {sorted(bad)}; known: {self.param_names}")
        for g, v in values.items():
            context.setParameter(g, float(v))

    def scheduled_values(self, step: int) -> dict:
        out = {}
        for b in self.biases:
            out.update(b.scheduled_values(step))
        return out


class _OneCV(torch.nn.Module):
    """TorchForce module whose energy is one CV value (path B: a CustomCVForce collective variable)."""

    def __init__(self, cvset: CVSet, index: int):
        super().__init__()
        self.cvset = cvset
        self.index = index

    def forward(self, positions: torch.Tensor, box: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return self.cvset(positions, box)[self.index]


def _cv_torchforce(pa: PathABias, byname: dict, cv: str, cuda_graphs: bool) -> TorchForce:
    """A TorchForce whose energy is the value of CV `cv` (a CustomCVForce collective variable, path B)."""
    spec_cv = byname[cv]
    subset = [byname[a] for a in spec_cv.parameters["args"]] + [spec_cv] if spec_cv.kind == "combine" else [spec_cv]
    mod = _OneCV(CVSet(subset, pa.masses, pa.use_pbc), len(subset) - 1)
    f = TorchForce(torch.jit.script(_wrapper_class(0, pa.use_pbc)(mod)))
    f.setUsesPeriodicBoundaryConditions(pa.use_pbc)
    if cuda_graphs:
        f.setProperty("useCUDAGraphs", "true")
    return f


class PathBMetaD:
    """Path B (v0.3 §4.2, G0): CustomCVForce("metad_<bias>(<arg1>, ...)") with one TorchForce per CV and a
    Continuous{1,2,3}DFunction metad_<bias>. The table nodes are the PLUMED grid nodes of the Sidecar's MetaD grid
    (sidecar/methods/metad.py); OpenMM interpolates them with its cubic spline, periodic or natural (PLUMED uses its
    own Hermite form; the difference is quantified in tests/metad, v0.3 §7.2).

    The same force carries an OPES_METAD bias (kind opes_metad, Sidecar method "opes", docs/design_opes.md, decision
    P3): the table holds V of the Sidecar's kernels at the same grid nodes; table name opes_<bias>.

    Periodic CVs need the grid [-pi, pi]. Non-periodic CVs (docs/design_nonperiodic_tables.md, user decisions N1-N3,
    2026-10-19; contract §5):
      * the table argument is clamped, min(max(cv, lo), hi), with [lo, hi] = the interval if given, else the grid
        range: beyond it the bias keeps its boundary value and its force is 0 (an unclamped OpenMM table drops to 0
        outside its range, experiments/2026-10-19_nonperiodic_tables S1);
      * a CV read outside the grid at a segment boundary stops the run (check_inside, CVOutsideGridError), as PLUMED
        does at any step; between boundaries such an excursion is not seen;
      * one table has one periodic flag in OpenMM, so a bias mixing periodic and non-periodic CVs is refused.
    """

    def __init__(self, pa: PathABias, spec, system: mm.System, *, cuda_graphs: bool = True,
                 force_group: int | None = None):
        byname = self._init_table_spec(pa, spec)
        args = []
        for i, cv in enumerate(self.cv_names):
            if self.periodic[i]:
                args.append("cv_" + cv)
            else:
                lo, hi = self._clamp_limits(i)
                args.append(f"min(max(cv_{cv}, {lo!r}), {hi!r})")
        self.cvforce = mm.CustomCVForce(f"{self.table_name}({', '.join(args)})")
        self.cv_forces = []
        for cv in self.cv_names:
            f = _cv_torchforce(pa, byname, cv, cuda_graphs)
            self.cvforce.addCollectiveVariable("cv_" + cv, f)
            self.cv_forces.append(f)
        self.table = self._make_table(self.values)
        self.cvforce.addTabulatedFunction(self.table_name, self.table)
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    def _clamp_limits(self, i: int):
        """[lo, hi] of the clamp of non-periodic CV i: the interval if given, else the grid range, pulled 8 ulp inside
        at a table end. OpenMM evaluates a non-periodic table up to its last spline node min + (n-1)*(max-min)/(n-1),
        which rounding can put below max (grid [-0.8, -0.3], 20 bins: -0.30000000000000004); the Reference/CPU
        SplineFitter throws for an argument between that node and max, which aborts the process (2026-10-19,
        experiments/2026-10-19_nonperiodic_tables). The node formula is off by at most ~3 ulp of the range's
        magnitude."""
        p = self.spec.parameters
        lo, hi = p["interval"] if p.get("interval") is not None else (p["grid_min"][i], p["grid_max"][i])
        gmin, gmax = float(p["grid_min"][i]), float(p["grid_max"][i])
        m = 8 * math.ulp(max(abs(gmin), abs(gmax)))
        return max(float(lo), gmin + m), min(float(hi), gmax - m)

    def _init_table_spec(self, pa: PathABias, spec) -> dict:
        """Everything of a single-table bias that does not depend on the force backend (shared with the MOLINK leg's
        PathBMolink): Sidecar method, stop rule, checks, grid geometry, zero table, table name. Returns {name: CV}."""
        if spec.kind not in TABLE_KINDS:
            raise ValueError(f"{spec.name}: not a path B table bias ({TABLE_KINDS})")
        if spec.kind == "pbmetad":
            raise ValueError(f"{spec.name}: pbmetad uses PathBPBMetaD (N one-dimensional tables), not PathBMetaD")
        self.method = {"metad": "metad", "opes_metad": "opes", "opes_explore": "opes_explore",
                       "ves": "ves", "opes_expanded": "opes_expanded"}[spec.kind]  # the Sidecar method that fills the table
        # VES (docs/design_ves.md §7.2): outside the basis interval PLUMED keeps running (boundary value, no force), so
        # a readout outside the table grid does not stop the run; the table clamp gives the same 1-D behaviour
        self.stop_outside = spec.kind != "ves"
        byname = {c.name: c for c in pa.cvs}
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        self.cv_index = [pa.cv_names.index(cv) for cv in self.cv_names]  # positions in the §5.5 readout
        p = spec.parameters
        self.periodic = [byname[cv].period > 0 for cv in self.cv_names]
        if any(self.periodic) and not all(self.periodic):
            raise ValueError(f"metad {spec.name}: CVs {self.cv_names} mix periodic and non-periodic; an OpenMM table "
                             "has one periodic flag for all its axes (user decision N3, 2026-10-19: not supported)")
        for i, cv in enumerate(self.cv_names):
            if self.periodic[i] and (abs(p["grid_min"][i] + np.pi) > 1e-12 or abs(p["grid_max"][i] - np.pi) > 1e-12):
                raise ValueError(f"metad {spec.name}: periodic CV {cv} needs grid [-pi, pi] (as PLUMED)")
        if p.get("interval") is not None and self.periodic[0]:
            raise ValueError(f"metad {spec.name}: interval cannot be used with a periodic CV (as PLUMED)")
        if spec.kind == "ves":
            for i, cv in enumerate(self.cv_names):   # VesLinearExpansion.cpp:359-365 (periodic CV needs periodic BF)
                if self.periodic[i] and p["basis"][i] != "fourier":
                    raise ValueError(f"ves {spec.name}: periodic CV {cv} needs basis fourier (as PLUMED)")
                if not self.periodic[i] and p["basis"][i] != "legendre":
                    raise ValueError(f"ves {spec.name}: non-periodic CV {cv} takes basis legendre in this version "
                                     "(docs/design_ves.md V2)")
        self.grid = PlumedGrid(p["grid_min"], p["grid_max"], p["grid_bin"], self.periodic)  # geometry only
        self.grid_shape = self.grid.table_shape()
        self.values = [0.0] * int(np.prod(self.grid_shape))
        # prefixed names: CV / bias names must not collide with OpenMM expression built-ins (min, step, delta, ...)
        prefix = {"opes_explore": "opesexplore", "opes_expanded": "opesexp"}.get(spec.kind, self.method)
        self.table_name = f"{prefix}_{self.name}"  # metad_ / opes_ / opesexplore_ / ves_ / opesexp_<bias>
        return byname

    def _limits(self):
        p = self.spec.parameters
        out = []
        for lo, hi in zip(p["grid_min"], p["grid_max"]):
            out += [float(lo), float(hi)]
        return out

    def _make_table(self, values):
        d, sh, lim, per = len(self.cv_names), self.grid_shape, self._limits(), all(self.periodic)
        vals = [float(v) for v in values]
        if d == 1:
            return mm.Continuous1DFunction(vals, *lim, per)
        if d == 2:
            return mm.Continuous2DFunction(sh[0], sh[1], vals, *lim, per)
        return mm.Continuous3DFunction(sh[0], sh[1], sh[2], vals, *lim, per)

    def set_values(self, context: mm.Context, values) -> None:
        """Commit a new table (only between step() calls)."""
        if len(values) != len(self.values):
            raise ValueError(f"metad {self.name}: table has {len(values)} values, expected {len(self.values)}")
        d, sh, lim = len(self.cv_names), self.grid_shape, self._limits()
        vals = [float(v) for v in values]
        if d == 1:
            self.table.setFunctionParameters(vals, *lim)
        elif d == 2:
            self.table.setFunctionParameters(sh[0], sh[1], vals, *lim)
        else:
            self.table.setFunctionParameters(sh[0], sh[1], sh[2], vals, *lim)
        self.cvforce.updateParametersInContext(context)
        self.values = vals

    def cv_values(self, context: mm.Context) -> np.ndarray:
        """§5.5 path B readout (the CustomCVForce's own CV values, in the platform precision)."""
        return np.array(self.cvforce.getCollectiveVariableValues(context))

    def check_inside(self, s, step: int) -> None:
        """The §5.5 readout `s` (all CVs of the PathABias) must lie on the MetaD grid, with the Sidecar's and PLUMED's
        test (Grid::getIndices after applyPeriodicity; a non-periodic axis accepts [min, max + dx)). Otherwise
        CVOutsideGridError: PLUMED stops there too (user decision N1, 2026-10-19)."""
        if not self.stop_outside:
            return
        x = [self.grid.bring_back(k, float(s[i])) for k, i in enumerate(self.cv_index)]
        try:
            self.grid.cell(x)
        except CVOutsideGridError as e:
            raise CVOutsideGridError(f"metad {self.name} at step {step}: {e} (CVs {self.cv_names} = "
                                     f"{[float(s[i]) for i in self.cv_index]}); widen the grid or add walls inside "
                                     f"it, then resume from the last checkpoint") from None


def _clamped_arg(cv: str, gmin: float, gmax: float) -> str:
    """Non-periodic table argument clamped to the grid, 8 ulp inside each end (see PathBMetaD: OpenMM's last spline
    node can round below max and its SplineFitter aborts for an argument in between)."""
    m = 8 * math.ulp(max(abs(gmin), abs(gmax)))
    return f"min(max(cv_{cv}, {gmin + m!r}), {gmax - m!r})"


class PathBPBMetaD:
    """Path B for PBMetaD (kind pbmetad, Sidecar method "pbmetad"; docs/design_pbmetad.md §2.1, decisions PB1-PB5):
    one TorchForce per CV and one Continuous1DFunction per CV (family) in a CustomCVForce whose energy is PLUMED
    PBMetaD::calculate's bias with its bmin shift (:1228-1252):

        B = min(t_0, t_1, ...);  E = sum_i exp((B - t_i)/kT);  V = B - kT log(E/N),   t_i = table_i(cv_i)

    The shift cancels exactly: V = -kT ln[(1/N) sum_i exp(-V_i/kT)] whichever branch min takes, and dV/dV_j is the
    softmax weight, so the force on CV i is -softmax_i * dV_i/ds_i (PLUMED :1240) with the table spline derivative.
    Each family has its own periodic flag (periodic CVs need the grid [-pi, pi]; non-periodic ones are clamped to their
    grid and a readout outside it stops the run, as PathBMetaD), so periodic and non-periodic CVs can be mixed.
    The committed table is the N family tables concatenated in CV order (the Sidecar's prepare); `values` holds it.
    Not covered (§3.6 of the design): V_i/kT > ~745 for every family at once underflows E (not reached by WT biases).
    """

    method = "pbmetad"

    def __init__(self, pa: PathABias, spec, system: mm.System, *, cuda_graphs: bool = True,
                 force_group: int | None = None):
        byname = self._init_pb_spec(pa, spec)
        p = spec.parameters
        n = len(self.cv_names)
        self.table_names = [f"pb_{self.name}_{i}" for i in range(n)]
        terms = []
        for i, cv in enumerate(self.cv_names):
            arg = "cv_" + cv if self.periodic[i] else _clamped_arg(cv, float(p["grid_min"][i]), float(p["grid_max"][i]))
            terms.append(f"{self.table_names[i]}({arg})")
        tdef = "; ".join(f"pbt{i} = {t}" for i, t in enumerate(terms))
        bmin = "pbt0"
        for i in range(1, n):
            bmin = f"min({bmin}, pbt{i})"
        ene = " + ".join(f"exp((pbB - pbt{i})/{self.kbt!r})" for i in range(n))
        self.expression = f"pbB - {self.kbt!r}*log(pbE/{n}); pbE = {ene}; pbB = {bmin}; {tdef}"
        self.cvforce = mm.CustomCVForce(self.expression)
        self.cv_forces = []
        for cv in self.cv_names:
            f = _cv_torchforce(pa, byname, cv, cuda_graphs)
            self.cvforce.addCollectiveVariable("cv_" + cv, f)
            self.cv_forces.append(f)
        self.tables = []
        for i in range(n):
            t = mm.Continuous1DFunction(self._family(self.values, i), *self._limits(i), self.periodic[i])
            self.cvforce.addTabulatedFunction(self.table_names[i], t)
            self.tables.append(t)
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    def _init_pb_spec(self, pa: PathABias, spec) -> dict:
        """Everything that does not depend on the force backend (shared with the MOLINK leg's PathBPBMolink,
        docs/design_pbmetad_molink.md §3): checks, family grids, sizes / offsets of the concatenated table, kT.
        Returns {name: CV}."""
        if spec.kind != "pbmetad":
            raise ValueError(f"{spec.name}: PathBPBMetaD takes a bias of kind pbmetad, got {spec.kind!r}")
        byname = {c.name: c for c in pa.cvs}
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        self.cv_index = [pa.cv_names.index(cv) for cv in self.cv_names]  # positions in the §5.5 readout
        p = spec.parameters
        self.periodic = [byname[cv].period > 0 for cv in self.cv_names]
        for i, cv in enumerate(self.cv_names):
            if self.periodic[i] and (abs(p["grid_min"][i] + np.pi) > 1e-12 or abs(p["grid_max"][i] - np.pi) > 1e-12):
                raise ValueError(f"pbmetad {spec.name}: periodic CV {cv} needs grid [-pi, pi] (as PLUMED)")
        self.grids = [PlumedGrid([p["grid_min"][i]], [p["grid_max"][i]], [p["grid_bin"][i]], [self.periodic[i]])
                      for i in range(len(self.cv_names))]                          # geometry only
        self.sizes = [g.table_shape()[0] for g in self.grids]
        self.offsets = [int(x) for x in np.cumsum([0] + self.sizes[:-1])]
        self.values = [0.0] * sum(self.sizes)
        self.kbt = KB_PLUMED * float(p["temperature"])
        return byname

    def _clamp_limits(self, i: int):
        """Clamp limits of non-periodic family i: its grid, 8 ulp inside each end (= _clamped_arg)."""
        gmin, gmax = self._limits(i)
        m = 8 * math.ulp(max(abs(gmin), abs(gmax)))
        return gmin + m, gmax - m

    def _limits(self, i: int):
        p = self.spec.parameters
        return float(p["grid_min"][i]), float(p["grid_max"][i])

    def _family(self, values, i: int) -> list:
        return [float(v) for v in values[self.offsets[i]:self.offsets[i] + self.sizes[i]]]

    def set_values(self, context: mm.Context, values) -> None:
        """Commit the concatenated family tables (only between step() calls): every table that changed, then one
        updateParametersInContext."""
        if len(values) != len(self.values):
            raise ValueError(f"pbmetad {self.name}: table has {len(values)} values, expected {len(self.values)} "
                             f"(families {self.sizes})")
        vals = [float(v) for v in values]
        for i, t in enumerate(self.tables):
            new = self._family(vals, i)
            if new != self._family(self.values, i):
                t.setFunctionParameters(new, *self._limits(i))
        self.cvforce.updateParametersInContext(context)
        self.values = vals

    def cv_values(self, context: mm.Context) -> np.ndarray:
        """§5.5 path B readout (the CustomCVForce's own CV values, in the platform precision)."""
        return np.array(self.cvforce.getCollectiveVariableValues(context))

    def check_inside(self, s, step: int) -> None:
        """Every family's CV must lie on its grid (Grid::getIndices after applyPeriodicity; non-periodic [min, max + dx)),
        else CVOutsideGridError, as PathBMetaD (user decision N1)."""
        for k, i in enumerate(self.cv_index):
            g = self.grids[k]
            try:
                g.cell([g.bring_back(0, float(s[i]))])
            except CVOutsideGridError as e:
                raise CVOutsideGridError(f"pbmetad {self.name} at step {step}: {e} (CV {self.cv_names[k]} = "
                                         f"{float(s[i])}); widen its grid or add walls inside it, then resume from the "
                                         f"last checkpoint") from None


# forces that need an entry for every particle of the System; eabf's dummy particles can be added only to these
_ALL_PARTICLE_FORCES_OK = (mm.NonbondedForce,)
_ALL_PARTICLE_FORCES_REFUSED = tuple(getattr(mm, n) for n in ("CustomNonbondedForce", "GBSAOBCForce", "CustomGBForce",
                                                               "AmoebaMultipoleForce", "AmoebaVdwForce",
                                                               "AmoebaGeneralizedKirkwoodForce", "HippoNonbondedForce")
                                     if hasattr(mm, n))


class PathBEABF:
    """Subsampled eABF on path B (design v0.3 §7.3 ②-a; docs/design_abf.md, user decisions A1-A6, 2026-10-20).

    Adds to the System, for the one CV xi of the bias (A3):
      * two dummy particles of mass 2 m (reduced mass of their x difference = m = kappa tau^2 / (4 pi^2), PLUMED DRR's
        fictitious mass), bonded with k = 0 so OpenMM treats them as one molecule; zero charge / LJ in every
        NonbondedForce (other all-particle forces are refused);
      * lambda = x2 - x1 (CustomCompoundBondForce; smoke 3: a single particle's absolute x jumps by a box length on CUDA);
      * CustomCVForce("0.5 kappa d^2 + eabf_<bias>(lambda') [+ walls]"), d = xi - lambda wrapped for a periodic CV,
        lambda' = lambda wrapped into [-pi, pi) (periodic) or clamped to the grid (pulled 8 ulp inside, as PathBMetaD):
        outside a non-periodic grid the table is flat, i.e. the ABF bias force is 0 there, as PLUMED (decision A5);
      * without PBC only: a tether 0.5 k_t (((x1 + x2)/2)^2 + y1^2 + z1^2 + y2^2 + z2^2) (k_t = 100 kJ/mol/nm^2) so the
        pair cannot drift away; it acts on the centre of mass and y, z only, so with equal masses it exerts no force on
        x2 - x1 (with PBC the pair is wrapped like any molecule and needs no tether).
    The table holds U at the lambda bin edges (sidecar/methods/eabf.py); the Sidecar fills it (method "eabf"); commits
    follow MetaD's lag 1 (A2). The Sidecar needs lambda at every boundary: aux_from_state() returns it from positions.
    Call before creating the Context; dummy positions from dummy_positions().
    """

    TETHER_K = 100.0

    def __init__(self, pa: PathABias, spec, system: mm.System, *, cuda_graphs: bool = True,
                 force_group: int | None = None):
        from ..sidecar.methods.eabf import eabf_constants
        if spec.kind != "eabf":
            raise ValueError(f"{spec.name}: not an eabf bias")
        byname = {c.name: c for c in pa.cvs}
        self.spec, self.name, self.method = spec, spec.name, "eabf"
        self.nd = len(spec.cvs)
        if self.nd == 2:
            self._init_2d(pa, spec, system, cuda_graphs, force_group)
            return
        self.cv_name = spec.cvs[0]
        self.cv_names = [self.cv_name]
        p = spec.parameters
        self.periodic = byname[self.cv_name].period > 0
        lo, hi, nb = float(p["grid_min"][0]), float(p["grid_max"][0]), int(p["grid_bin"][0])
        if self.periodic and (abs(lo + np.pi) > 1e-12 or abs(hi - np.pi) > 1e-12):
            raise ValueError(f"eabf {spec.name}: periodic CV {self.cv_name} needs grid [-pi, pi]")
        walls = [k for k in ("lambda_lower_wall", "lambda_upper_wall") if p.get(k) is not None]
        if self.periodic and walls:
            raise ValueError(f"eabf {spec.name}: walls on lambda need a non-periodic CV")
        c = eabf_constants(p)
        self.kappa, self.mass = c["kappa"], c["mass"]
        self.limits = (lo, hi)
        self.values = [0.0] * (nb + 1)
        self.aux_names = [f"{self.cv_name}_lambda"]
        # dummy particles
        n0 = system.getNumParticles()
        for f in system.getForces():
            if isinstance(f, _ALL_PARTICLE_FORCES_REFUSED):
                raise ValueError(f"eabf: the System has a {type(f).__name__}, which needs parameters for the dummy "
                                 "particles; not supported in this version")
        self.dummies = [system.addParticle(2.0 * self.mass), system.addParticle(2.0 * self.mass)]
        for f in system.getForces():
            if isinstance(f, _ALL_PARTICLE_FORCES_OK):
                for _ in self.dummies:
                    f.addParticle(0.0, 0.1, 0.0)
        self.n_real = n0
        bond = mm.HarmonicBondForce()
        bond.addBond(self.dummies[0], self.dummies[1], 0.0, 0.0)  # k = 0: one molecule (wrapping, barostat)
        system.addForce(bond)
        self.uses_pbc = system.usesPeriodicBoundaryConditions()
        if not self.uses_pbc:
            tether = mm.CustomCompoundBondForce(2, f"0.5*{self.TETHER_K!r}*(((x1+x2)/2)^2+y1^2+z1^2+y2^2+z2^2)")
            tether.addBond(self.dummies, [])
            system.addForce(tether)
        lam = mm.CustomCompoundBondForce(2, "x2-x1")
        lam.addBond(self.dummies, [])
        self.table_name = f"eabf_{self.name}"
        two_pi = 2 * math.pi
        cv = "cv_" + self.cv_name
        if self.periodic:
            expr = (f"0.5*{self.kappa!r}*d^2 + {self.table_name}(lw); "
                    f"d = ds - {two_pi!r}*floor((ds+{math.pi!r})/{two_pi!r}); ds = {cv} - lam; "
                    f"lw = lam - {two_pi!r}*floor((lam+{math.pi!r})/{two_pi!r})")
        else:
            m = 8 * math.ulp(max(abs(lo), abs(hi)))
            expr = f"0.5*{self.kappa!r}*({cv} - lam)^2 + {self.table_name}(min(max(lam, {lo + m!r}), {hi - m!r}))"
            for k in walls:
                at, kw = p[k]["at"], p[k]["kappa"]
                arg = f"(lam - {at!r})" if k == "lambda_upper_wall" else f"({at!r} - lam)"
                expr += f" + {kw!r}*step({arg})*{arg}^2"
        self.cvforce = mm.CustomCVForce(expr)
        self.cvforce.addCollectiveVariable(cv, _cv_torchforce(pa, byname, self.cv_name, cuda_graphs))
        self.cvforce.addCollectiveVariable("lam", lam)
        self.table = mm.Continuous1DFunction(list(self.values), lo, hi, self.periodic)
        self.cvforce.addTabulatedFunction(self.table_name, self.table)
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    # two CVs (docs/design_abf_2d.md, user decisions B1-B6, 2026-11-03)
    PAIR_Y0 = (0.0, 0.5)     # 2D: y of each dummy pair (tether origin without PBC; offset so the pairs never coincide)

    def _init_2d(self, pa: PathABias, spec, system: mm.System, cuda_graphs: bool, force_group) -> None:
        """Two CVs: a dummy pair per CV (lambda_i = x2_i - x1_i, k = 0 bond each, masses 2 m_i), CustomCVForce
        "sum_i 0.5 kappa_i d_i^2 + eabf_<bias>(lambda_1', lambda_2') [+ walls]" with a Continuous2DFunction on the
        bin-edge nodes (first CV fastest). Both CVs periodic (grid [-pi, pi]) or both non-periodic (B3); lambda'
        wrapped / clamped per axis as for one CV."""
        from ..sidecar.methods.eabf import eabf_constants_nd
        byname = {c.name: c for c in pa.cvs}
        self.cv_names = list(spec.cvs)
        self.cv_name = None
        p = spec.parameters
        per = [byname[cv].period > 0 for cv in self.cv_names]
        if any(per) and not all(per):
            raise ValueError(f"eabf {spec.name}: CVs {self.cv_names} mix periodic and non-periodic; an OpenMM table has "
                             "one periodic flag (user decision B3, 2026-11-03: refused)")
        self.periodic = per[0]
        lims, nbs = [], []
        for i, cv in enumerate(self.cv_names):
            lo, hi, nb = float(p["grid_min"][i]), float(p["grid_max"][i]), int(p["grid_bin"][i])
            if self.periodic and (abs(lo + np.pi) > 1e-12 or abs(hi - np.pi) > 1e-12):
                raise ValueError(f"eabf {spec.name}: periodic CV {cv} needs grid [-pi, pi]")
            lims.append((lo, hi))
            nbs.append(nb)
        walls = {k: p[k] for k in ("lambda_lower_wall", "lambda_upper_wall") if p.get(k) is not None}
        if self.periodic and walls:
            raise ValueError(f"eabf {spec.name}: walls on lambda need non-periodic CVs")
        c = eabf_constants_nd(p, 2)
        self.kappa, self.mass = c["kappa"], c["mass"]
        self.limits = (lims[0][0], lims[0][1], lims[1][0], lims[1][1])
        self.table_shape = (nbs[0] + 1, nbs[1] + 1)
        self.values = [0.0] * (self.table_shape[0] * self.table_shape[1])
        self.aux_names = [f"{cv}_lambda" for cv in self.cv_names]
        n0 = system.getNumParticles()
        for f in system.getForces():
            if isinstance(f, _ALL_PARTICLE_FORCES_REFUSED):
                raise ValueError(f"eabf: the System has a {type(f).__name__}, which needs parameters for the dummy "
                                 "particles; not supported in this version")
        self.pairs = [[system.addParticle(2.0 * m), system.addParticle(2.0 * m)] for m in self.mass]
        self.dummies = [i for pr in self.pairs for i in pr]
        for f in system.getForces():
            if isinstance(f, _ALL_PARTICLE_FORCES_OK):
                for _ in self.dummies:
                    f.addParticle(0.0, 0.1, 0.0)
        self.n_real = n0
        bond = mm.HarmonicBondForce()
        for pr in self.pairs:
            bond.addBond(pr[0], pr[1], 0.0, 0.0)          # k = 0: each pair one molecule (wrapping, barostat)
        system.addForce(bond)
        self.uses_pbc = system.usesPeriodicBoundaryConditions()
        if not self.uses_pbc:
            tether = mm.CustomCompoundBondForce(
                2, f"0.5*{self.TETHER_K!r}*(((x1+x2)/2)^2+(y1-y0)^2+z1^2+(y2-y0)^2+z2^2)")
            tether.addPerBondParameter("y0")
            for pr, y0 in zip(self.pairs, self.PAIR_Y0):
                tether.addBond(pr, [y0])
            system.addForce(tether)
        self.table_name = f"eabf_{self.name}"
        two_pi = 2 * math.pi
        springs, wall_terms, defs, args = [], [], [], []
        for i, cv in enumerate(self.cv_names):
            k, x, lam = self.kappa[i], "cv_" + cv, f"lam{i + 1}"
            if self.periodic:
                springs.append(f"0.5*{k!r}*d{i + 1}^2")
                defs += [f"d{i + 1} = ds{i + 1} - {two_pi!r}*floor((ds{i + 1}+{math.pi!r})/{two_pi!r})",
                         f"ds{i + 1} = {x} - {lam}",
                         f"lw{i + 1} = {lam} - {two_pi!r}*floor(({lam}+{math.pi!r})/{two_pi!r})"]
                args.append(f"lw{i + 1}")
            else:
                lo, hi = lims[i]
                m = 8 * math.ulp(max(abs(lo), abs(hi)))
                springs.append(f"0.5*{k!r}*({x} - {lam})^2")
                args.append(f"min(max({lam}, {lo + m!r}), {hi - m!r})")
                for wk, wl in walls.items():
                    w = wl[i]
                    if w is None:
                        continue
                    arg = f"({lam} - {w['at']!r})" if wk == "lambda_upper_wall" else f"({w['at']!r} - {lam})"
                    wall_terms.append(f"{w['kappa']!r}*step({arg})*{arg}^2")
        expr = " + ".join(springs + [f"{self.table_name}({', '.join(args)})"] + wall_terms)
        if defs:
            expr += "; " + "; ".join(defs)
        self.cvforce = mm.CustomCVForce(expr)
        for i, cv in enumerate(self.cv_names):
            self.cvforce.addCollectiveVariable("cv_" + cv, _cv_torchforce(pa, byname, cv, cuda_graphs))
        for i, pr in enumerate(self.pairs):
            lam = mm.CustomCompoundBondForce(2, "x2-x1")
            lam.addBond(pr, [])
            self.cvforce.addCollectiveVariable(f"lam{i + 1}", lam)
        self.table = mm.Continuous2DFunction(self.table_shape[0], self.table_shape[1], list(self.values),
                                             *self.limits, self.periodic)
        self.cvforce.addTabulatedFunction(self.table_name, self.table)
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    def dummy_positions(self, xi0, box=None) -> list:
        """Positions (nm) of the dummies with lambda = xi0 (one value per CV): each pair centred in the box (PBC) or
        at its tether's origin; with two CVs the second pair sits PAIR_Y0[1] higher in y."""
        c = [0.0, 0.0, 0.0] if box is None else [0.5 * float(box[i][i]) for i in range(3)]
        if self.nd == 1:
            return [mm.Vec3(c[0] - 0.5 * xi0, c[1], c[2]), mm.Vec3(c[0] + 0.5 * xi0, c[1], c[2])]
        out = []
        for x0, y0 in zip(xi0, self.PAIR_Y0):
            out += [mm.Vec3(c[0] - 0.5 * x0, c[1] + y0, c[2]), mm.Vec3(c[0] + 0.5 * x0, c[1] + y0, c[2])]
        return out

    def aux_from_state(self, st: mm.State) -> list:
        """lambda = x2 - x1 of each pair from the State's positions (float64), for the Sidecar sample and colvar.dat."""
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        if self.nd == 1:
            return [float(x[self.dummies[1], 0] - x[self.dummies[0], 0])]
        return [float(x[pr[1], 0] - x[pr[0], 0]) for pr in self.pairs]

    def set_values(self, context: mm.Context, values) -> None:
        if len(values) != len(self.values):
            raise ValueError(f"eabf {self.name}: table has {len(values)} values, expected {len(self.values)}")
        vals = [float(v) for v in values]
        if self.nd == 1:
            self.table.setFunctionParameters(vals, *self.limits)
        else:
            self.table.setFunctionParameters(self.table_shape[0], self.table_shape[1], vals, *self.limits)
        self.cvforce.updateParametersInContext(context)
        self.values = vals

    def check_inside(self, s, step: int) -> None:
        """Decision A5: lambda or xi outside the grid does not stop the run (PLUMED: no samples, no bias there)."""


def _trajectory_spec(spec, segment_steps: int, n_particles: int) -> dict | None:
    """Validate run.trajectory: {every_steps, atoms, file}; None = no trajectory."""
    if spec is None:
        return None
    spec = dict(spec)
    unknown = sorted(set(spec) - {"every_steps", "atoms", "file"})
    if unknown:
        raise ValueError(f"trajectory: unknown keys {unknown}; allowed every_steps, atoms, file")
    every = spec.get("every_steps")
    if not isinstance(every, int) or isinstance(every, bool) or every < 1 or every % segment_steps:
        raise ValueError(f"trajectory.every_steps {every!r}: a positive multiple of segment_steps ({segment_steps}); "
                         "frames are written at segment boundaries")
    atoms = spec.get("atoms")
    if atoms is not None and atoms != "all":
        atoms = [int(i) for i in atoms]
        if not atoms or len(set(atoms)) != len(atoms) or min(atoms) < 0 or max(atoms) >= n_particles:
            raise ValueError(f"trajectory.atoms: distinct particle indices in [0, {n_particles})")
    else:
        atoms = None
    name = spec.get("file", "trajectory.dcd")
    if os.path.basename(name) != name or not name.endswith(".dcd"):
        raise ValueError(f"trajectory.file {name!r}: a file name ending in .dcd (written in the output directory)")
    return {"every_steps": every, "atoms": atoms, "file": name}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _cv_identity(cv) -> dict:
    """{kind, resolved atoms, pbc, parameters (nested, canonical), units} of one CV (T7); the stored form of
    identity.json, so tuples are thawed to lists and floats round-trip exactly. combine CVs have no atoms/pbc."""
    d = cv.to_dict()
    params = {k: v for k, v in d.items() if k not in ("name", "kind", "atoms", "pbc", "units")}
    out = {"kind": d["kind"]}
    for k in ("atoms", "pbc"):
        if k in d:
            out[k] = d[k]
    out["parameters"] = params
    out["units"] = d.get("units", "")
    return out


def _bias_identity(bias) -> dict:
    """{kind, cvs, parameters (nested), update_schedule} of one bias (T7)."""
    d = bias.to_dict()
    params = {k: v for k, v in d.items() if k not in ("name", "kind", "cvs", "update_schedule")}
    return {"kind": d["kind"], "cvs": d["cvs"], "parameters": params,
            "update_schedule": d.get("update_schedule", [])}


def _named_diffs(path: str, old, new, out: list) -> None:
    """Field-by-field diff with named messages (identity.json has no hashes, project rule v0.3 §6.1):
    'CV phi.atoms: [8, 10, 14, 16] != [8, 10, 14, 17]'. Dicts recurse with dotted paths."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new), key=str):
            if k not in old:
                out.append(f"{path}.{k}: new in this run ({new[k]!r})")
            elif k not in new:
                out.append(f"{path}.{k}: removed in this run (was {old[k]!r})")
            else:
                _named_diffs(f"{path}.{k}", old[k], new[k], out)
        return
    if isinstance(old, list) and isinstance(new, list) and len(old) != len(new):
        out.append(f"{path}: {old!r} != {new!r}")
        return
    if old != new:
        out.append(f"{path}: {old!r} != {new!r}")


class SegmentRunner:
    """Runs integrator.step(n) segments. At every boundary b (v0.3 §5.3 strict):
      1. reads the CVs (§5.5) and appends "step time_ps bias_version cv..." to colvar.dat, where bias_version is the
         parameter version that governed steps (b - n, b];
      2. applies scheduled parameter values for step b; if anything changed, commits it with setParameter and
         increments the version (monotonic integer, no hashes, v0.3 §6.1); every version is appended to
         bias_versions.jsonl with its step and full parameter set;
      3. every `checkpoint_every` segments and at the end: Context checkpoint + state.json (atomic).
    run(total_steps) is resumable: if outdir/state.json exists, the Context is restored from its checkpoint, colvar.dat
    and bias_versions.jsonl are truncated to the checkpoint, and the run continues to total_steps. A fresh start also
    writes identity.json (CV/bias/run/platform identity, decisions T7/T8, docs/design_v1_tool.md §3); every resume
    verifies it field by field and refuses on any semantic change (_check_identity).
    """

    def __init__(self, context: mm.Context, bias: PathABias, segment_steps: int, outdir: str, *, run_id: str = "run",
                 checkpoint_every: int = 10, config: Config | None = None, log=None, keep_checkpoints: int = 1,
                 resume_from: int | None = None, allow_platform_change: bool = False,
                 allow_legacy_resume: bool = False, trajectory: dict | None = None,
                 async_checkpoint: bool | None = None):
        """keep_checkpoints > 1: also keep state_<step>.json + checkpoint_<step>.chk of the last k checkpoints, and
        resume_from=<step> resumes from one of them instead of the newest (several walkers: the launcher resumes every
        walker from the newest checkpoint they all have).
        allow_platform_change / allow_legacy_resume: resume policy of the run-identity check (_check_identity,
        docs/design_v1_tool.md §3, decisions T8/T10).
        trajectory: {every_steps, atoms (optional index list; default every particle), file (default
        trajectory.dcd)}: a DCD frame of the positions read at every boundary whose offset from the start step is a
        multiple of every_steps (a multiple of segment_steps), plus the start (contract §3, runtime/trajectory.py).
        async_checkpoint (default True; user 2026-11-06 C1, docs/design_async_checkpoint.md): the Context checkpoint
        and state.json are taken at the checkpoint boundary as now, but written to disk by a background thread while
        the MD goes on; at most one write in flight, write errors raised at the next checkpoint / the end of run().
        None = the default = True (user 2026-11-06: "后台写就行", also for several walkers)."""
        if segment_steps < 1:
            raise ValueError("segment_steps must be >= 1")
        self.context, self.bias, self.n = context, bias, int(segment_steps)
        self.integrator = context.getIntegrator()
        self.outdir, self.run_id, self.checkpoint_every = outdir, run_id, int(checkpoint_every)
        self.keep_checkpoints, self.resume_from = int(keep_checkpoints), resume_from
        self.async_checkpoint = True if async_checkpoint is None else bool(async_checkpoint)
        self._writer = None        # the background checkpoint writer (threading.Thread) in flight, if any
        self._writer_error = None
        self.allow_platform_change, self.allow_legacy_resume = bool(allow_platform_change), bool(allow_legacy_resume)
        self.config = config
        self.log = log or (lambda m: print(f"[{_now()}] {m}", flush=True))
        os.makedirs(outdir, exist_ok=True)
        self.p_state = os.path.join(outdir, "state.json")
        self.p_colvar = os.path.join(outdir, "colvar.dat")
        self.p_versions = os.path.join(outdir, "bias_versions.jsonl")
        self.version = 0
        self.start_step = None  # step of the fresh start; segment boundaries are start_step + k * n
        self._files = {}
        self.aux = None         # an object with aux_names / aux_from_state(State) (eabf: lambda), read with the CVs
        self.last_aux = []
        self.metric_source = None  # PathABias whose metric_from_state(State) is read with the CVs (string)
        self.last_metric = None
        self.last_state = None     # the State of the last readout (trajectory frames reuse its positions)
        self.traj_spec, self.traj = _trajectory_spec(trajectory, self.n, context.getSystem().getNumParticles()), None

    # ---- files (kept open during run(): re-opening per row costs ~20 ms on NFS)
    def _readout(self) -> tuple:
        """CV values (float64) and time (ps) at the current boundary (v0.3 §5.5)."""
        st = self.context.getState(getPositions=True)
        self.last_state = st
        self.last_aux = self.aux.aux_from_state(st) if self.aux is not None else []
        self.last_metric = self.metric_source.metric_from_state(st) if self.metric_source is not None else None
        return self.bias.cv_values_from_state(st), st.getTime().value_in_unit(u.picosecond)

    @staticmethod
    def _format_row(step: int, t: float, version: int, s) -> str:
        return f"{step:d} {t:.6f} {version:d} " + " ".join(f"{v:.12e}" for v in s) + "\n"

    def _row(self, step: int, version: int) -> str:
        s, t = self._readout()
        return self._format_row(step, t, version, s)

    def _append(self, path: str, text: str) -> None:
        fh = self._files.get(path)
        if fh is None:
            fh = self._files[path] = open(path, "a")
        fh.write(text)
        fh.flush()

    def close(self) -> None:
        try:  # an exception path: the write in flight still finishes (its files are tmp + rename); report, do not raise
            self._join_writer()
        except RuntimeError as e:
            self.log(f"WARNING {e}")
        for fh in self._files.values():
            fh.close()
        self._files = {}
        if self.traj is not None:
            self.traj.close()
            self.traj = None

    # ---- trajectory (run.trajectory)
    def _traj_new(self, path: str) -> DCDTrajectory:
        sp = self.traj_spec
        periodic = self.context.getSystem().usesPeriodicBoundaryConditions()
        return DCDTrajectory(path, len(sp["atoms"]) if sp["atoms"] is not None else
                             self.context.getSystem().getNumParticles(), periodic, sp["every_steps"],
                             self.integrator.getStepSize().value_in_unit(u.picosecond))

    def _traj_start(self, step: int) -> None:
        if self.traj_spec is None:
            return
        self.traj = self._traj_new(os.path.join(self.outdir, self.traj_spec["file"]))
        self.traj.start(step)
        self._traj_frame(step)

    def _traj_resume(self, step: int) -> None:
        """Cut the file back to the frames at steps <= the checkpoint step, as colvar.dat. A file that is missing,
        written with another layout (atoms, every_steps) or short of frames before the checkpoint: continue in a new
        file <stem>_from<step>.dcd (no refusal)."""
        if self.traj_spec is None:
            return
        path = os.path.join(self.outdir, self.traj_spec["file"])
        every = self.traj_spec["every_steps"]
        first = self.start_step + ((step - self.start_step) // every + 1) * every  # first frame after the checkpoint
        self.traj = self._traj_new(path)
        if self.traj.resume(step) and self.traj.next_step() == first:
            return
        stem, ext = os.path.splitext(path)
        self.traj = self._traj_new(f"{stem}_from{step}{ext}")
        self.traj.start(first)
        self.log(f"trajectory: {path} missing or written with another layout; frames from step {first} go to "
                 f"{self.traj.path}")

    def _traj_frame(self, step: int) -> None:
        """Frame of the last readout if step is on the trajectory grid (call right after _readout at a boundary)."""
        if self.traj is None or (step - self.start_step) % self.traj_spec["every_steps"] != 0 \
                or step < self.traj.next_step():
            return
        st = self.last_state
        x = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        if self.traj_spec["atoms"] is not None:
            x = x[self.traj_spec["atoms"]]
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if self.traj.periodic else None
        self.traj.write(step, x, box)

    def _truncate(self, step: int, version: int) -> None:
        if os.path.exists(self.p_colvar):
            keep = [l for l in open(self.p_colvar) if l.startswith("#") or int(l.split()[0]) <= step]
            open(self.p_colvar, "w").writelines(keep)
        if os.path.exists(self.p_versions):
            keep = [l for l in open(self.p_versions) if l.strip() and json.loads(l)["version"] <= version]
            open(self.p_versions, "w").writelines(keep)

    def _checkpoint(self, step: int) -> None:
        """Take the checkpoint at this boundary: the Context checkpoint bytes and state.json (serialised now, so later
        changes of the pending buffer, table, ... cannot reach it); write them to disk in the background (async, the
        default) or here. docs/design_async_checkpoint.md: one write in flight at most, same files and order as before
        (tmp + rename, .chk before state.json, pruning last), a failed write is raised at the next join."""
        self._join_writer()   # invariant 1, and a failure of the previous write stops the run here
        name = f"checkpoint_{step}.chk"
        data = self.context.createCheckpoint()
        state = {"run_id": self.run_id, "step": step, "version": self.version, "segment_steps": self.n,
                 "start_step": self.start_step,
                 "parameters": self.bias.parameters(self.context), "cv_names": self.bias.cv_names, "checkpoint": name,
                 "written": _now(), **self._extra_state()}
        text = json.dumps(state)   # compact (user 2026-11-06 C2); readers use json.load
        if not self.async_checkpoint:
            self._write_checkpoint(step, name, data, text)
            return

        def job():
            try:
                self._write_checkpoint(step, name, data, text)
            except BaseException as e:  # noqa: BLE001 - kept and raised in the main thread (_join_writer)
                self._writer_error = (step, e)

        self._writer = threading.Thread(target=job, name=f"checkpoint-{step}", daemon=False)
        self._writer.start()

    def _join_writer(self) -> None:
        """Wait for the checkpoint write in flight; raise if it failed (the previous checkpoint on disk is intact)."""
        th, self._writer = self._writer, None
        if th is not None:
            th.join()
        err, self._writer_error = self._writer_error, None
        if err is not None:
            raise RuntimeError(f"writing checkpoint {err[0]} in the background failed: {err[1]!r}; the previous "
                               f"checkpoint in {self.outdir} is intact (resume from it)") from err[1]

    def _write_checkpoint(self, step: int, name: str, data: bytes, text: str) -> None:
        """The disk half of _checkpoint (any thread): the order of the files is what resume relies on."""
        with open(os.path.join(self.outdir, name + ".tmp"), "wb") as fh:
            fh.write(data)
        os.replace(os.path.join(self.outdir, name + ".tmp"), os.path.join(self.outdir, name))
        with open(self.p_state + ".tmp", "w") as fh:
            fh.write(text)
        os.replace(self.p_state + ".tmp", self.p_state)
        if self.keep_checkpoints > 1:
            with open(os.path.join(self.outdir, f"state_{step}.json.tmp"), "w") as fh:
                fh.write(text)
            os.replace(os.path.join(self.outdir, f"state_{step}.json.tmp"), os.path.join(self.outdir, f"state_{step}.json"))
        listing = set(os.listdir(self.outdir))
        kept = sorted((int(f[11:-4]) for f in listing if f.startswith("checkpoint_") and f.endswith(".chk")
                       and f[11:-4].isdigit()), reverse=True)
        valid = [k for k in kept if k <= step]  # newer ones belong to a timeline abandoned by resume_from
        for old in kept:  # checkpoints written by this runner, beyond the newest keep_checkpoints (always keep `step`)
            if old != step and (old > step or valid.index(old) >= self.keep_checkpoints):
                for f in (f"checkpoint_{old}.chk", f"state_{old}.json"):
                    # membership in the listing instead of os.path.exists: a stat right after the removal cost
                    # ~0.65 s on the project NFS (2026-11-05, experiments/2026-11-05_metad_profile/RESULTS.md)
                    if f in listing:
                        os.remove(os.path.join(self.outdir, f))

    def _extra_state(self) -> dict:
        return {}

    # ---- run identity (v1 tooling, docs/design_v1_tool.md §3, decisions T7/T8/T10)
    def _identity_biases(self) -> list:
        """The BiasSpecs the identity covers: the static biases here; SidecarRunner adds the table/extended one."""
        return list(self.bias.biases)

    def _platform_identity(self) -> dict:
        plat = self.context.getPlatform()
        try:
            precision = plat.getPropertyValue(self.context, "Precision")
        except Exception:  # Reference / CPU have no precision property
            precision = None
        out = {"name": plat.getName(), "precision": precision}
        backend = getattr(self.bias, "backend", "torch")
        if backend != "torch":   # MOLINK leg (docs/design_molink_leg.md): recorded only when not the default, so the
            out["force_backend"] = backend   # identity.json of TorchForce runs is unchanged; a switch refuses like a platform change
        return out

    def _identity(self) -> dict:
        return {"cvs": {c.name: _cv_identity(c) for c in self.bias.cvs},
                "biases": {b.name: _bias_identity(b) for b in self._identity_biases()},
                "run": {"segment_steps": self.n, "update_stride": getattr(self, "update_stride", 1),
                        "walkers": getattr(self, "n_walkers", 1),
                        "runner": "sidecar" if isinstance(self, SidecarRunner) else "segment",
                        "mode": getattr(self, "mode", None)},
                "platform": self._platform_identity()}

    def _write_identity(self) -> None:
        p = os.path.join(self.outdir, "identity.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(self._identity(), fh, indent=1, sort_keys=True)
        os.replace(p + ".tmp", p)

    def _check_identity(self) -> None:
        """Resume policy (T7/T8/T10). A fresh run wrote identity.json next to state.json; a resume compares it field
        by field against this run: any CV/bias identity field, the segment grid, mode or walker count changed ->
        refuse with a named diff. A platform/precision change refuses by default; allow_platform_change=True lets it
        through with a warning (the bitwise guarantees are gone then). An output without identity.json (written by
        an older version) resumes only with allow_legacy_resume=True, unchecked, as before."""
        p = os.path.join(self.outdir, "identity.json")
        if not os.path.exists(p):
            if not self.allow_legacy_resume:
                raise ValueError(f"{p} does not exist: this output predates the run-identity check, so its CV/bias "
                                 "semantics cannot be verified; to resume anyway (unchecked, as before) pass "
                                 "allow_legacy_resume=True")
            self.log("WARNING: resuming without an identity check (allow_legacy_resume=True): the output predates "
                     "identity.json")
            return
        old = json.load(open(p))
        new = self._identity()
        diffs, platform_diffs = [], []
        for section, label in (("cvs", "CV"), ("biases", "bias")):
            o_sec = old.get(section, {})
            for name in sorted(set(o_sec) | set(new[section])):
                if name not in o_sec:
                    diffs.append(f"{label} {name}: not in the recorded identity (new in this run)")
                elif name not in new[section]:
                    diffs.append(f"{label} {name}: no longer in this run")
                else:
                    _named_diffs(f"{label} {name}", o_sec[name], new[section][name], diffs)
        _named_diffs("run", old.get("run", {}), new["run"], diffs)
        if old.get("platform") is not None:
            _named_diffs("platform", old["platform"], new["platform"], platform_diffs)
        if platform_diffs:
            if self.allow_platform_change:
                self.log("WARNING: " + "; ".join(platform_diffs) + ": bitwise resume guarantees are gone for this "
                         "continuation (allow_platform_change=True)")
            else:
                raise ValueError(f"{self.p_state}: refusing to resume, the platform/precision changed "
                                 f"({'; '.join(platform_diffs)}); pass allow_platform_change=True to continue "
                                 "without the bitwise guarantees")
        if diffs:
            raise ValueError(f"{self.p_state}: refusing to resume, the run identity changed:\n  "
                             + "\n  ".join(diffs))

    # ---- commits
    def _commit_schedule(self, step: int) -> None:
        values = self.bias.scheduled_values(step)
        if not values:
            return
        current = self.bias.parameters(self.context)
        changed = {g: v for g, v in values.items() if current[g] != v}
        if changed:
            self.bias.set_parameters(self.context, changed)
            self.version += 1
            rec = {"version": self.version, "step": step, "parameters": self.bias.parameters(self.context)}
            self._append(self.p_versions, json.dumps(rec) + "\n")

    def commit(self, values: dict) -> int:
        """Manual commit between segments (e.g. from a driver script); returns the new version."""
        self.bias.set_parameters(self.context, values)
        self.version += 1
        step = self.context.getStepCount()
        with open(self.p_versions, "a") as fh:  # outside run(): no cached handle
            fh.write(json.dumps({"version": self.version, "step": step,
                                 "parameters": self.bias.parameters(self.context)}) + "\n")
        return self.version

    # ---- main loop
    def _start(self) -> int:
        if os.path.exists(self.p_state):
            st = json.load(open(self.p_state))
            if self.resume_from is not None and st["step"] != self.resume_from:
                p = os.path.join(self.outdir, f"state_{self.resume_from}.json")
                if not os.path.exists(p):
                    raise FileNotFoundError(f"resume_from={self.resume_from}: {p} does not exist (newest is {st['step']})")
                newest = st["step"]
                st = json.load(open(p))
                self.log(f"resuming from the older checkpoint {self.resume_from} (newest {newest}); the newer "
                         "checkpoints belong to an abandoned timeline and are removed now")
                for f in os.listdir(self.outdir):  # review P1-4: never leave them for a later crash to resume from
                    for pre, suf in (("checkpoint_", ".chk"), ("state_", ".json")):
                        if f.startswith(pre) and f.endswith(suf) and f[len(pre):-len(suf)].isdigit() \
                                and int(f[len(pre):-len(suf)]) > self.resume_from:
                            os.remove(os.path.join(self.outdir, f))
                with open(self.p_state + ".tmp", "w") as fh:
                    json.dump(st, fh)
                os.replace(self.p_state + ".tmp", self.p_state)
            return self._resume(st)
        step = self._fresh(self.context.getStepCount())
        self._write_identity()
        return step

    def _resume(self, st: dict) -> int:
        self._check_identity()
        if st["cv_names"] != self.bias.cv_names:
            raise ValueError(f"{self.p_state}: CV columns {st['cv_names']} differ from this run's {self.bias.cv_names}")
        with open(os.path.join(self.outdir, st["checkpoint"]), "rb") as fh:
            self.context.loadCheckpoint(fh.read())
        if self.context.getStepCount() != st["step"]:
            raise RuntimeError(f"checkpoint step {self.context.getStepCount()} != state.json step {st['step']}")
        current = self.bias.parameters(self.context)
        diff = {g: v for g, v in st["parameters"].items() if current.get(g) != v}
        if diff:  # checkpoints carry parameters; only touch them if they disagree
            self.bias.set_parameters(self.context, diff)
        self.version, self.run_id = st["version"], st["run_id"]
        self.start_step = st.get("start_step", 0)
        self._truncate(st["step"], st["version"])
        self._traj_resume(st["step"])
        self.log(f"resumed run {self.run_id} at step {st['step']} (bias version {self.version}) from {st['checkpoint']}")
        return st["step"]

    def _fresh(self, step: int) -> int:
        self.start_step = step
        if self.config is not None:
            dump_config(self.config, os.path.join(self.outdir, "config.resolved.yaml"))
        with open(self.p_colvar, "w") as fh:
            fh.write("#! FIELDS step time_ps bias_version " + " ".join(self.bias.cv_names) + "\n")
        sched = self.bias.scheduled_values(step)  # schedule value at the first step is part of version 0
        if sched:
            self.bias.set_parameters(self.context, sched)
        self.version = 0
        with open(self.p_versions, "w") as fh:
            fh.write(json.dumps({"version": 0, "step": step, "parameters": self.bias.parameters(self.context)}) + "\n")
        self._append(self.p_colvar, self._row(step, self.version))
        self._traj_start(step)
        self.log(f"start run {self.run_id} at step {step}, segment {self.n} steps, params {self.bias.parameters(self.context)}")
        return step

    def _boundary(self, step: int) -> None:
        self._append(self.p_colvar, self._row(step, self.version))  # version that governed (step - n, step]
        self._traj_frame(step)
        self._commit_schedule(step)

    def run(self, total_steps: int) -> None:
        try:
            self._run(total_steps)
            self._join_writer()   # run() returns = the final checkpoint is on disk (as before)
        finally:
            self.close()

    def _advance(self, n: int) -> None:
        self.integrator.step(n)

    def _run(self, total_steps: int) -> None:
        step = self._start()
        t0, s0, seg = time.time(), step, 0
        while step < total_steps:
            # segments stay on the grid start_step + k * n: a short last segment (total not on the grid) is completed
            # by the next run() (review P1-1: otherwise later boundaries, e.g. MetaD's PACE, shift for good)
            n = min(self.n - (step - self.start_step) % self.n, total_steps - step)
            self._advance(n)
            step += n
            seg += 1
            if self.context.getStepCount() != step:
                raise RuntimeError(f"step count {self.context.getStepCount()} != expected {step}")
            self._boundary(step)
            if seg % self.checkpoint_every == 0 or step >= total_steps:
                self._checkpoint(step)
                rate = (step - s0) / max(time.time() - t0, 1e-9)
                self.log(f"step {step}/{total_steps}  version {self.version}  {rate:.0f} steps/s")
        if step == s0 and not os.path.exists(self.p_state):
            self._checkpoint(step)


class SidecarRunner(SegmentRunner):
    """SegmentRunner whose parameter updates come from a separate Sidecar process (Phase 2/3; docs/protocol.md,
    docs/physics_contract.md §4, §5). The local `update_schedule` evaluation of SegmentRunner is not used: the Sidecar
    method computes the targets (global parameters for path A, tables for path B MetaD).

    At every boundary b the CV sample (step, time, version used, CVs, update flag) is sent to the Sidecar. Update
    boundaries are the start of a fresh run and every update_stride-th segment boundary after it, counted in segments
    (so a start step that is not a multiple of n, or a short last segment, changes nothing); the counter is
    checkpointed.

    Commit point (lag):
      lag 0 (path A methods): the target computed from the sample at b is committed at b and governs (b, b + n].
      lag 1 (MetaD, decision D1 = PLUMED): the force at R_b still uses the old table (PLUMED adds hill b after the
              forces of step b), so the MD runs step(1) first and commits at b + 1; the hill of b governs from b + 1.
              The Sidecar works during that step.
      strict: at update boundaries the MD waits for RESULT(b) before the commit. Checkpoints wait for the Sidecar
              checkpoint at b (joint checkpoint).
      async:  the MD never waits at boundaries; it commits the newest RESULT received so far and records
              produced_at_step. Checkpoints persist the pending messages instead of waiting, unless the Sidecar is
              more than K = sidecar.max_lag_checkpoints checkpoints behind (backpressure, decision D4; default 1,
              None = no bound). A Sidecar gone for good stops the run at the next checkpoint (SidecarError).
    The start of a fresh run (READY + initial RESULT = version 0) and the end of the run (final Sidecar checkpoint)
    are sync points in both modes. Every wait is recorded in sidecar_sync.jsonl.

    Checkpoints (protocol esc.v2, decision D3): state.json carries the Sidecar state from CHECKPOINT_DONE, the active
    MetaD table, and a commit still pending at b + 1 (lag 1); the Sidecar keeps no files of its own that a resume needs.

    launch=True: the runner launches the Sidecar (sidecar.process.SidecarProcess; durable dir sidecar_outdir, default
    outdir/sidecar; work dir under sidecar_work_base, default /dev/shm) and relaunches it up to max_relaunches times if
    it exits. launch=False: connect to a Sidecar started elsewhere at `endpoint`.
    """

    def __init__(self, context: mm.Context, bias: PathABias, segment_steps: int, outdir: str, *, config: Config,
                 mode: str = "strict", run_id: str = "run", walker_id: int = 0, sidecar_outdir: str | None = None,
                 sidecar_work_base: str | None = None, endpoint: str | None = None, launch: bool = True,
                 max_relaunches: int = 3, wait_timeout_s: float | None = None, metad: PathBMetaD | None = None, **kw):
        opts0 = dict(config.extra.get("sidecar", {}) or {})
        n_walkers = int(opts0.get("walkers", 1))
        if n_walkers > 1:
            kw.setdefault("keep_checkpoints", 2)  # the launcher may resume every walker from the previous checkpoint
            # background checkpoint writing stays on (user 2026-11-06 "后台写就行"): when one walker fails the launcher
            # kills the others, whose newest background write may or may not have reached the disk; _checkpoint joins
            # the previous write before CHECKPOINT(c), so a common resume point always exists (it may be one earlier)
        super().__init__(context, bias, segment_steps, outdir, run_id=run_id, config=config, **kw)
        self.n_walkers = n_walkers
        lp = os.environ.get("OM_ES_LAUNCHER_PID")  # set by runtime.multiwalker: walkers stop if the launcher dies
        self.launcher_pid = int(lp) if lp and n_walkers > 1 else None
        if n_walkers > 1:
            if endpoint is None or launch:
                raise ValueError(f"{n_walkers} walkers share one Sidecar: it is started by the launcher "
                                 "(runtime.multiwalker); give endpoint= and launch=False")
            if not 0 <= int(walker_id) < n_walkers:
                raise ValueError(f"walker_id {walker_id} not in 0..{n_walkers - 1}")
        if mode not in ("strict", "async"):
            raise ValueError(f"mode {mode!r}: 'strict' or 'async'")
        opts = dict(config.extra.get("sidecar", {}) or {})
        self.mode, self.walker_id = mode, int(walker_id)
        self.update_stride = int(opts.get("update_stride", 1))
        self.max_lag = opts.get("max_lag_checkpoints", 1)  # backpressure (protocol §5); strict / several walkers: 0
        if self.max_lag is not None and (not isinstance(self.max_lag, int) or self.max_lag < 0):
            raise ValueError(f"sidecar.max_lag_checkpoints {self.max_lag!r}: an integer >= 0, or null for no bound")
        self.sidecar_outdir = sidecar_outdir or os.path.join(outdir, "sidecar")
        self.sidecar_work_base = sidecar_work_base
        self.endpoint, self.launch = endpoint, launch
        self.method_name = opts.get("method", "schedule")
        self.max_relaunches, self.wait_timeout_s = max_relaunches, wait_timeout_s
        self.p_sync = os.path.join(outdir, "sidecar_sync.jsonl")
        self.cv_units = [c.units for c in bias.cvs]
        self.metad = metad
        self.lag = 1 if metad is not None else 0
        self.aux = metad if metad is not None and hasattr(metad, "aux_from_state") else None
        if self.method_name == "string":  # restrained string (docs/design_string.md): metric at every readout, strict
            if mode != "strict":
                raise ValueError("sidecar method 'string' runs in strict mode only (every iteration waits for all images)")
            self.metric_source = bias
        if self.method_name in ("metad", "opes", "opes_explore", "pbmetad", "ves", "opes_expanded", "eabf") and metad is None:
            raise ValueError(f"sidecar method {self.method_name!r} needs the PathBMetaD force: "
                             "SidecarRunner(..., metad=PathBMetaD(...))")
        if metad is not None:
            sched = [b.name for b in self.bias.biases if b.update_schedule]
            if sched:
                raise ValueError(f"update_schedule of {sched} is not applied when the Sidecar runs method {metad.method!r} "
                                 "(one method per Sidecar); remove the schedule or run it separately")
            if isinstance(self.integrator, mm.CustomIntegrator):
                self.log("WARNING: the MetaD hill timing (D1) assumes forces are evaluated at the start of each step "
                         "(OpenMM's built-in integrators); check it for this CustomIntegrator")
            if self.method_name != metad.method:
                raise ValueError(f"a path B {metad.spec.kind} bias needs sidecar method {metad.method!r}, config has "
                                 f"{self.method_name!r}")
            pace = metad.spec.parameters["pace"]
            if pace != self.n * self.update_stride:
                raise ValueError(f"metad {metad.name}: pace {pace} != segment_steps {self.n} * update_stride "
                                 f"{self.update_stride} (hills are deposited at update boundaries)")
        self.client = self.process = None
        self.applied_step = None  # sample step of the last RESULT applied
        self.segment_index = 0    # segment boundaries since the start of the fresh run
        self.lag_pending = None   # lag 1: {"step": b, "update": bool, "update_id": int | None}, committed at b + 1
        self.ckpt_seqs = []       # (step, seq) of the CHECKPOINT messages not yet known to be covered (backpressure)
        self.ckpts_written = 0    # MD checkpoints written by this run() call
        self.wait_total = 0.0
        self._total = None

    def _identity_biases(self) -> list:
        out = list(self.bias.biases)
        if self.metad is not None:  # the table/extended bias (PathBMetaD or PathBEABF) is part of the identity
            out.append(self.metad.spec)
        return out

    def _connect(self) -> None:
        ep = self.endpoint or default_endpoint(self.run_id, self.walker_id)
        if self.launch:
            self.process = SidecarProcess(self.config, self.sidecar_outdir, ep, self.run_id, self.walker_id,
                                          work_base=self.sidecar_work_base)
        self.client = SidecarClient(ep, self.run_id, self.walker_id, cv_names=self.bias.cv_names, segment_steps=self.n,
                                    update_stride=self.update_stride, method=self.method_name,
                                    biases=[b.to_dict() for b in self.config.biases], mode=self.mode,
                                    process=self.process, max_relaunches=self.max_relaunches,
                                    wait_timeout_s=self.wait_timeout_s, log=self.log,
                                    shape={"checkpoint_every": self.checkpoint_every, "start_step": self.start_step,
                                           "total_steps": self._total} if self.n_walkers > 1 else None,
                                    parent_pid=self.launcher_pid)

    def _sync(self, step: int, what: str, wait_s: float, **extra) -> None:
        self.wait_total += wait_s
        self._append(self.p_sync, json.dumps({"step": step, "what": what, "wait_s": round(wait_s, 6),
                                              "incarnation": self.client.incarnation, **extra}) + "\n")

    def _send_sample(self, step: int, t: float, s, initial: bool, update: bool) -> None:
        extra = {"aux": {"lambda": [float(x) for x in self.last_aux]}} if self.aux is not None else {}
        if self.last_metric is not None:
            extra["metric"] = [[float(v) for v in row] for row in self.last_metric]
        self.client.send(P.CV_SAMPLE, step, sim_time_ps=float(t), bias_version_used=self.version,
                         cv=[float(x) for x in s], cv_units=self.cv_units, initial=initial, update=update, **extra)
        if TIMING and update:
            self._tm = {"step": step, "sample_sent": time.monotonic()}

    def _wait_result(self, step: int, sync_step: int | None = None) -> dict:
        tm = getattr(self, "_tm", None) if TIMING else None
        if tm is not None and tm["step"] == step:
            tm["wait_start"] = time.monotonic()
        w = self.client.wait(lambda: step in self.client.results, f"RESULT step {step}", want=("result", step))
        if tm is not None and tm["step"] == step:
            tm["result_in"] = time.monotonic()
        self._sync(step if sync_step is None else sync_step, "RESULT", w)
        return self.client.results[step]

    def _timing_commit(self, step: int) -> None:
        tm = getattr(self, "_tm", None)
        if tm is not None and tm["step"] == step and "result_in" in tm:
            tm["committed"] = time.monotonic()
            self._append(os.path.join(self.outdir, "md_timing.jsonl"), json.dumps(tm) + "\n")
            self._tm = None

    def _record_version(self, step: int, r: dict) -> None:
        rec = {"version": self.version, "step": step, "parameters": self.bias.parameters(self.context),
               "update_id": r["update_id"], "produced_at_step": r["step"]}
        if self.metad is not None:  # tables are too large for the version log; the Sidecar summary says what it is
            rec["tables"] = {self.metad.name: r.get("summary")}
        self._append(self.p_versions, json.dumps(rec) + "\n")
        self.client.send(P.COMMITTED, step, version=self.version, update_id=r["update_id"], produced_at_step=r["step"])

    def _set_target(self, params: dict) -> bool:
        """Set global parameters and tables that differ from the current ones; True if anything changed."""
        if not params:
            return False
        tname = self.metad.name if self.metad is not None else None
        changed = False
        current = self.bias.parameters(self.context)
        diff = {g: v for g, v in params.items() if g != tname and current[g] != v}
        if diff:
            self.bias.set_parameters(self.context, diff)
            changed = True
        if tname is not None and tname in params and params[tname] != self.metad.values:
            self.metad.set_values(self.context, params[tname])
            changed = True
        return changed

    def _apply(self, r: dict, step: int) -> None:
        self.applied_step = r["step"]
        for k in [k for k in self.client.results if k < r["step"]]:  # applied or superseded: drop (tables are big)
            del self.client.results[k]
        if self._set_target(r["parameters"]):
            self.version += 1
            self._record_version(step, r)

    # ---- SegmentRunner hooks
    def _fresh(self, step: int) -> int:
        self.start_step = step
        self._connect()
        if self.config is not None:
            dump_config(self.config, os.path.join(self.outdir, "config.resolved.yaml"))
        with open(self.p_colvar, "w") as fh:
            fh.write("#! FIELDS step time_ps bias_version " + " ".join(self.bias.cv_names + self._aux_names()) + "\n")
        open(self.p_sync, "w").close()
        self._sync(step, "READY", self.client.open(None, 0, 0, ()))
        s, t = self._readout()
        if self.metad is not None:
            self.metad.check_inside(s, step)
        self.version = 0
        self.segment_index = 0
        self.lag_pending = None
        self.ckpt_seqs, self.ckpts_written = [], 0
        self._send_sample(step, t, s, initial=True, update=True)
        r = self._wait_result(step)
        self._set_target(r["parameters"])
        self.applied_step = step
        with open(self.p_versions, "w"):
            pass
        self._record_version(step, r)  # version 0 = initial parameters incl. the Sidecar target at the start step
        self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))
        self._traj_start(step)
        if self.n_walkers > 1:  # every walker has a checkpoint from the start on (common resume point; review P2-5)
            self._checkpoint(step)
        self.log(f"start run {self.run_id} at step {step} with sidecar ({self.mode}), segment {self.n} steps, "
                 f"update_stride {self.update_stride}, commit lag {self.lag}, params {self.bias.parameters(self.context)}")
        return step

    def _resume(self, st: dict) -> int:
        if "sidecar" not in st:
            raise ValueError(f"{self.p_state} was not written by a SidecarRunner (no 'sidecar' block)")
        step = super()._resume(st)
        sc = st["sidecar"]
        if self.metad is not None:  # the active table is MD state: it is not in the OpenMM checkpoint
            self.metad.set_values(self.context, sc["tables"][self.metad.name])
        self._connect()
        self.applied_step = sc["applied_step"]
        self.segment_index = sc["segment_index"]
        self.lag_pending = sc.get("lag_pending")
        # checkpoints the Sidecar had not covered before the MD checkpoint still count for backpressure
        self.ckpt_seqs = [(m["step"], m["seq"]) for m in sc["pending"] if m["message"] == P.CHECKPOINT]
        self.ckpts_written = 0
        w = self.client.open(sc["ckpt_step"], sc["ckpt_seq"], sc["seq"], sc["pending"], resume_state=sc["state"])
        self._sync(step, "READY", w)
        # READY's target was put into client.results by the client. Strict only: in async (several walkers) the
        # update_id counts every walker's sample and is not reproducible per walker (review P1-1)
        lp = self.lag_pending
        if self.mode == "strict" and lp is not None and lp["update_id"] is not None \
                and lp["step"] in self.client.results \
                and self.client.results[lp["step"]]["update_id"] != lp["update_id"]:
            raise SidecarStateConflict(f"pending commit of step {lp['step']}: update_id {lp['update_id']} in the MD "
                                       f"checkpoint, the Sidecar state gives {self.client.results[lp['step']]['update_id']}")
        return step

    def _truncate(self, step: int, version: int) -> None:
        super()._truncate(step, version)
        if os.path.exists(self.p_sync):
            keep = [l for l in open(self.p_sync) if l.strip() and json.loads(l)["step"] <= step]
            open(self.p_sync, "w").writelines(keep)

    def _boundary(self, step: int) -> None:
        if self.launcher_pid is not None and not _pid_alive(self.launcher_pid):
            raise SidecarError(f"the launcher (pid {self.launcher_pid}) of the walkers is gone; stopping walker "
                               f"{self.walker_id} at step {step}")
        s, t = self._readout()
        if self.metad is not None:  # before anything is written or sent: the last checkpoint stays a clean resume point
            self.metad.check_inside(s, step)
        self._append(self.p_colvar, self._format_row(step, t, self.version, list(s) + list(self.last_aux)))  # version in force at R_step
        self._traj_frame(step)
        if (step - self.start_step) % self.n == 0:  # a boundary on the segment grid
            self.segment_index += 1
            update = self.segment_index % self.update_stride == 0
        else:  # the end of a short last segment (only at the end of a run)
            # MetaD deposits only on the PACE grid (PLUMED: step % PACE == 0); path A with stride 1 applies the
            # schedule at every boundary, like the local SegmentRunner
            update = self.lag == 0 and self.update_stride == 1
        self._send_sample(step, t, s, initial=False, update=update)
        if self.lag:  # committed at step + 1, after the force at R_step (see _advance)
            self.lag_pending = {"step": step, "update": update, "update_id": None}
            self.client.poll()
            return
        if self.mode == "strict":
            if update:
                self._apply(self._wait_result(step), step)
                if TIMING:
                    self._timing_commit(step)
            else:
                self.client.poll()
        else:
            self._commit_newest(step)

    def _aux_names(self) -> list:
        return list(self.aux.aux_names) if self.aux is not None else []

    def _commit_newest(self, step: int) -> None:
        self.client.poll()
        newer = [k for k in self.client.results if self.applied_step is None or k > self.applied_step]
        if newer:
            self._apply(self.client.results[max(newer)], step)

    def _advance(self, n: int) -> None:
        lp = self.lag_pending
        if lp is None:
            self.integrator.step(n)
            return
        b = lp["step"]
        self.integrator.step(1)  # force at R_b with the table in force before hill b (PLUMED order)
        if TIMING and getattr(self, "_tm", None) is not None and self._tm["step"] == b:
            self._tm["step1_returned"] = time.monotonic()
        if self.mode == "strict":
            if lp["update"]:
                self._apply(self._wait_result(b, sync_step=b + 1), b + 1)
                if TIMING:
                    self._timing_commit(b)
            else:
                self.client.poll()
        else:
            self._commit_newest(b + 1)
        self.lag_pending = None
        if n > 1:
            self.integrator.step(n - 1)

    def _checkpoint(self, step: int) -> None:
        final = self._total is not None and step >= self._total
        # the previous checkpoint is on disk before this one is announced: once the Sidecar's checkpoint `step` exists,
        # every walker has the previous one, as with synchronous writes (protocol §7 common resume point)
        self._join_writer()
        m = self.client.send(P.CHECKPOINT, step)
        self.ckpt_seqs.append((step, m["seq"]))
        # several walkers: async checkpoints are sync points too, so the walkers stay within one checkpoint interval
        # of each other (they keep two checkpoints) and the shared Sidecar never holds a walker for long (review P1-3)
        if self.mode == "strict" or self.n_walkers > 1 or (final and not self.client.gone):
            w = self.client.wait(lambda: step in self.client.done, f"CHECKPOINT_DONE step {step}",
                                 want=("done", step), allow_gone=self.mode == "async")
            self._sync(step, "CHECKPOINT_DONE", w)
        else:
            self.client.poll()
            self._backpressure(step)
        self.ckpt_seqs = [(s, q) for s, q in self.ckpt_seqs if q > self.client.sc_ckpt[1]]
        lp = self.lag_pending
        if self.mode == "strict" and lp is not None and lp["update"] and lp["step"] == step and step in self.client.results:
            lp["update_id"] = self.client.results[step]["update_id"]  # RESULT(b) precedes DONE(b) on the connection
        super()._checkpoint(step)
        self.ckpts_written += 1
        if self.client.gone:  # async only (strict raised when it happened); decision D4: stop with a bounded backlog
            self._join_writer()   # the checkpoint with the pending buffer is on disk before the error
            raise SidecarError(f"the sidecar is gone (relaunches used up); MD checkpoint written at step {step} with "
                               f"{len(self.client.pending)} pending messages (last sidecar checkpoint: step "
                               f"{self.client.sc_ckpt[0]}). Run the same command again to resume: a new sidecar "
                               f"receives the pending messages")

    def _backpressure(self, step: int) -> None:
        """async, one walker (protocol §5, decision D4): the Sidecar may lag at most K = max_lag_checkpoints MD
        checkpoints. Every queue (Sidecar lanes, sockets) lies inside the pending buffer, which then never exceeds
        (K + 1) checkpoint intervals of messages."""
        k = self.max_lag
        if k is None or self.client.gone or len(self.ckpt_seqs) <= k:
            return
        bstep, bseq = self.ckpt_seqs[-1 - k]
        if self.client.sc_ckpt[1] >= bseq:
            return
        n = len(self.client.pending)
        w = self.client.wait(lambda: self.client.sc_ckpt[1] >= bseq,
                             f"CHECKPOINT_DONE step {bstep} (backpressure: sidecar more than {k} checkpoints behind)",
                             want=("done", bstep), allow_gone=True)
        self._sync(step, "BACKPRESSURE", w, behind=bstep, pending=n)

    def _extra_state(self) -> dict:
        c = self.client
        sc = {"mode": self.mode, "ckpt_step": c.sc_ckpt[0], "ckpt_seq": c.sc_ckpt[1], "state": c.sc_state,
              "seq": c.seq, "pending": c.pending, "applied_step": self.applied_step, "incarnation": c.incarnation,
              "update_stride": self.update_stride, "segment_index": self.segment_index,
              "lag_pending": self.lag_pending}
        if self.metad is not None:
            sc["tables"] = {self.metad.name: self.metad.values}
        return {"sidecar": sc}

    def _run(self, total_steps: int) -> None:
        super()._run(total_steps)
        if self.client.pending and not self.ckpts_written and self.context.getStepCount() >= total_steps:
            # resumed at the last step with messages the Sidecar never checkpointed (e.g. it was gone, D4): the
            # replay happened in open(); a final joint checkpoint records it
            self._checkpoint(self.context.getStepCount())

    def run(self, total_steps: int) -> None:
        self._total = int(total_steps)
        ok = False
        try:
            self._run(total_steps)
            self._join_writer()   # the final checkpoint is on disk before the BYE (docs/design_async_checkpoint.md 4)
            ok = True
        finally:
            self.close()
            if self.client is not None:
                if ok:
                    self.client.bye()
                if self.process is not None:
                    self.process.stop() if ok else self.process.kill()
                self.client.close(2000 if ok else 0)  # let the BYE leave before the socket closes
                self.log(f"sidecar summary: waited {self.wait_total:.2f} s in total, {self.client.resyncs} resyncs, "
                         f"{self.client.relaunches} relaunches, gone={self.client.gone}")
