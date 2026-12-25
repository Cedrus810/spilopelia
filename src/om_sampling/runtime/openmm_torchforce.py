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
from ..cv.selection import combine_closure, resolve
from ..sidecar.methods.metad import KB_PLUMED, CVOutsideGridError, PlumedGrid
from ..sidecar.process import SidecarProcess
from ..spec.bias import STATIC_KINDS, TABLE_KINDS
from ..spec.config import Config, dump_config
from ..spec.cv import DERIVED_KINDS, MODEL_KINDS, TERMINAL_KINDS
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


def _fill_dipole_charges(cvs, system) -> list:
    """dipole / dhenergy CVs without "charges" (spec/cv.py): the System's NonbondedForce charges of their atoms (e)."""
    import dataclasses
    need = [c for c in cvs if c.kind in ("dipole", "dhenergy") and c.parameters.get("charges") is None]
    if not need:
        return cvs
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nb) != 1:
        raise ValueError(f"dipole / dhenergy CVs {[c.name for c in need]}: no charges given and the System has {len(nb)} "
                         "NonbondedForce(s) (need exactly one to read charges from)")
    q = [nb[0].getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in range(system.getNumParticles())]
    flat = lambda c: [a for g in c.atoms for a in g] if c.kind == "dhenergy" else list(c.atoms)   # noqa: E731
    return [dataclasses.replace(c, parameters=dict(c.parameters, charges=[q[a] for a in flat(c)]))
            if c in need else c for c in cvs]


class PathABias:
    """Builds the path A TorchForce for a set of CVs and the static biases (harmonic / walls) and adds it to `system`.
    Biases of other kinds (metad) are ignored here (path B: PathBMetaD). Without static biases no force is added; the
    object still provides the §5.5 CV readout.

    Attributes: force (TorchForce or None), cvs (resolved CVSpecs), biases (static), param_names (global parameters,
    forward order), use_pbc, masses, readout (scripted float64 CVSet for §5.5 CV readout).
    """

    def __init__(self, cvs, biases, system: mm.System, topology=None, *, cuda_graphs: bool = True,
                 force_group: int | None = None, readout_device: str | None = None, add_to_system: bool = True):
        self.cvs = _fill_dipole_charges(resolve(cvs, topology, system.getNumParticles()), system)
        self.biases = [b for b in biases if b.kind in STATIC_KINDS]
        names = {c.name for c in self.cvs}
        for b in self.biases:
            if set(b.cvs) - names:
                raise ValueError(f"bias {b.name}: unknown CVs {sorted(set(b.cvs) - names)}")
        self.use_pbc = bool(system.usesPeriodicBoundaryConditions())
        if not self.use_pbc and any(c.kind == "cell" for c in self.cvs):
            raise ValueError(f"cell CVs {[c.name for c in self.cvs if c.kind == 'cell']} need a periodic System")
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
    # a combine needs every CV it depends on, transitively (nested combine, docs/design_cvgraph.md S6); last = itself.
    # A model CV likewise (its args and their closures; 2026-12-16, TODOLIST 1215 H76: before, a path B bias on a model
    # CV failed with a KeyError for its arguments)
    subset = ([byname[a] for a in combine_closure(cv, byname)] + [spec_cv]) \
        if spec_cv.kind in DERIVED_KINDS or spec_cv.kind in TERMINAL_KINDS else [spec_cv]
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


class PathBLowRank:
    """Path B for lowrank_opes (docs/design_lowrank_opes.md §3.3 M3, 2026-12-07; Sidecar method "lowrank_opes"):
    one TorchForce per CV in a CustomCVForce whose energy is the Sidecar's model,

        V = on * kT (1 - 1/gamma) ln(sum_r pi_r prod_j g_rj(z_{k(r), j}) / Z + eps),
        z_kj = sum_i Q_k[i, j] (cv_i / scale_i - mu_k[i]),

    with every 1D factor g_rj tabulated (Continuous1DFunction, TABLE_N nodes on the basis range +- 4 widths, argument
    clamped) from the committed weights, and Q, mu, pi, Z, on as global parameters. The committed target is the
    Sidecar's dict {mu, Q, pi, w, zed, fitted}; `values` holds it (ndarrays: binary frames / npz, C1 / C2)."""

    method = "lowrank_opes"
    TABLE_N = 1001

    def __init__(self, pa: PathABias, spec, system: mm.System, *, cuda_graphs: bool = True,
                 force_group: int | None = None):
        from ..sidecar.methods.lowrank_opes import lowrank_constants
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        self.cv_index = [pa.cv_names.index(cv) for cv in self.cv_names]
        byname = {c.name: c for c in pa.cvs}
        p = spec.parameters
        c = lowrank_constants(p)
        d, R, K = len(self.cv_names), int(p["rank"]), int(p["clusters"])
        self.d, self.R, self.K = d, R, K
        self.cl = np.repeat(np.arange(K), R // K)
        self.c = np.linspace(p["basis_lo"], p["basis_hi"], int(p["basis_n"]))
        self.h = float(p["basis_width"])
        self.per = [byname[cv].period > 0 for cv in self.cv_names]      # periodic: angle, periodic basis, not rotated
        self.ni = [i for i in range(d) if not self.per[i]]
        sub = p.get("subspace")              # subspace mode: the factors are dz projections of the CVs (Q dn x dz)
        if sub is not None and any(self.per):
            raise ValueError(f"lowrank_opes {self.name}: subspace needs non-periodic CVs only")
        self.dz = len(self.ni) if sub is None else int(sub)
        self.fper = list(self.per) if sub is None else [False] * self.dz   # per factor: angle?
        self.fcol = ([self.ni.index(j) if not self.per[j] else -1 for j in range(d)] if sub is None
                     else list(range(self.dz)))                         # per factor: column of Q_k (-1: angle)
        self.fcv = list(range(d)) if sub is None else [-1] * self.dz      # per angle factor: its CV
        self.nf = len(self.fper)
        nb = int(p["basis_n"])
        self.cp = -np.pi + 2 * np.pi * np.arange(nb) / nb
        self.hp = 2 * np.pi / nb
        self.ztp = np.linspace(-np.pi, np.pi, self.TABLE_N)
        self.zlo, self.zhi = float(p["basis_lo"]) - 4 * self.h, float(p["basis_hi"]) + 4 * self.h
        self.zt = np.linspace(self.zlo, self.zhi, self.TABLE_N)
        pre = f"lr{self.name}"
        self.gp = pre
        m = 8 * math.ulp(max(abs(self.zlo), abs(self.zhi)))
        defs = [f"u{i} = cv_{cv} / {float(p['scale'][i])!r}" for i, cv in enumerate(self.cv_names) if not self.per[i]]
        for k in range(K):
            for f in range(self.nf):
                if self.fper[f]:
                    defs.append(f"z{k}_{f} = cv_{self.cv_names[self.fcv[f]]}")
                else:
                    jj = self.fcol[f]
                    terms = " + ".join(f"{pre}Q{k}_{ii}_{jj}*(u{i} - {pre}mu{k}_{ii})" for ii, i in enumerate(self.ni))
                    defs.append(f"z{k}_{f} = min(max({terms}, {self.zlo + m!r}), {self.zhi - m!r})")
        prods = []
        for r in range(R):
            k = int(self.cl[r])
            prods.append(f"{pre}pi{r}*" + "*".join(f"{pre}g{r}_{f}(z{k}_{f})" for f in range(self.nf)))
        expr = (f"{pre}on * {c['kbt'] * c['pref']!r} * log(psum / {pre}zed + {c['eps']!r}); "
                f"psum = {' + '.join(prods)}; " + "; ".join(reversed(defs)))
        self.cvforce = mm.CustomCVForce(expr)
        self.cv_forces = []
        for cv in self.cv_names:
            f = self._cv_force(pa, byname, cv, cuda_graphs)
            self.cvforce.addCollectiveVariable("cv_" + cv, f)
            self.cv_forces.append(f)
        self._extra_cvs()
        dn = len(self.ni)
        self.values = {"mu": np.zeros((K, dn)), "Q": np.repeat(np.eye(dn)[None, :, :self.dz], K, axis=0),
                       "pi": np.full(R, 1.0 / R), "w": np.full((R, self.nf, len(self.c)), 1.0 / len(self.c)),
                       "zed": 1.0, "fitted": False}
        for name, v in self._globals(self.values).items():
            self.cvforce.addGlobalParameter(name, v)
        self.tables = {}
        for r, j, vals in self._factor_tables(self.values["w"]):
            t = (mm.Continuous1DFunction(vals, -np.pi, np.pi, True) if self.fper[j] else
                 mm.Continuous1DFunction(vals, self.zlo, self.zhi, False))
            self.cvforce.addTabulatedFunction(f"{pre}g{r}_{j}", t)
            self.tables[(r, j)] = t
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    def _cv_force(self, pa, byname, cv, cuda_graphs):
        return _cv_torchforce(pa, byname, cv, cuda_graphs)

    def _extra_cvs(self) -> None:
        pass

    def _globals(self, v) -> dict:
        pre, out = self.gp, {}
        mu, Q = np.asarray(v["mu"]), np.asarray(v["Q"])
        dn = len(self.ni)
        for k in range(self.K):
            for i in range(dn):
                out[f"{pre}mu{k}_{i}"] = float(mu[k, i])
                for j in range(self.dz):
                    out[f"{pre}Q{k}_{i}_{j}"] = float(Q[k, i, j])
        for r, x in enumerate(np.asarray(v["pi"])):
            out[f"{pre}pi{r}"] = float(x)
        out[f"{pre}zed"] = float(v["zed"])
        out[f"{pre}on"] = 1.0 if v["fitted"] else 0.0
        return out

    def _factor_tables(self, w):
        x = (self.zt[:, None] - self.c[None, :]) / self.h
        phi = np.exp(-0.5 * x * x) / (self.h * math.sqrt(2 * math.pi))     # (TABLE_N, NB)
        phip = 0.0
        for mimg in (-1, 0, 1):                                           # wrapped basis (the Sidecar's images)
            x = (self.ztp[:, None] + 2 * np.pi * mimg - self.cp[None, :]) / self.hp
            phip = phip + np.exp(-0.5 * x * x) / (self.hp * math.sqrt(2 * math.pi))
        w = np.asarray(w)
        for r in range(self.R):
            for j in range(self.nf):
                if self.fper[j]:
                    vals = w[r, j] @ phip.T
                    vals[-1] = vals[0]                                    # periodic table: equal ends
                else:
                    vals = w[r, j] @ phi.T
                yield r, j, [float(y) for y in vals]

    def set_values(self, context: mm.Context, values) -> None:
        """Commit a new model (only between step() calls)."""
        for name, v in self._globals(values).items():
            context.setParameter(name, v)
        for r, j, vals in self._factor_tables(values["w"]):
            if self.fper[j]:
                self.tables[(r, j)].setFunctionParameters(vals, -np.pi, np.pi)
            else:
                self.tables[(r, j)].setFunctionParameters(vals, self.zlo, self.zhi)
        self.cvforce.updateParametersInContext(context)
        self.values = values

    def cv_values(self, context: mm.Context) -> np.ndarray:
        return np.array(self.cvforce.getCollectiveVariableValues(context))[:self.d]

    def check_inside(self, s, step: int) -> None:
        pass   # no grid: the model is defined everywhere


class PathBLowRankMolink(PathBLowRank):
    """PathBLowRank on the MOLINK leg (2026-12-09): each CV is a MOLINKForce whose energy is its value (module 0.8.23
    linear term, molink_force.cv_value_force) instead of a TorchForce; plus one empty periodic collective variable
    when the System is periodic (molink_force.periodic_marker). Same expression, tables and globals. `pa` is the
    PathAMolink of the run."""

    def _cv_force(self, pa, byname, cv, cuda_graphs):
        from .molink_force import cv_value_force
        self._use_pbc = pa.use_pbc
        return cv_value_force(pa, byname, cv, f"{self.gp}v{len(self.cv_forces)}")

    def _extra_cvs(self) -> None:
        if self._use_pbc:
            from .molink_force import periodic_marker
            self.cvforce.addCollectiveVariable(f"{self.gp}pbc", periodic_marker())


class PathBMulti:
    """Composite (docs/design_multibias.md §2, Sidecar method "composite"): K single-table path B forces (PathBMetaD on
    the TorchForce leg, PathBMolink on the MOLINK leg, one table each; M4: the CVs are evaluated once per component),
    V_total = sum_k V_k. The runner sees K tables {component name: values}; check_inside checks every component."""

    method = "composite"

    def __init__(self, components):
        self.components = list(components)
        if not self.components:
            raise ValueError("PathBMulti needs at least one component")
        bad = [f"{c.name} ({c.method})" for c in self.components if c.method not in ("metad", "opes")]
        if bad:
            raise ValueError(f"composite components can be metad / opes_metad in this version, got {bad}")
        self.names = [c.name for c in self.components]
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"composite components need distinct bias names, got {self.names}")
        self.name = "+".join(self.names)
        self.specs = [c.spec for c in self.components]

    def component(self, name: str):
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(f"no table {name!r} in this run (tables: {self.names})")

    def check_inside(self, s, step: int) -> None:
        for c in self.components:
            c.check_inside(s, step)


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


# ---- runners (R5 / R2, docs/plan_r5_runtime_switch.md; user 2026-11-20 "R2 做了"). The segment loop and the Sidecar
# runner are molink.runtime.segment / sidecar_runner (extracted from this file on 2026-11-18, molink/runtime/EXTRACTION.md;
# the old code is in git). They take the bias through four interfaces (molink/runtime/interfaces.py: Readout /
# CommitTarget / Identity / LocalSchedule) and the method through a MethodSpec. The classes below keep the openmm-ES call
# signatures (SegmentRunner(context, bias, n, outdir, ...), SidecarRunner(..., config=, metad=)) and build those objects
# from PathABias (+ the table / extended force: PathBMetaD, PathBPBMetaD, PathBEABF, PathBMolink, ...). File formats,
# identity.json and messages are unchanged (identity: the molink_merged_force platform field, added here on 11-20 after
# the extraction snapshot, is kept by _ESIdentity._platform_identity).
from molink.runtime import segment as _mseg  # noqa: E402
from molink.runtime import sidecar_runner as _msr  # noqa: E402
from molink.runtime.interfaces import MethodSpec  # noqa: E402
from molink.runtime.segment import _named_diffs, _now, _trajectory_spec  # noqa: E402,F401  (old module-level helpers)

TABLE_METHODS = ("metad", "opes", "opes_explore", "pbmetad", "ves", "opes_expanded", "eabf", "composite", "lowrank_opes", "opes_kernels")  # need metad=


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


class _BiasReadout:
    """Readout: the CVs of the path A force (PathABias / PathAMolink) read from a State. aux (eABF lambda) and metric
    (string) are set on the runner directly, as before, so they are not exposed here."""

    def __init__(self, bias):
        self.bias = bias
        self.cv_names = bias.cv_names
        self.cv_units = [c.units for c in bias.cvs]

    def values_from_state(self, st):
        return self.bias.cv_values_from_state(st)


class _BiasTarget:
    """CommitTarget: global parameters of the path A force, plus the table of the path B force (metad=) if any."""

    def __init__(self, bias, metad=None):
        self.bias, self.metad = bias, metad
        self.force_backend = getattr(bias, "backend", "torch")

    @property
    def tables(self) -> dict:
        if self.metad is None:
            return {}
        comps = getattr(self.metad, "components", None)
        if comps is not None:   # composite (PathBMulti): one table per component
            return {c.name: c.values for c in comps}
        return {self.metad.name: self.metad.values}

    def parameters(self, context) -> dict:
        return self.bias.parameters(context)

    def set_parameters(self, context, values: dict) -> None:
        self.bias.set_parameters(context, values)

    def set_table(self, context, name: str, values) -> None:
        if self.metad is not None and getattr(self.metad, "components", None) is not None:
            self.metad.component(name).set_values(context, values)
            return
        if self.metad is None or name != self.metad.name:
            raise KeyError(f"no table {name!r} in this run (tables: {sorted(self.tables)})")
        self.metad.set_values(context, values)


class _BiasIdentity:
    """Identity: the cvs / biases sections of identity.json (T7), as _identity built them before R2."""

    def __init__(self, bias, metad=None, frozen=None):
        self.bias, self.metad = bias, metad
        self.frozen = dict(frozen or {})   # composite: {component: frozen_after_step} (only when set: old ids unchanged)

    def identity_sections(self) -> dict:
        biases = list(self.bias.biases)
        if self.metad is not None:  # the table/extended bias (PathBMetaD, PathBEABF, ...) is part of the identity
            comps = getattr(self.metad, "components", None)
            biases += [c.spec for c in comps] if comps is not None else [self.metad.spec]
        biases += [t.spec for t in getattr(self.bias, "kernel_tables", ())]   # fixed tables (their arrays: api._fixed_table)
        out = {b.name: _bias_identity(b) for b in biases}
        for name, n in self.frozen.items():
            out[name] = dict(out[name], frozen_after_step=n)
        # design_opes_gpu_table.md D3: an OPES table computed on the GPU (rounding-level different from the host one)
        # is part of the identity; recorded only when on, so other identities are unchanged
        if self.metad is not None:
            for m in (getattr(self.metad, "components", None) or [self.metad]):
                if getattr(m, "opes_gpu", False):
                    out[m.name] = dict(out[m.name], gpu_table=True)
        return {"cvs": {c.name: _cv_identity(c) for c in self.bias.cvs}, "biases": out}


class _BiasSchedule:
    """LocalSchedule: the update_schedule of the static biases (path A without a Sidecar)."""

    def __init__(self, bias):
        self.bias = bias

    def values(self, step: int) -> dict:
        return self.bias.scheduled_values(step)


class _ESIdentity:
    """Platform section additions of openmm-ES (after the 2026-11-18 extraction snapshot)."""

    def _platform_identity(self) -> dict:
        out = super()._platform_identity()
        if getattr(self.bias, "merged", False):   # CVGraph S1 (docs/design_cvgraph.md CG3): static terms in the table's
            out["molink_merged_force"] = True     # module; only when merged, so older identities stay valid
        if getattr(self.bias, "composite_one_force", False):   # 2026-12-24: composite's modules on one MOLINKForce, same rule
            out["molink_composite_one_force"] = True
        return out


class SegmentRunner(_ESIdentity, _mseg.SegmentRunner):
    """Segment loop (molink.runtime.segment.SegmentRunner; behaviour, files and resume policy unchanged) driven by a
    path A force: SegmentRunner(context, bias, segment_steps, outdir, *, run_id, checkpoint_every, config, log,
    keep_checkpoints, resume_from, allow_platform_change, allow_legacy_resume, trajectory, async_checkpoint).
    Boundaries: colvar.dat row, the bias's update_schedule committed (bias_versions.jsonl), checkpoints + state.json
    (async by default, docs/design_async_checkpoint.md), identity.json (docs/design_v1_tool.md §3)."""

    def __init__(self, context: mm.Context, bias, segment_steps: int, outdir: str, **kw):
        self.bias, self.metad = bias, None
        super().__init__(context, _BiasTarget(bias), _BiasReadout(bias), _BiasIdentity(bias), segment_steps, outdir,
                         local_schedule=_BiasSchedule(bias), **kw)


class SidecarRunner(_ESIdentity, _msr.SidecarRunner):
    """molink.runtime.sidecar_runner.SidecarRunner (docs/protocol.md, docs/physics_contract.md §4, §5; lag 0 / 1,
    strict / async, joint checkpoints, launch / relaunch) with the openmm-ES method wiring:
      * metad= the path B force of a table / extended method (PathBMetaD, PathBPBMetaD, PathBEABF, the MOLINK legs):
        lag 1 (D1), its table in CommitTarget.tables / state.json, check_inside at every boundary, pace == n *
        update_stride, the bias spec in identity.json;
      * string: strict only, the metric of the path A force read with the CVs;
      * eABF: the extended force's lambda read with the CVs (aux).
    The Sidecar's config.yaml is sidecar.process.WorkerConfig(config) (molink worker keys); config.resolved.yaml is
    the config as given."""

    def __init__(self, context: mm.Context, bias, segment_steps: int, outdir: str, *, config: Config,
                 mode: str = "strict", metad=None, **kw):
        method = dict(config.extra.get("sidecar", {}) or {}).get("method", "schedule")
        if method == "string" and mode != "strict":  # restrained string (docs/design_string.md): every iteration waits
            raise ValueError("sidecar method 'string' runs in strict mode only (every iteration waits for all images)")
        if method in TABLE_METHODS and metad is None:
            raise ValueError(f"sidecar method {method!r} needs the PathBMetaD force: "
                             "SidecarRunner(..., metad=PathBMetaD(...))")
        spec = MethodSpec(name=method, modes=("strict",) if method == "string" else ("strict", "async"))
        if metad is not None:
            sched = [b.name for b in bias.biases if b.update_schedule]
            if sched:
                raise ValueError(f"update_schedule of {sched} is not applied when the Sidecar runs method {metad.method!r} "
                                 "(one method per Sidecar); remove the schedule or run it separately")
            comps = getattr(metad, "components", None)   # composite (PathBMulti, docs/design_multibias.md §2)
            if method != metad.method:
                what = "composite (several table biases)" if comps is not None else f"path B {metad.spec.kind}"
                raise ValueError(f"a {what} bias needs sidecar method {metad.method!r}, config has {method!r}")
            paces = {c.name: c.spec.parameters["pace"] for c in (comps if comps is not None else [metad])}

            def pace_rule(n, stride):
                for name, pace in paces.items():
                    if comps is None and pace != n * stride:
                        raise ValueError(f"metad {name}: pace {pace} != segment_steps {n} * update_stride "
                                         f"{stride} (hills are deposited at update boundaries)")
                    if comps is not None and pace % (n * stride) != 0:
                        raise ValueError(f"composite component {name}: pace {pace} is not a multiple of segment_steps "
                                         f"{n} * update_stride {stride} (each component deposits at update boundaries "
                                         "that are multiples of its pace)")
            summ = (lambda r: r.get("summary")) if comps is not None else (lambda r: {metad.name: r.get("summary")})
            spec = MethodSpec(name=method, lag=1, modes=spec.modes, update_stride_rule=pace_rule,
                              boundary_check=metad.check_inside, version_summary=summ)
        frozen = {}
        if metad is not None and getattr(metad, "components", None) is not None:
            from ..sidecar.methods.composite import frozen_steps
            frozen = frozen_steps(config)          # validated here too, before the Sidecar starts
        self.bias, self.metad = bias, metad
        super().__init__(context, _BiasTarget(bias, metad), _BiasReadout(bias), _BiasIdentity(bias, metad, frozen),
                         segment_steps, outdir, spec=spec, config=config, mode=mode, **kw)
        self.aux = metad if metad is not None and hasattr(metad, "aux_from_state") else None
        self.metric_source = bias if method == "string" else None

    def _connect(self) -> None:
        """The launched Sidecar gets WorkerConfig(config) (cv_names / cv_periods / method_factory for the molink
        worker); self.config stays the user's Config (HELLO biases, config.resolved.yaml)."""
        from ..sidecar.process import WorkerConfig
        cfg = self.config
        self.config = WorkerConfig(cfg)
        try:
            super()._connect()
        finally:
            self.config = cfg
