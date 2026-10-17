"""OpenMM TorchForce runtime.
  path A (v0.3 §4.1): one TorchForce = all CVs + all static / scheduled biases (PathABias);
  path B (v0.3 §4.2): MetaD = CustomCVForce over one TorchForce per CV + a periodic table (PathBMetaD), whose grid comes
          from the Sidecar's hills (method "metad") and is committed with updateParametersInContext.

  bias = PathABias(cvs, biases, system, topology)   # resolves atoms, builds + scripts the module, adds the TorchForce
  runner = SegmentRunner(context, bias, segment_steps=500, outdir="out/")
  runner.run(total_steps)                           # resumable: same call continues from the last checkpoint

  metad = PathBMetaD(bias, metad_spec, system)      # MetaD: also needs SidecarRunner(..., metad=metad), method metad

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
import os
import time

import numpy as np
import openmm as mm
import openmm.unit as u
import torch
from openmmtorch import TorchForce

from ..backends.torch import BiasModel, BiasSet, CVSet
from ..cv.selection import resolve
from ..sidecar.methods.metad import PlumedGrid
from ..sidecar.process import SidecarProcess
from ..spec.bias import STATIC_KINDS
from ..spec.config import Config, dump_config
from ..transport import protocol as P
from ..transport.zmq import default_endpoint
from .sidecar_client import SidecarClient, SidecarError, SidecarStateConflict
from .sidecar_client import _alive as _pid_alive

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


class PathBMetaD:
    """Path B (v0.3 §4.2, G0): CustomCVForce("metad_<bias>(cv_<cv1>, ...)") with one TorchForce per CV and a
    periodic Continuous{1,2,3}DFunction metad_<bias>. The table nodes are the PLUMED grid nodes of the Sidecar's
    MetaD grid (sidecar/methods/metad.py); OpenMM interpolates them with its periodic cubic spline (PLUMED uses its own
    Hermite form; the difference is quantified in tests/metad, v0.3 §7.2).

    Only periodic CVs with grid [-pi, pi] are supported: G0 validated periodic tables only.
    """

    def __init__(self, pa: PathABias, spec, system: mm.System, *, cuda_graphs: bool = True,
                 force_group: int | None = None):
        if spec.kind != "metad":
            raise ValueError(f"{spec.name}: not a metad bias")
        byname = {c.name: c for c in pa.cvs}
        self.spec, self.name, self.cv_names = spec, spec.name, list(spec.cvs)
        p = spec.parameters
        for i, cv in enumerate(self.cv_names):
            if byname[cv].period <= 0:
                raise NotImplementedError(f"metad {spec.name}: CV {cv} is not periodic; non-periodic path B tables "
                                          "are not validated yet (G0 covered periodic tables only)")
            if abs(p["grid_min"][i] + np.pi) > 1e-12 or abs(p["grid_max"][i] - np.pi) > 1e-12:
                raise ValueError(f"metad {spec.name}: periodic CV {cv} needs grid [-pi, pi] (as PLUMED)")
        self.grid_shape = PlumedGrid(p["grid_min"], p["grid_max"], p["grid_bin"], [True] * len(self.cv_names)).table_shape()
        self.values = [0.0] * int(np.prod(self.grid_shape))
        # prefixed names: CV / bias names must not collide with OpenMM expression built-ins (min, step, delta, ...)
        self.table_name = f"metad_{self.name}"
        self.cvforce = mm.CustomCVForce(f"{self.table_name}({','.join('cv_' + c for c in self.cv_names)})")
        self.cv_forces = []
        for cv in self.cv_names:
            spec_cv = byname[cv]
            subset = [byname[a] for a in spec_cv.parameters["args"]] + [spec_cv] if spec_cv.kind == "combine" else [spec_cv]
            mod = _OneCV(CVSet(subset, pa.masses, pa.use_pbc), len(subset) - 1)
            f = TorchForce(torch.jit.script(_wrapper_class(0, pa.use_pbc)(mod)))
            f.setUsesPeriodicBoundaryConditions(pa.use_pbc)
            if cuda_graphs:
                f.setProperty("useCUDAGraphs", "true")
            self.cvforce.addCollectiveVariable("cv_" + cv, f)
            self.cv_forces.append(f)
        self.table = self._make_table(self.values)
        self.cvforce.addTabulatedFunction(self.table_name, self.table)
        if force_group is not None:
            self.cvforce.setForceGroup(force_group)
        self.force_index = system.addForce(self.cvforce)

    def _limits(self):
        p = self.spec.parameters
        out = []
        for lo, hi in zip(p["grid_min"], p["grid_max"]):
            out += [float(lo), float(hi)]
        return out

    def _make_table(self, values):
        d, sh, lim = len(self.cv_names), self.grid_shape, self._limits()
        vals = [float(v) for v in values]
        if d == 1:
            return mm.Continuous1DFunction(vals, *lim, True)
        if d == 2:
            return mm.Continuous2DFunction(sh[0], sh[1], vals, *lim, True)
        return mm.Continuous3DFunction(sh[0], sh[1], sh[2], vals, *lim, True)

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


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class SegmentRunner:
    """Runs integrator.step(n) segments. At every boundary b (v0.3 §5.3 strict):
      1. reads the CVs (§5.5) and appends "step time_ps bias_version cv..." to colvar.dat, where bias_version is the
         parameter version that governed steps (b - n, b];
      2. applies scheduled parameter values for step b; if anything changed, commits it with setParameter and
         increments the version (monotonic integer, no hashes, v0.3 §6.1); every version is appended to
         bias_versions.jsonl with its step and full parameter set;
      3. every `checkpoint_every` segments and at the end: Context checkpoint + state.json (atomic).
    run(total_steps) is resumable: if outdir/state.json exists, the Context is restored from its checkpoint, colvar.dat
    and bias_versions.jsonl are truncated to the checkpoint, and the run continues to total_steps.
    """

    def __init__(self, context: mm.Context, bias: PathABias, segment_steps: int, outdir: str, *, run_id: str = "run",
                 checkpoint_every: int = 10, config: Config | None = None, log=None, keep_checkpoints: int = 1,
                 resume_from: int | None = None):
        """keep_checkpoints > 1: also keep state_<step>.json + checkpoint_<step>.chk of the last k checkpoints, and
        resume_from=<step> resumes from one of them instead of the newest (several walkers: the launcher resumes every
        walker from the newest checkpoint they all have)."""
        if segment_steps < 1:
            raise ValueError("segment_steps must be >= 1")
        self.context, self.bias, self.n = context, bias, int(segment_steps)
        self.integrator = context.getIntegrator()
        self.outdir, self.run_id, self.checkpoint_every = outdir, run_id, int(checkpoint_every)
        self.keep_checkpoints, self.resume_from = int(keep_checkpoints), resume_from
        self.config = config
        self.log = log or (lambda m: print(f"[{_now()}] {m}", flush=True))
        os.makedirs(outdir, exist_ok=True)
        self.p_state = os.path.join(outdir, "state.json")
        self.p_colvar = os.path.join(outdir, "colvar.dat")
        self.p_versions = os.path.join(outdir, "bias_versions.jsonl")
        self.version = 0
        self.start_step = None  # step of the fresh start; segment boundaries are start_step + k * n
        self._files = {}

    # ---- files (kept open during run(): re-opening per row costs ~20 ms on NFS)
    def _readout(self) -> tuple:
        """CV values (float64) and time (ps) at the current boundary (v0.3 §5.5)."""
        st = self.context.getState(getPositions=True)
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
        for fh in self._files.values():
            fh.close()
        self._files = {}

    def _truncate(self, step: int, version: int) -> None:
        if os.path.exists(self.p_colvar):
            keep = [l for l in open(self.p_colvar) if l.startswith("#") or int(l.split()[0]) <= step]
            open(self.p_colvar, "w").writelines(keep)
        if os.path.exists(self.p_versions):
            keep = [l for l in open(self.p_versions) if l.strip() and json.loads(l)["version"] <= version]
            open(self.p_versions, "w").writelines(keep)

    def _checkpoint(self, step: int) -> None:
        name = f"checkpoint_{step}.chk"
        with open(os.path.join(self.outdir, name + ".tmp"), "wb") as fh:
            fh.write(self.context.createCheckpoint())
        os.replace(os.path.join(self.outdir, name + ".tmp"), os.path.join(self.outdir, name))
        state = {"run_id": self.run_id, "step": step, "version": self.version, "segment_steps": self.n,
                 "start_step": self.start_step,
                 "parameters": self.bias.parameters(self.context), "cv_names": self.bias.cv_names, "checkpoint": name,
                 "written": _now(), **self._extra_state()}
        with open(self.p_state + ".tmp", "w") as fh:
            json.dump(state, fh, indent=1)
        os.replace(self.p_state + ".tmp", self.p_state)
        if self.keep_checkpoints > 1:
            with open(os.path.join(self.outdir, f"state_{step}.json.tmp"), "w") as fh:
                json.dump(state, fh, indent=1)
            os.replace(os.path.join(self.outdir, f"state_{step}.json.tmp"), os.path.join(self.outdir, f"state_{step}.json"))
        kept = sorted((int(f[11:-4]) for f in os.listdir(self.outdir) if f.startswith("checkpoint_") and f.endswith(".chk")
                       and f[11:-4].isdigit()), reverse=True)
        valid = [k for k in kept if k <= step]  # newer ones belong to a timeline abandoned by resume_from
        for old in kept:  # checkpoints written by this runner, beyond the newest keep_checkpoints (always keep `step`)
            if old != step and (old > step or valid.index(old) >= self.keep_checkpoints):
                for f in (f"checkpoint_{old}.chk", f"state_{old}.json"):
                    if os.path.exists(os.path.join(self.outdir, f)):
                        os.remove(os.path.join(self.outdir, f))

    def _extra_state(self) -> dict:
        return {}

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
                    json.dump(st, fh, indent=1)
                os.replace(self.p_state + ".tmp", self.p_state)
            return self._resume(st)
        return self._fresh(self.context.getStepCount())

    def _resume(self, st: dict) -> int:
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
        self.log(f"start run {self.run_id} at step {step}, segment {self.n} steps, params {self.bias.parameters(self.context)}")
        return step

    def _boundary(self, step: int) -> None:
        self._append(self.p_colvar, self._row(step, self.version))  # version that governed (step - n, step]
        self._commit_schedule(step)

    def run(self, total_steps: int) -> None:
        try:
            self._run(total_steps)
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
              produced_at_step. Checkpoints persist the pending messages instead of waiting.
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
        self.sidecar_outdir = sidecar_outdir or os.path.join(outdir, "sidecar")
        self.sidecar_work_base = sidecar_work_base
        self.endpoint, self.launch = endpoint, launch
        self.method_name = opts.get("method", "schedule")
        self.max_relaunches, self.wait_timeout_s = max_relaunches, wait_timeout_s
        self.p_sync = os.path.join(outdir, "sidecar_sync.jsonl")
        self.cv_units = [c.units for c in bias.cvs]
        self.metad = metad
        self.lag = 1 if metad is not None else 0
        if self.method_name == "metad" and metad is None:
            raise ValueError("sidecar method 'metad' needs the PathBMetaD force: SidecarRunner(..., metad=PathBMetaD(...))")
        if metad is not None:
            sched = [b.name for b in self.bias.biases if b.update_schedule]
            if sched:
                raise ValueError(f"update_schedule of {sched} is not applied when the Sidecar runs method 'metad' "
                                 "(one method per Sidecar); remove the schedule or run it separately")
            if isinstance(self.integrator, mm.CustomIntegrator):
                self.log("WARNING: the MetaD hill timing (D1) assumes forces are evaluated at the start of each step "
                         "(OpenMM's built-in integrators); check it for this CustomIntegrator")
            if self.method_name != "metad":
                raise ValueError(f"a path B MetaD bias needs sidecar method 'metad', config has {self.method_name!r}")
            pace = metad.spec.parameters["pace"]
            if pace != self.n * self.update_stride:
                raise ValueError(f"metad {metad.name}: pace {pace} != segment_steps {self.n} * update_stride "
                                 f"{self.update_stride} (hills are deposited at update boundaries)")
        self.client = self.process = None
        self.applied_step = None  # sample step of the last RESULT applied
        self.segment_index = 0    # segment boundaries since the start of the fresh run
        self.lag_pending = None   # lag 1: {"step": b, "update": bool, "update_id": int | None}, committed at b + 1
        self.wait_total = 0.0
        self._total = None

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

    def _sync(self, step: int, what: str, wait_s: float) -> None:
        self.wait_total += wait_s
        self._append(self.p_sync, json.dumps({"step": step, "what": what, "wait_s": round(wait_s, 6),
                                              "incarnation": self.client.incarnation}) + "\n")

    def _send_sample(self, step: int, t: float, s, initial: bool, update: bool) -> None:
        self.client.send(P.CV_SAMPLE, step, sim_time_ps=float(t), bias_version_used=self.version,
                         cv=[float(x) for x in s], cv_units=self.cv_units, initial=initial, update=update)

    def _wait_result(self, step: int, sync_step: int | None = None) -> dict:
        w = self.client.wait(lambda: step in self.client.results, f"RESULT step {step}", want=("result", step))
        self._sync(step if sync_step is None else sync_step, "RESULT", w)
        return self.client.results[step]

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
            fh.write("#! FIELDS step time_ps bias_version " + " ".join(self.bias.cv_names) + "\n")
        open(self.p_sync, "w").close()
        self._sync(step, "READY", self.client.open(None, 0, 0, ()))
        s, t = self._readout()
        self.version = 0
        self.segment_index = 0
        self.lag_pending = None
        self._send_sample(step, t, s, initial=True, update=True)
        r = self._wait_result(step)
        self._set_target(r["parameters"])
        self.applied_step = step
        with open(self.p_versions, "w"):
            pass
        self._record_version(step, r)  # version 0 = initial parameters incl. the Sidecar target at the start step
        self._append(self.p_colvar, self._format_row(step, t, self.version, s))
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
        self._append(self.p_colvar, self._format_row(step, t, self.version, s))  # version in force at R_step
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
            else:
                self.client.poll()
        else:
            self._commit_newest(step)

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
        if self.mode == "strict":
            if lp["update"]:
                self._apply(self._wait_result(b, sync_step=b + 1), b + 1)
            else:
                self.client.poll()
        else:
            self._commit_newest(b + 1)
        self.lag_pending = None
        if n > 1:
            self.integrator.step(n - 1)

    def _checkpoint(self, step: int) -> None:
        final = self._total is not None and step >= self._total
        self.client.send(P.CHECKPOINT, step)
        # several walkers: async checkpoints are sync points too, so the walkers stay within one checkpoint interval
        # of each other (they keep two checkpoints) and the shared Sidecar never holds a walker for long (review P1-3)
        if self.mode == "strict" or self.n_walkers > 1 or (final and not self.client.gone):
            w = self.client.wait(lambda: step in self.client.done, f"CHECKPOINT_DONE step {step}",
                                 want=("done", step), allow_gone=self.mode == "async")
            self._sync(step, "CHECKPOINT_DONE", w)
        else:
            self.client.poll()
        lp = self.lag_pending
        if self.mode == "strict" and lp is not None and lp["update"] and lp["step"] == step and step in self.client.results:
            lp["update_id"] = self.client.results[step]["update_id"]  # RESULT(b) precedes DONE(b) on the connection
        if final and self.client.gone:
            self.log(f"WARNING sidecar gone: its last checkpoint is step {self.client.sc_ckpt[0]}; "
                     f"{len(self.client.pending)} pending messages kept in state.json")
        super()._checkpoint(step)

    def _extra_state(self) -> dict:
        c = self.client
        sc = {"mode": self.mode, "ckpt_step": c.sc_ckpt[0], "ckpt_seq": c.sc_ckpt[1], "state": c.sc_state,
              "seq": c.seq, "pending": c.pending, "applied_step": self.applied_step, "incarnation": c.incarnation,
              "update_stride": self.update_stride, "segment_index": self.segment_index,
              "lag_pending": self.lag_pending}
        if self.metad is not None:
            sc["tables"] = {self.metad.name: self.metad.values}
        return {"sidecar": sc}

    def run(self, total_steps: int) -> None:
        self._total = int(total_steps)
        ok = False
        try:
            self._run(total_steps)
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
