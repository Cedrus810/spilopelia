"""Unified entry `api.Job` — one way to run static / MetaD / OPES / eABF sampling on a user System
(docs/design_v1_tool.md §2, decisions T1–T6; run provenance T9; nothing here was in any earlier release).

    from om_sampling.runtime import api
    job = api.Job.from_config("config.yaml", system=system, topology=topology,    # or a registered loader (T3)
                              positions=positions, box=box, outdir="runs/x",
                              platform="CUDA", precision="mixed", cuda_graphs=True,
                              seed=20261025)                                      # derived per walker (T4)
    job.run(steps)                # rerunning the same command resumes / extends (the runners' semantics)

Config keys (T6): the `run:` block accepts exactly platform, precision, cuda_graphs, mode (strict | async),
segment_steps, checkpoint_every, steps, temperature_K, friction_per_ps, timestep_ps, seed, minimize, trajectory,
async_checkpoint (default true: checkpoint files written by a background thread, docs/design_async_checkpoint.md),
hydration_neighbor_list / steinhardt_neighbor_list (default false; MOLINK only, refused with force_backend torch; the
MOLINK modules take those CVs' pairs from molink's neighbor lists - same numbers as all pairs, so they are recorded in
run.json but not part of the run identity; needs molink's np- build; docs/design_api_neighbor_list.md, user N1 = (a)),
force_backend (torch | molink, default torch; molink = the MOLINK leg, docs/design_molink_leg.md: static biases, metad /
opes_metad / opes_explore / ves / opes_expanded tables, pbmetad (module 0.8.7) and eabf (M1, M2a, M2b), CVs of the module's kinds; needs OM_ES_MOLINK_BUILD; recorded in run.json and, when molink, in the identity's platform section);
molink_async (default false; MOLINK only, refused with force_backend torch): every MOLINKForce of the job runs
gather on the Context's stream and module / scatter on a side stream overlapping OpenMM's bonded / nonbonded / PME,
joined in post-computation (molink/docs/MOLINK_ASYNC_EXECUTION_DESIGN.md); forces and trajectories bit for bit those of
the synchronous run (molink 180 checks, openmm-ES tests/molink/test_molink_async.py), so it is recorded in run.json but
not part of the run identity; needs molink's async build (async-20261124T204854 or later);
unknown keys fail closed. run.trajectory {every_steps, atoms, file} (2026-11-02): DCD frames of the boundary readout,
see SegmentRunner (not part of the run identity; a resume cuts the file back to the checkpoint). Explicit from_config arguments override the run: block. `system:` (a registered loader, T3) and
`sidecar:` (method / update_stride / walkers / max_lag_checkpoints, exactly as validated; walkers also via the
walkers= argument) are read too; every other top-level block stays in Config.extra for the caller.

Wiring by bias kind (T1): metad / opes_metad -> PathBMetaD + SidecarRunner (sidecar methods metad / opes), pbmetad ->
PathBPBMetaD + SidecarRunner (method pbmetad, docs/design_pbmetad.md), opes_explore -> PathBMetaD
(method opes_explore, docs/design_opes_explore.md), ves -> PathBMetaD (method ves, docs/design_ves.md), opes_expanded ->
PathBMetaD (method opes_expanded); with force_backend molink the hosts are PathBMolink (single tables) and PathBPBMolink
(pbmetad, docs/design_pbmetad_molink.md) on the same Sidecar methods; eabf ->
PathBEABF + SidecarRunner (method eabf); static biases -> the path A TorchForce (plus the Sidecar's schedule method
if a `sidecar:` block is present, as in the sidecar_restart example); no biases -> CV-readout-only SegmentRunner.
opes_kernels -> molink_force.PathBKernels + SidecarRunner (method opes_kernels: OPES on a kernel list, 1-8 dimensions, no
grid); kernel_table -> molink_force.KernelTableBias (a fixed table from a file, no Sidecar). Both need force_backend
molink and ost_geom_bias >= 0.8.25 (more than 4 kernel dimensions: 0.8.26).
At most one table/extended bias per run, and combinations that were never validated together (e.g. metad + eabf),
are refused.

Integrator (T2): LangevinMiddle only — the only integrator any validated experiment here uses; temperature,
friction and timestep come from run:. Other integrators are refused in v1.
Multiple time stepping (2026-12-15, TODOLIST 1215 H1; 2.0 plan Pillar 1.2): run.mts_slow_every k (int >= 1, absent =
LangevinMiddle as above, unchanged) switches to OpenMM's MTSLangevinIntegrator (BAOAB-RESPA). Every force this
package adds (path A TorchForce, path B tables, MOLINKForces) moves to one free force group evaluated once per
integrator step; every force group of the user's System is evaluated k times per step (inner step timestep_ps / k).
timestep_ps stays the length of one integrator step, so pace / segment_steps / steps keep their meaning (in outer
steps). Recorded in run.json (mts_slow_every, mts_slow_group, mts_integrator), not in the identity (as timestep and HMR).
run.mts_integrator: openmm (default, as above) | middle (2026-12-22, T137) = runtime/integrators.py MiddleRESPA, the same
splitting built on LangevinMiddle; MTSLangevinIntegrator lowers T and raises the potential energy against LangevinMiddle
when there are constraints, also without splitting (numbers: experiments/2026-12-22_mts_check/RESULTS.md).

Seeds (T4): one run.seed; walker k derives integrator seed seed + k and velocity seed seed + 1000000 + k (this is
the recorded formula; it replaces the hardcoded 7919 + k / 104729 + k of the pre-api examples). run.minimize
{tolerance, max_steps} (or true) minimizes a fresh start only; a resume never minimizes (unchanged).

System loading (T3): system=/topology=/positions=/box= objects for any code that builds a System, or the config
`system: {loader: <name>, ...}` over the registry below (amber, ala2, analytic, openmm_xml — register more with
register_loader), or `system_loader: "module:function"` for user code (called as fn(config) -> {system, topology,
positions, box}). No force-field building in this package.

Provenance (T9): <outdir>/run.json records at a fresh start, and appends on every resume, the python / openmm /
openmm-torch / torch / numpy versions, the platform name and the properties actually passed, the derived seeds, and
the code version (om_sampling.__version__ plus the optional OM_ES_CODE_VERSION env var; PBS scripts can set it —
nothing here runs git). The runner itself writes and checks identity.json (T7/T8/T10).

Multi-walker: `sidecar: {walkers: K}` with K > 1 makes job.run(steps) the launcher (runtime.multiwalker); the
walker processes re-invoke `python -m om_sampling.runtime.api` with the config file, so a multi-walker Job needs
the System from the config (a loader), not from python objects.
Per walker (docs/design_walker_systems.md, 2026-11-25): `system: {..., walkers: {k: {loader params}}}` overrides the
loader parameters of walker k (e.g. another system / pdb as its start; the launcher first checks that every walker's
System resolves the CVs to walker 0's atoms, W1), and `run.walker_gpus: [g_0, ..]` starts walker k with
CUDA_VISIBLE_DEVICES = the launcher's visible device g_k (W2). Both are recorded in run.json, neither in the identity.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
import time

import numpy as np

from .. import __version__
from ..spec.bias import EABF_KINDS, KERNEL_TABLE_KINDS, OPES_KERNEL_KINDS, STATIC_KINDS, TABLE_KINDS
from ..spec.config import Config, config_from_dict, dump_config, load_config

RUN_KEYS = ("platform", "precision", "cuda_graphs", "mode", "segment_steps", "checkpoint_every", "steps",
            "temperature_K", "friction_per_ps", "timestep_ps", "seed", "minimize", "trajectory", "force_backend",
            "async_checkpoint", "hydration_neighbor_list", "steinhardt_neighbor_list", "cv_sharing", "molink_async",
            "walker_gpus", "hydrogen_mass_amu", "mts_slow_every", "mts_integrator")
NEIGHBOR_KEYS = ("hydration_neighbor_list", "steinhardt_neighbor_list")


def _set_molink_async(pa, metad) -> int:
    """run.molink_async: switch on molink's async execution on every MOLINKForce of the job (path A, path B, composite
    components), before the Context is created. Returns how many; refuses if the molink build lacks the option."""
    hosts = [pa] + (list(getattr(metad, "components", None) or [metad]) if metad is not None else [])
    hosts += list(getattr(pa, "kernel_tables", ()))
    forces = []
    for h in hosts:
        f = getattr(h, "force", None)
        if f is not None and all(f is not g for g in forces):
            forces.append(f)
    if not forces:
        raise RuntimeError("run.molink_async: this job has no MOLINKForce")
    for f in forces:
        if not hasattr(f, "setAsyncExecution"):
            raise RuntimeError("run.molink_async needs molink's async build (MOLINKForce.setAsyncExecution; "
                               "OM_ES_MOLINK_BUILD=.../async-20261124T204854/cuda or later)")
        f.setAsyncExecution(True)
    return len(forces)   # docs/design_api_neighbor_list.md (molink only)
FORCE_BACKENDS = ("torch", "molink")   # docs/design_molink_leg.md K1 (as proposed); molink needs OM_ES_MOLINK_BUILD
MINIMIZE_DEFAULTS = {"tolerance": 10.0, "max_steps": 200}   # the values the ala2 examples always used
SEED_VELOCITY_OFFSET = 1_000_000                            # T4: velocity seed = seed + offset + walker id

LOADERS: dict = {}   # name -> fn(params: dict, config: Config) -> {system, topology, positions, box}


def register_loader(name: str):
    """Decorator adding a System loader to the registry (T3): fn(params, config) -> {system, topology?, positions?,
    box?}. The config's `system: {loader: name, ...}` passes the remaining keys as params."""
    def deco(fn):
        LOADERS[name] = fn
        return fn
    return deco


def ala2_data_dir(override=None) -> str:
    """The alanine-dipeptide-explicit data directory (T5): the argument, else $OM_ES_ALA2_DIR, else the openmmtools
    package data. No absolute machine paths are written anywhere."""
    d = override or os.environ.get("OM_ES_ALA2_DIR")
    if d is None:
        import openmmtools
        d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "alanine-dipeptide-explicit")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"ala2 data directory {d!r} not found (pass ala2_dir= / --ala2-dir, or set "
                                "OM_ES_ALA2_DIR)")
    return d


@register_loader("amber")
def _load_amber(params: dict, config: Config) -> dict:
    """{loader: amber, prmtop: PATH, crd: PATH} (+ optional nonbonded_method / nonbonded_cutoff_nm / constraints;
    defaults = what every ala2 experiment here used: PME, 0.9 nm, HBonds)."""
    import openmm.app as app
    import openmm.unit as u
    prmtop = app.AmberPrmtopFile(params["prmtop"])
    crd = app.AmberInpcrdFile(params["crd"])
    methods = {"PME": app.PME, "NoCutoff": app.NoCutoff, "CutoffNonPeriodic": app.CutoffNonPeriodic,
               "CutoffPeriodic": app.CutoffPeriodic}
    constraints = {"HBonds": app.HBonds, "HAngles": app.HAngles, "none": None}
    method = params.get("nonbonded_method", "PME")
    cons = params.get("constraints", "HBonds")
    if method not in methods or cons not in constraints:
        raise ValueError(f"amber loader: nonbonded_method {method!r} not in {sorted(methods)} or constraints "
                         f"{cons!r} not in {sorted(constraints)}")
    system = prmtop.createSystem(nonbondedMethod=methods[method],
                                 nonbondedCutoff=float(params.get("nonbonded_cutoff_nm", 0.9)) * u.nanometer,
                                 constraints=constraints[cons])
    return {"system": system, "topology": prmtop.topology, "positions": crd.positions, "box": crd.boxVectors}


@register_loader("ala2")
def _load_ala2(params: dict, config: Config) -> dict:
    """{loader: ala2, data_dir?: PATH}: the project's standard smoke system (openmmtools data, T5)."""
    d = ala2_data_dir(params.get("data_dir"))
    return _load_amber({"prmtop": os.path.join(d, "alanine-dipeptide.prmtop"),
                        "crd": os.path.join(d, "alanine-dipeptide.crd")}, config)


@register_loader("forcefield")
def _load_forcefield(params: dict, config: Config) -> dict:
    """{loader: forcefield, pdb: PATH, forcefield: [amber14-all.xml, amber14/tip3p.xml] (OpenMM ForceField files),
    nonbonded_method?: PME, nonbonded_cutoff_nm?: 0.9, constraints?: HBonds, rigid_water?: true} - a System built by openmm.app.ForceField from a prepared PDB (topology, positions and box
    from the PDB; no solvation or protonation here; HMR is run.hydrogen_mass_amu as for every loader). 2026-12-16,
    TODOLIST 1215 H91."""
    import openmm.app as app
    import openmm.unit as u
    known = {"loader", "pdb", "forcefield", "nonbonded_method", "nonbonded_cutoff_nm", "constraints", "rigid_water",
             "walkers"}
    if set(params) - known:
        raise ValueError(f"forcefield loader: unknown keys {sorted(set(params) - known)}")
    pdb = app.PDBFile(params["pdb"])
    ff_files = params.get("forcefield") or ["amber14-all.xml", "amber14/tip3p.xml"]
    ff = app.ForceField(*([ff_files] if isinstance(ff_files, str) else ff_files))
    methods = {"PME": app.PME, "NoCutoff": app.NoCutoff, "CutoffNonPeriodic": app.CutoffNonPeriodic,
               "CutoffPeriodic": app.CutoffPeriodic, "LJPME": app.LJPME}
    constraints = {"HBonds": app.HBonds, "HAngles": app.HAngles, "AllBonds": app.AllBonds, "none": None}
    method = params.get("nonbonded_method", "PME" if pdb.topology.getPeriodicBoxVectors() is not None else "NoCutoff")
    cons = params.get("constraints", "HBonds")
    if method not in methods or cons not in constraints:
        raise ValueError(f"forcefield loader: nonbonded_method {method!r} not in {sorted(methods)} or constraints "
                         f"{cons!r} not in {sorted(constraints)}")
    kw = {"nonbondedMethod": methods[method], "constraints": constraints[cons],
          "rigidWater": bool(params.get("rigid_water", True))}
    if method != "NoCutoff":
        kw["nonbondedCutoff"] = float(params.get("nonbonded_cutoff_nm", 0.9)) * u.nanometer
    system = ff.createSystem(pdb.topology, **kw)
    return {"system": system, "topology": pdb.topology, "positions": pdb.positions,
            "box": pdb.topology.getPeriodicBoxVectors()}


@register_loader("openmm_xml")
def _load_openmm_xml(params: dict, config: Config) -> dict:
    """{loader: openmm_xml, system: PATH (XmlSerializer System), pdb: PATH (topology, positions, box)}: a System built
    elsewhere and serialized (e.g. experiments/2026-11-22_ptp1b_system/build_system.py). The force field is whatever the
    builder used; nothing is rebuilt here."""
    import openmm as mm
    import openmm.app as app
    with open(params["system"]) as fh:
        system = mm.XmlSerializer.deserialize(fh.read())
    pdb = app.PDBFile(params["pdb"])
    if pdb.topology.getNumAtoms() != system.getNumParticles():
        raise ValueError(f"openmm_xml loader: {params['pdb']} has {pdb.topology.getNumAtoms()} atoms, "
                         f"{params['system']} {system.getNumParticles()} particles")
    return {"system": system, "topology": pdb.topology, "positions": pdb.positions,
            "box": pdb.topology.getPeriodicBoxVectors()}


@register_loader("analytic")
def _load_analytic(params: dict, config: Config) -> dict:
    """{loader: analytic, model: harmonic|doublewell|muller_brown, mass?: 1.0, positions?: [[nm], ...], <model
    fields>}: om_sampling.models (topology None, non-periodic)."""
    from ..models import DoubleWell2D, Harmonic2D, MullerBrown2D
    models = {"harmonic": Harmonic2D, "doublewell": DoubleWell2D, "muller_brown": MullerBrown2D}
    name = params.get("model", "doublewell")
    if name not in models:
        raise ValueError(f"analytic loader: model {name!r} not in {sorted(models)}")
    fields = {f.name for f in dataclasses.fields(models[name])}
    model = models[name](**{k: v for k, v in params.items() if k in fields})
    return {"system": model.create_system(mass=float(params.get("mass", 1.0))), "topology": None,
            "positions": params.get("positions", [[-0.5, 0, 0]] if name == "doublewell" else [[0.0, 0, 0]]),
            "box": None}


def _call_system_loader(spec: str, config: Config) -> dict:
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"system_loader {spec!r}: expected 'module:function'")
    fn = getattr(importlib.import_module(module), name)
    bundle = fn(config)
    if not isinstance(bundle, dict) or "system" not in bundle:
        raise ValueError(f"system_loader {spec!r} must return a dict with at least 'system'")
    return bundle


def _walker_overrides(block, walkers: int) -> dict:
    """The system: block's optional `walkers: {k: {loader params}}` (docs/design_walker_systems.md, user "可以"
    2026-11-25): per-walker loader parameters, e.g. another system / pdb as walker k's start. Checked here: only with
    sidecar.walkers > 1, keys walker ids 0..K-1 (int or digit string), values dicts that do not set loader / walkers.
    Returns {int k: dict}."""
    raw = (block or {}).get("walkers") if isinstance(block, dict) else None
    if raw is None:
        return {}
    if walkers <= 1:
        raise ValueError("system.walkers (per-walker loader parameters) needs sidecar.walkers > 1")
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"system.walkers must be a non-empty mapping walker id -> loader parameters, got {raw!r}")
    out = {}
    for key, over in raw.items():
        try:
            k = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"system.walkers: key {key!r} is not a walker id") from None
        if isinstance(key, bool) or not 0 <= k < walkers or str(k) != str(key).strip():
            raise ValueError(f"system.walkers: key {key!r} is not a walker id in 0..{walkers - 1}")
        if k in out:
            raise ValueError(f"system.walkers: walker {k} given twice")
        if not isinstance(over, dict):
            raise ValueError(f"system.walkers.{k} must be a mapping of loader parameters, got {over!r}")
        bad = sorted({"loader", "walkers"} & set(over))
        if bad:
            raise ValueError(f"system.walkers.{k}: {bad} cannot be set per walker")
        out[k] = dict(over)
    return out


def _system_params(cfg: Config, walker_id=None, walkers: int = 1) -> dict | None:
    """The loader parameters (incl. loader) this walker uses: the system: block without its walkers key, updated with
    walkers[walker_id] if given. None without a system: block."""
    block = cfg.extra.get("system")
    if block is None:
        return None
    params = {k: v for k, v in dict(block).items() if k != "walkers"}
    over = _walker_overrides(block, max(int(walkers), 1))
    if walker_id is not None and int(walker_id) in over:
        params.update(over[int(walker_id)])
    return params


def _load_system(cfg: Config, ala2_dir, walker_id=None, walkers: int = 1) -> dict:
    """The config's system: {loader: ...} block over the registry, or system_loader: "module:function" (T3). With
    system.walkers (multi-walker only), walker `walker_id` gets its own loader parameters (_system_params)."""
    block, fn_spec = cfg.extra.get("system"), cfg.extra.get("system_loader")
    if block is not None and fn_spec:
        raise ValueError("give either system: {loader: ...} or system_loader:, not both")
    if fn_spec:
        return _call_system_loader(fn_spec, cfg)
    if block is None:
        return {}
    params = _system_params(cfg, walker_id, walkers)
    name = params.pop("loader", None)
    if name is None:
        raise ValueError(f"system: {block} needs a 'loader' key (registered: {sorted(LOADERS)})")
    if name == "ala2" and params.get("data_dir") is None and ala2_dir:
        params["data_dir"] = ala2_dir
    if name not in LOADERS:
        raise ValueError(f"unknown system loader {name!r}; registered: {sorted(LOADERS)} (register more with "
                         "api.register_loader)")
    return LOADERS[name](params, cfg)


def _library_versions() -> dict:
    import openmm as mm
    import torch
    from importlib.metadata import version as pkg_version
    out = {"python": sys.version.split()[0], "openmm": mm.__version__, "torch": torch.__version__,
           "numpy": np.__version__}
    try:
        out["openmm_torch"] = pkg_version("openmm-torch")
    except Exception:
        out["openmm_torch"] = "unknown"
    return out


def _minimize_opts(value) -> dict | None:
    if value is None or value is False:
        return None
    opts = dict(MINIMIZE_DEFAULTS) if value is True else dict(value)
    bad = set(opts) - set(MINIMIZE_DEFAULTS)
    if bad:
        raise ValueError(f"run.minimize: unknown keys {sorted(bad)}; allowed: {sorted(MINIMIZE_DEFAULTS)}")
    return opts


class Job:
    """One sampling run on a user System (T1). Build with from_config; run(steps) runs / resumes / extends."""

    @classmethod
    def from_config(cls, config, *, system=None, topology=None, positions=None, box=None, outdir="runs/job",
                    platform=None, precision=None, cuda_graphs=None, seed=None, mode=None, segment_steps=None,
                    checkpoint_every=None, walkers=None, ala2_dir=None, sidecar_work_base=None, run_id=None,
                    walker_id=None, endpoint=None, resume_from=None, log=None, allow_platform_change=False,
                    allow_legacy_resume=False) -> "Job":
        """config: a YAML path, a Config, or a dict. Explicit arguments override the run: block; anything left None
        falls back to the block, then to the defaults documented in the module docstring. walkers= writes into the
        config's sidecar: block (it is a sidecar option, T6). walker_id / endpoint / resume_from are walker-process
        plumbing (set by the launcher or the CLI), not user options."""
        if isinstance(config, Config):
            cfg, config_path = config, None
        elif isinstance(config, (str, os.PathLike)):
            cfg, config_path = load_config(config), os.fspath(config)
        else:
            cfg, config_path = config_from_dict(dict(config)), None
        run = dict(cfg.extra.get("run", {}) or {})
        unknown = sorted(set(run) - set(RUN_KEYS))
        if unknown:
            raise ValueError(f"unknown run: keys {unknown}; allowed exactly {sorted(RUN_KEYS)} (T6, fail closed)")
        sidecar = dict(cfg.extra.get("sidecar", {}) or {})
        if walkers is not None:
            sidecar["walkers"] = int(walkers)
        cfg.extra["sidecar"] = sidecar
        walkers = int(sidecar.get("walkers", 1))
        if walkers > 1 and walker_id is None and system is not None:
            raise ValueError(f"{walkers} walkers: the System must come from the config (system:/system_loader:), "
                             "not from python objects: the walker processes rebuild it in their own interpreter (T1)")
        if walkers > 1 and walker_id is None and not sidecar_setup(cfg):
            raise ValueError(f"{walkers} walkers: the config has no system:/system_loader:, so the walker processes "
                             "could not build a System (T1/T3)")
        if walkers > 1 and sidecar.get("method", "schedule") not in ("metad", "opes", "composite"):
            raise ValueError(f"sidecar.walkers {walkers}: in this package only sidecar methods 'metad', 'opes' and "
                             f"'composite' run several walkers together (D2; OPES: docs/design_multibias.md §3; "
                             f"composite of metad / opes: §3a); "
                             f"got {sidecar.get('method', 'schedule')!r}")
        if walker_id is not None and walkers > 1:   # walker process: its outdir is <outdir>/w<k> (as the launcher's)
            outdir = os.path.join(os.fspath(outdir), f"w{walker_id}")
        run_id_default = os.path.basename(os.path.normpath(outdir)) or "job"  # the launcher's top outdir, pre-redirect

        def opt(key, arg, default=None):
            return run.get(key, default) if arg is None else arg

        run_opts = {"platform": opt("platform", platform), "precision": opt("precision", precision, "mixed"),
                    "cuda_graphs": bool(opt("cuda_graphs", cuda_graphs, True)), "mode": opt("mode", mode, "strict"),
                    "segment_steps": opt("segment_steps", segment_steps),
                    "checkpoint_every": int(opt("checkpoint_every", checkpoint_every, 10)),
                    "steps": run.get("steps"), "temperature_K": run.get("temperature_K"),
                    "friction_per_ps": run.get("friction_per_ps"), "timestep_ps": run.get("timestep_ps"),
                    "seed": int(opt("seed", seed, 20261025)), "minimize": _minimize_opts(run.get("minimize")),
                    "trajectory": run.get("trajectory"), "force_backend": run.get("force_backend", "torch"),
                    "async_checkpoint": None if run.get("async_checkpoint") is None else bool(run["async_checkpoint"])}
        cs = run.get("cv_sharing")                  # CVGraph (docs/design_cvgraph.md CG3 / CG5): None = default
        if cs is not None and not isinstance(cs, bool):
            raise ValueError("run.cv_sharing must be true or false")
        run_opts["cv_sharing"] = cs
        for k in NEIGHBOR_KEYS:                     # docs/design_api_neighbor_list.md N-a / N-b
            v = run.get(k, False)
            if not isinstance(v, bool):
                raise ValueError(f"run.{k} must be true or false")
            run_opts[k] = v
        ma = run.get("molink_async", False)         # molink's MOLINKForce async execution (2026-11-24, user "做")
        if not isinstance(ma, bool):
            raise ValueError("run.molink_async must be true or false")
        run_opts["molink_async"] = ma
        wg = run.get("walker_gpus")                 # docs/design_walker_systems.md W2 (user "可以" 2026-11-25)
        if wg is not None:
            if walkers <= 1:
                raise ValueError("run.walker_gpus needs sidecar.walkers > 1")
            if (not isinstance(wg, (list, tuple)) or len(wg) != walkers
                    or not all(isinstance(g, int) and not isinstance(g, bool) and g >= 0 for g in wg)):
                raise ValueError(f"run.walker_gpus must list one GPU index >= 0 per walker ({walkers}), got {wg!r}")
            wg = [int(g) for g in wg]
        run_opts["walker_gpus"] = wg
        hm = run.get("hydrogen_mass_amu")           # docs/design_hmr.md H3 (2026-12-07): absent = no HMR, unchanged
        if hm is not None and (isinstance(hm, bool) or not isinstance(hm, (int, float)) or not hm > 0):
            raise ValueError(f"run.hydrogen_mass_amu must be a number > 0 (amu), got {hm!r}")
        run_opts["hydrogen_mass_amu"] = None if hm is None else float(hm)
        mts = run.get("mts_slow_every")             # TODOLIST 1215 H1 (2026-12-15): absent = no MTS, unchanged
        if mts is not None and (isinstance(mts, bool) or not isinstance(mts, int) or mts < 1):
            raise ValueError(f"run.mts_slow_every must be an integer >= 1, got {mts!r}")
        run_opts["mts_slow_every"] = mts
        run_opts["mts_slow_group"] = None
        mi = run.get("mts_integrator", "openmm")    # T137 (2026-12-22)
        if mi not in ("openmm", "middle"):
            raise ValueError(f"run.mts_integrator must be openmm or middle, got {mi!r}")
        if "mts_integrator" in run and mts is None:
            raise ValueError("run.mts_integrator needs run.mts_slow_every")
        run_opts["mts_integrator"] = None if mts is None else mi
        _walker_overrides(cfg.extra.get("system"), walkers)   # system.walkers checked before anything starts
        missing = [k for k in ("segment_steps", "temperature_K", "friction_per_ps", "timestep_ps")
                   if run_opts[k] is None]
        if missing:
            raise ValueError(f"run: is missing {missing} (required by the api; T6)")
        if run_opts["force_backend"] not in FORCE_BACKENDS:
            raise ValueError(f"run.force_backend {run_opts['force_backend']!r}: one of {FORCE_BACKENDS}")
        on = [k for k in NEIGHBOR_KEYS if run_opts[k]]
        if on and run_opts["force_backend"] != "molink":
            raise ValueError(f"run.{on[0]}: neighbor lists exist only on the MOLINK leg (force_backend: molink); "
                             "the TorchForce leg evaluates every pair (docs/design_api_neighbor_list.md N-b)")
        if run_opts["molink_async"] and run_opts["force_backend"] != "molink":
            raise ValueError("run.molink_async: async execution is a MOLINKForce option (force_backend: molink)")
        if run_opts["mode"] not in ("strict", "async"):
            raise ValueError(f"run.mode {run_opts['mode']!r}: 'strict' or 'async'")
        if int(run_opts["segment_steps"]) < 1:
            raise ValueError("run.segment_steps must be >= 1")
        run_opts["segment_steps"] = int(run_opts["segment_steps"])
        if run_opts["platform"] is None:
            import torch
            run_opts["platform"] = "CUDA" if torch.cuda.is_available() else "Reference"
        cls._check_bias_kinds(cfg)

        bundle = {}
        if system is None:
            bundle = _load_system(cfg, ala2_dir, walker_id, walkers)
            system = bundle.get("system")
        if system is None:
            raise ValueError("no System: pass system= to from_config, or declare system: {loader: ...} / "
                             "system_loader: \"module:function\" in the config (T3)")
        run_opts["hmr"] = None
        if run_opts["hydrogen_mass_amu"] is not None:   # docs/design_hmr.md H1-H3: on a copy, never the caller's System
            import openmm as mm
            from .hmr import repartition_hydrogen_mass
            system = mm.XmlSerializer.clone(system)
            run_opts["hmr"] = repartition_hydrogen_mass(
                system, topology if topology is not None else bundle.get("topology"), run_opts["hydrogen_mass_amu"])
        return cls(cfg, config_path, system, topology if topology is not None else bundle.get("topology"),
                   positions if positions is not None else bundle.get("positions"),
                   box if box is not None else bundle.get("box"), outdir, run_opts, walkers,
                   int(walker_id or 0), ala2_dir, sidecar_work_base,
                   run_id or run_id_default,
                   endpoint, resume_from, log or (lambda m: print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}",
                                                                  flush=True)),
                   bool(allow_platform_change), bool(allow_legacy_resume))

    def __init__(self, config: Config, config_path, system, topology, positions, box, outdir, run_opts: dict,
                 walkers: int, walker_id: int, ala2_dir, sidecar_work_base, run_id: str, endpoint, resume_from,
                 log, allow_platform_change: bool, allow_legacy_resume: bool):
        self.config, self.config_path = config, config_path
        self.system, self.topology = system, topology
        self.positions, self.box = positions, box
        self.outdir, self.run_opts, self.walkers, self.walker_id = outdir, run_opts, walkers, walker_id
        # 2026-11-27 (docs/design_opes_gpu_table.md): the effective force backend in the config's run block, so the
        # Sidecar (and walker processes) apply the same OPES GPU-table rule as this MD (opes_gpu_table_on)
        self.config.extra["run"] = dict(self.config.extra.get("run") or {}, force_backend=run_opts["force_backend"])
        self.ala2_dir, self.sidecar_work_base, self.run_id = ala2_dir, sidecar_work_base, run_id
        self.endpoint, self.resume_from, self.log = endpoint, resume_from, log
        self.allow_platform_change, self.allow_legacy_resume = allow_platform_change, allow_legacy_resume
        self.props_used: dict = {}

    # ---- wiring (T1)
    @staticmethod
    def _check_bias_kinds(cfg: Config) -> None:
        table = [b for b in cfg.biases if b.kind in TABLE_KINDS]
        ext = [b for b in cfg.biases if b.kind in EABF_KINDS]
        table = table + [b for b in cfg.biases if b.kind == "lowrank_opes"]   # docs/design_lowrank_opes.md
        table = table + [b for b in cfg.biases if b.kind in OPES_KERNEL_KINDS]
        sidecar = dict(cfg.extra.get("sidecar", {}) or {})
        if sidecar.get("method") == "composite":   # several adaptive biases (docs/design_multibias.md §2)
            from ..sidecar.methods.composite import component_biases
            component_biases(cfg)                   # metad / opes_metad only, 1..4
        elif len(table) + len(ext) > 1:
            names = [b.name for b in table + ext]
            raise ValueError(f"at most one table/extended bias per run, and only alone: got {names} — several "
                             "metad / opes_metad biases run together with sidecar method composite; other "
                             "combinations were never validated, so they are refused (T1, fail closed)")
        if (table or ext) and not sidecar:
            kind = (table or ext)[0].kind
            method = {"metad": "metad", "opes_metad": "opes", "opes_explore": "opes_explore", "pbmetad": "pbmetad", "ves": "ves",
                      "opes_expanded": "opes_expanded", "eabf": "eabf", "lowrank_opes": "lowrank_opes",
                      "opes_kernels": "opes_kernels"}[kind]
            raise ValueError(f"bias {(table or ext)[0].name} ({kind}) needs a sidecar: block with method: {method} "
                             "(the table/extended state lives in the Sidecar process)")
        if not cfg.biases and sidecar:
            raise ValueError("no biases: a readout-only run has no Sidecar method to run; drop the sidecar: block")

    def _wired(self):
        """(context, PathABias, PathBMetaD|PathBEABF|None, runner) with a fresh Context (T1/T2)."""
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias, PathBEABF, PathBMetaD, SegmentRunner, SidecarRunner
        self._check_bias_kinds(self.config)
        ro = self.run_opts
        graphs = bool(ro["cuda_graphs"])
        n_user_forces = self.system.getNumForces()           # MTS: forces past this index are ours (slow group)
        if ro["force_backend"] == "molink":
            from .molink_force import PathAMolink
            nl = {k: ro[k] for k in NEIGHBOR_KEYS}           # not part of the run identity (N1 = (a)): same numbers
            nl["pair_share"] = ro["cv_sharing"] is not False  # CVGraph S2: same numbers, so not in the identity either
            merge = self._merge_molink_forces()              # CVGraph S1: static terms in the table's module
            pa = PathAMolink.from_config(self.config, self.system, self.topology, merge=merge, **nl)
        else:
            pa = PathABias.from_config(self.config, self.system, self.topology, cuda_graphs=graphs)
        self._cvgraph_record(pa)
        pa.kernel_tables = self._fixed_tables(pa, nl if ro["force_backend"] == "molink" else None)
        table = [b for b in self.config.biases if b.kind in TABLE_KINDS]
        ext = [b for b in self.config.biases if b.kind in EABF_KINDS]
        lowrank = [b for b in self.config.biases if b.kind == "lowrank_opes"]
        metad = None
        if dict(self.config.extra.get("sidecar", {}) or {}).get("method") == "composite":
            from .openmm_torchforce import PathBMulti
            if ro["force_backend"] == "molink":
                from .molink_force import PathBMolink
                comps, one = [], self._composite_one_force()   # 2026-12-24: every component a module of one MOLINKForce
                for b in table:
                    host = None if not one else pa if pa.force is not None else comps[0] if comps else None
                    comps.append(PathBMolink(pa, b, self.system, host=host, **nl))
                pa.composite_one_force = self._cvgraph["used"]["molink_composite_one_force"] = one
                metad = PathBMulti(comps)
            else:
                metad = PathBMulti([PathBMetaD(pa, b, self.system, cuda_graphs=graphs) for b in table])
        elif lowrank:                                         # docs/design_lowrank_opes.md M3
            if ro["force_backend"] == "molink":                # module 0.8.23 lr_*: the density in the kernel
                from .molink_force import PathBLowRankNative
                metad = PathBLowRankNative(pa, lowrank[0], self.system, **nl)
            else:
                from .openmm_torchforce import PathBLowRank
                metad = PathBLowRank(pa, lowrank[0], self.system, cuda_graphs=graphs)
        elif any(b.kind in OPES_KERNEL_KINDS for b in self.config.biases):
            from .molink_force import PathBKernels
            spec = next(b for b in self.config.biases if b.kind in OPES_KERNEL_KINDS)
            if ro["force_backend"] != "molink":
                raise ValueError(f"bias {spec.name}: opes_kernels exists only on the native path (run.force_backend: "
                                 "molink)")
            metad = PathBKernels(pa, spec, self.system, **nl)
        elif table or ext:
            spec = (table or ext)[0]
            if ro["force_backend"] == "molink":
                from .molink_force import PathBEABFMolink, PathBMolink, PathBPBMolink
                cls = PathBPBMolink if spec.kind == "pbmetad" else (PathBMolink if table else PathBEABFMolink)
                metad = cls(pa, spec, self.system, **nl)
            else:
                from .openmm_torchforce import PathBPBMetaD
                metad = PathBPBMetaD(pa, spec, self.system, cuda_graphs=graphs) if spec.kind == "pbmetad" else \
                    (PathBMetaD if table else PathBEABF)(pa, spec, self.system, cuda_graphs=graphs)
        if ro["molink_async"]:
            _set_molink_async(pa, metad)
        if ro["mts_slow_every"] is None:
            integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin,
                                                ro["friction_per_ps"] / u.picosecond,
                                                ro["timestep_ps"] * u.picoseconds)
        else:
            integ = self._mts_integrator(n_user_forces)
        integ.setRandomNumberSeed(ro["seed"] + self.walker_id)  # T4: documented formula, see the module docstring
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        self.props_used = dict(props)
        ctx = mm.Context(self.system, integ, plat, props)
        if self.box is not None:
            if isinstance(self.box, u.Quantity):
                ctx.setPeriodicBoxVectors(*self.box)
            else:
                ctx.setPeriodicBoxVectors(*(np.asarray(self.box, dtype=np.float64) * u.nanometer))
        fresh = not os.path.exists(os.path.join(self.outdir, "state.json"))
        if fresh:  # a resume takes everything from the checkpoint: no positions, no minimization, no velocities
            if self.positions is not None:
                if isinstance(self.positions, u.Quantity):
                    ctx.setPositions(self.positions)
                else:
                    ctx.setPositions(np.asarray(self.positions, dtype=np.float64) * u.nanometer)
            if ro["minimize"] is not None:
                mm.LocalEnergyMinimizer.minimize(ctx, ro["minimize"]["tolerance"], ro["minimize"]["max_steps"])
            ctx.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin,
                                           ro["seed"] + SEED_VELOCITY_OFFSET + self.walker_id)
        common = dict(outdir=self.outdir, run_id=self.run_id, checkpoint_every=ro["checkpoint_every"],
                      trajectory=ro["trajectory"], async_checkpoint=ro["async_checkpoint"],
                      config=self.config, log=self.log, resume_from=self.resume_from,
                      allow_platform_change=self.allow_platform_change,
                      allow_legacy_resume=self.allow_legacy_resume)
        if metad is not None or self.config.extra.get("sidecar"):
            multi = dict(endpoint=self.endpoint, launch=False) if self.walkers > 1 else {}
            runner = SidecarRunner(ctx, pa, ro["segment_steps"], mode=ro["mode"], walker_id=self.walker_id,
                                   metad=metad, sidecar_work_base=self.sidecar_work_base, **multi, **common)
        else:
            runner = SegmentRunner(ctx, pa, ro["segment_steps"], **common)
        return ctx, pa, metad, runner

    def _fixed_tables(self, pa, nl) -> list:
        """the kernel_table biases as forces. The table's arrays are kept in the run directory
        (kernel_table_<bias>.npz); a resume compares them with the file the config names, field by field, because one
        trajectory cannot change its bias half way (another table, feature order or projection)."""
        from ..bias.kernel_table import KernelTable
        specs = [b for b in self.config.biases if b.kind in KERNEL_TABLE_KINDS]
        if not specs:
            return []
        if nl is None:
            raise ValueError(f"bias {specs[0].name}: kernel_table exists only on the native path (run.force_backend: "
                             "molink)")
        from .molink_force import KernelTableBias
        os.makedirs(self.outdir, exist_ok=True)
        resume = os.path.exists(os.path.join(self.outdir, "state.json"))
        out = []
        for b in specs:
            t = KernelTable.load(b.parameters["file"])
            kept = os.path.join(self.outdir, f"kernel_table_{b.name}.npz")
            if resume and os.path.exists(kept):
                diff = KernelTable.load(kept).differences(t)
                if diff:
                    raise ValueError(f"bias {b.name}: {b.parameters['file']} differs from the table this run started "
                                     f"with ({kept}) in {diff}; start a new run directory for another bias")
            out.append(KernelTableBias(pa, b, t, self.system, **nl))
            t.save(kept)
        return out

    # ---- provenance (T9)
    def _mts_integrator(self, n_user_forces: int):
        """MTSLangevinIntegrator (module docstring, Multiple time stepping): our forces -> one free group, once per
        step; the user's groups k times per step."""
        import openmm as mm
        import openmm.unit as u
        ro = self.run_opts
        forces = self.system.getForces()
        user = sorted({f.getForceGroup() for f in forces[:n_user_forces]})
        ours = forces[n_user_forces:]
        if not ours:
            raise ValueError("run.mts_slow_every: this run adds no CV / bias force, so there is nothing to slow down")
        free = [g for g in range(31, -1, -1) if g not in user]
        if not free:
            raise ValueError("run.mts_slow_every: the System uses all 32 force groups; no group left for the bias")
        slow = free[0]
        for f in ours:
            f.setForceGroup(slow)
        ro["mts_slow_group"] = slow
        k = int(ro["mts_slow_every"])
        if ro["mts_integrator"] == "middle":
            from .integrators import MiddleRESPA
            return MiddleRESPA(ro["temperature_K"], ro["friction_per_ps"], ro["timestep_ps"], slow, user, k)
        return mm.MTSLangevinIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                        ro["timestep_ps"] * u.picoseconds, [(slow, 1)] + [(g, k) for g in user])

    def _seeds_record(self) -> dict:
        s = self.run_opts["seed"]

        def one(k):
            return {"integrator": s + k, "velocity": s + SEED_VELOCITY_OFFSET + k}
        return {"base": s, **(one(self.walker_id) if self.walkers <= 1 else
                              {"walkers": {str(k): one(k) for k in range(self.walkers)}})}

    def _merge_molink_forces(self) -> bool:
        """CVGraph S1 (docs/design_cvgraph.md, user CG1 / CG3 / CG5 2026-11-20): on the MOLINK leg, put the static
        biases' terms into the path B table bias's module (one MOLINKForce, every CV once per step). Applies only when
        both exist and the table is not eabf. A fresh run merges unless run.cv_sharing is false; a resume follows its
        identity.json (merged runs record platform.molink_merged_force; runs from before 2026-11-20 have no such key
        and keep their two modules), so old runs resume unchanged. An explicit run.cv_sharing that contradicts the
        identity is refused by the identity check (CG3: one trajectory must not mix the two force layouts)."""
        static = [b for b in self.config.biases if b.kind in STATIC_KINDS]
        table = [b for b in self.config.biases if b.kind in TABLE_KINDS]
        if not static or not table:
            return False
        if any(b.kind in KERNEL_TABLE_KINDS for b in self.config.biases):
            return False   # its module would take the merged static terms a second time
        if dict(self.config.extra.get("sidecar", {}) or {}).get("method") == "composite":
            return False   # K table modules would each take the static terms; composite keeps PathAMolink's own Force
        if self.run_opts["cv_sharing"] is not None:
            return bool(self.run_opts["cv_sharing"])
        ident = os.path.join(self.outdir, "identity.json")
        if os.path.exists(os.path.join(self.outdir, "state.json")) and os.path.exists(ident):
            return bool(json.load(open(ident)).get("platform", {}).get("molink_merged_force", False))
        return True

    def _composite_one_force(self) -> bool:
        """Composite on the MOLINK leg (docs/design_composite_one_force.md): the static biases and every table as modules of one
        MOLINKForce, one gather and scatter instead of 1 + K. As S1: a fresh run does unless run.cv_sharing is false, a resume follows its
        identity.json (runs from before 2026-12-24 have no such key and keep their 1 + K Forces); molink builds without addModule: 1 + K."""
        from .molink_force import many_modules
        if self.run_opts["cv_sharing"] is not None:
            return bool(self.run_opts["cv_sharing"]) and many_modules()
        ident = os.path.join(self.outdir, "identity.json")
        if os.path.exists(os.path.join(self.outdir, "state.json")) and os.path.exists(ident):
            return bool(json.load(open(ident)).get("platform", {}).get("molink_composite_one_force", False))
        return many_modules()

    def _cvgraph_record(self, pa) -> None:
        """Compact CVGraph plan of this job (docs/design_cvgraph.md §2.3) for run.json: what each leg computes per step
        as requested and with sharing, and what this run actually uses (merged force, shared pair evaluations)."""
        from ..cvgraph import plan
        p = plan(pa.cvs, self.config.biases, pa.use_pbc)
        m = p["molink"]
        self._cvgraph = {
            "used": {"force_backend": self.run_opts["force_backend"],
                     "molink_merged_force": bool(getattr(pa, "merged", False)),
                     "pair_share": self.run_opts["force_backend"] == "molink" and self.run_opts["cv_sharing"] is not False},
            "molink_requested": {"modules": len(m["modules"]), "cv_evaluations_per_step": m["cv_evaluations_per_step"],
                                 "pair_terms_per_step": m["pair_terms_per_step"],
                                 "msd_entries_per_step": m["msd_entries_per_step"]},
            "molink_shared": p["molink_shared"],
            "torchforce_cv_evaluations_per_step": p["torchforce"]["cv_evaluations_per_step"],
            "unique": p["unique"]}

    def _record_run_json(self, event: str, steps: int) -> None:
        rec = {"event": event, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": steps,
               "versions": _library_versions(),
               "code": {"om_sampling": __version__, "OM_ES_CODE_VERSION": os.environ.get("OM_ES_CODE_VERSION")},
               "platform": {"name": self.run_opts["platform"], "properties": self.props_used},
               "seeds": self._seeds_record(),
               "run": {"segment_steps": self.run_opts["segment_steps"], "mode": self.run_opts["mode"],
                       "walkers": self.walkers, "precision": self.run_opts["precision"],
                       "checkpoint_every": self.run_opts["checkpoint_every"],
                       "minimize": self.run_opts["minimize"], "force_backend": self.run_opts["force_backend"],
                       "hydration_neighbor_list": self.run_opts["hydration_neighbor_list"],
                       "steinhardt_neighbor_list": self.run_opts["steinhardt_neighbor_list"],
                       "cv_sharing": self.run_opts["cv_sharing"],
                       "molink_async": self.run_opts["molink_async"],
                       "walker_gpus": self.run_opts["walker_gpus"],
                       "hydrogen_mass_amu": self.run_opts["hydrogen_mass_amu"],   # docs/design_hmr.md H5
                       "hmr": self.run_opts["hmr"],
                       "mts_slow_every": self.run_opts["mts_slow_every"],          # TODOLIST 1215 H1
                       "mts_slow_group": self.run_opts["mts_slow_group"],
                       "mts_integrator": self.run_opts["mts_integrator"],          # T137
                       # 0.8.21 (docs/design_gpu_spline.md D3): where 2D non-periodic MOLINK tables are fitted; bitwise
                       # the same coefficients either way, so recorded here, not in the identity
                       "table_fit": os.environ.get("OM_ES_TABLE_FIT", "device"),
                       "async_checkpoint": (True if self.run_opts["async_checkpoint"] is None
                                            else self.run_opts["async_checkpoint"])},
               "cvgraph": getattr(self, "_cvgraph", None),
               "system": _system_params(self.config, self.walker_id if self.walkers > 1 else None, self.walkers)}
        p = os.path.join(self.outdir, "run.json")
        data = json.load(open(p)) if os.path.exists(p) else {"records": []}
        data["records"].append(rec)
        with open(p + ".tmp", "w") as fh:
            json.dump(data, fh, indent=1)
        os.replace(p + ".tmp", p)

    # ---- running
    def run(self, steps=None, *, resume_from=None) -> int:
        """Run / resume / extend to `steps` (default run.steps). Returns 0, or the launcher's error code for a
        multi-walker job. Rerunning the same command is the resume path (the runners' semantics, unchanged)."""
        if resume_from is not None:
            self.resume_from = resume_from
        if steps is None:
            steps = self.run_opts["steps"]
        if steps is None:
            raise ValueError("steps: give job.run(steps) or run: {steps: N} in the config")
        steps = int(steps)
        if self.walkers > 1 and self.walker_id == 0 and self.endpoint is None:
            return self._launch(steps)
        state = os.path.join(self.outdir, "state.json")
        if os.path.exists(state) and json.load(open(state))["step"] >= steps and self.resume_from is None:
            self.log(f"already done: {state} is at step {json.load(open(state))['step']} >= {steps}")
            return 0
        ctx, pa, metad, runner = self._wired()
        self._record_run_json("resume" if os.path.exists(state) else "start", steps)
        spec = getattr(metad, "spec", None) if metad is not None else None
        if metad is not None and spec is None:   # composite
            self.log(f"composite {metad.name}: " + "; ".join(
                f"{c.spec.kind} {c.name} on {list(c.spec.cvs)} pace {c.spec.parameters['pace']}" for c in metad.components)
                + f", mode {self.run_opts['mode']}, -> {self.outdir}")
        if spec is not None:
            self.log(f"{spec.kind} {spec.name} on {list(spec.cvs)}: pace {spec.parameters['pace']}, "
                     f"mode {self.run_opts['mode']}, -> {self.outdir}"
                     + (f" (walker {self.walker_id} of {self.walkers})" if self.walkers > 1 else ""))
        runner.run(steps)
        return 0

    # ---- per-walker systems and GPUs (docs/design_walker_systems.md, user "可以" 2026-11-25)
    def _check_walker_cvs(self) -> None:
        """W1: with system.walkers, every walker's System must resolve the CVs to the same atoms as walker 0 (the
        walkers share one bias). Loads each distinct walker system once in the launcher; refuses with the first
        differing CV before any process starts."""
        from ..cv.selection import resolve
        if not _walker_overrides(self.config.extra.get("system"), self.walkers):
            return
        seen, ref = {}, None
        for k in range(self.walkers):
            params = _system_params(self.config, k, self.walkers)
            key = json.dumps(params, sort_keys=True, default=str)
            if key not in seen:
                b = _load_system(self.config, self.ala2_dir, k, self.walkers)
                n = b["system"].getNumParticles()
                seen[key] = [c.to_dict() for c in resolve(self.config.cvs, b.get("topology"), n)]
            cvs = seen[key]
            if ref is None:
                ref = cvs
                continue
            for a, c in zip(ref, cvs):
                if a != c:
                    raise ValueError(f"system.walkers: walker {k} resolves CV {c['name']} to {c.get('atoms')}, walker 0 "
                                     f"to {a.get('atoms')}; walkers share one bias, so every walker's System must give "
                                     "the same CV atoms (docs/design_walker_systems.md W1)")
        self.log(f"system.walkers: {len(seen)} distinct walker systems, CV atoms identical for all {self.walkers} walkers")

    def _walker_devices(self):
        """W2: run.walker_gpus -> the CUDA_VISIBLE_DEVICES value of each walker process (an index into the launcher's
        own CUDA_VISIBLE_DEVICES list when that is set, else the device number itself). None = unchanged (every walker
        sees what the launcher sees)."""
        wg = self.run_opts.get("walker_gpus")
        if wg is None:
            return None
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if vis is None or not vis.strip():
            return [str(g) for g in wg]
        devs = [d.strip() for d in vis.split(",") if d.strip()]
        bad = [g for g in wg if g >= len(devs)]
        if bad:
            raise ValueError(f"run.walker_gpus {wg}: index {bad[0]} but CUDA_VISIBLE_DEVICES={vis!r} has {len(devs)}")
        return [devs[g] for g in wg]

    # ---- multi-walker launcher (T1: sidecar.walkers > 1 goes through runtime.multiwalker)
    def _launch(self, steps: int) -> int:
        from .multiwalker import common_resume_step, run_walkers
        done = common_resume_step(self.outdir, self.walkers)
        if done is not None and done >= steps:
            self.log(f"already done: every walker has a checkpoint at step {done} >= {steps}")
            return 0
        if self.config_path is None:
            self.config_path = os.path.join(self.outdir, "config.launch.yaml")
            os.makedirs(self.outdir, exist_ok=True)
            dump_config(self.config, self.config_path)  # walker processes rebuild the Job from this file
        self._check_walker_cvs()
        src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
        gpus = self._walker_devices()

        def argv(k, endpoint, resume):
            cmd = [] if gpus is None else ["env", f"CUDA_VISIBLE_DEVICES={gpus[k]}"]
            cmd += [sys.executable, "-m", "om_sampling.runtime.api", self.config_path, "--outdir", self.outdir,
                   "--steps", str(steps), "--platform", self.run_opts["platform"], "--run-id", self.run_id,
                   "--walker-id", str(k), "--endpoint", endpoint]
            if self.ala2_dir:
                cmd += ["--ala2-dir", self.ala2_dir]
            if self.sidecar_work_base:
                cmd += ["--sidecar-work-base", self.sidecar_work_base]
            return cmd + (["--resume-from", str(resume)] if resume is not None else [])

        rc = run_walkers(self.config, self.walkers, self.outdir, argv, run_id=self.run_id, env=env, log=self.log,
                         work_base=self.sidecar_work_base)
        self.log(f"launcher rc {rc}; walker logs in {self.outdir}/w<k>/walker.log")
        return rc


def sidecar_setup(cfg: Config) -> bool:
    """True when the config can build a System in a fresh interpreter (T1/T3): a system block or a system_loader."""
    return cfg.extra.get("system") is not None or cfg.extra.get("system_loader") is not None


def main(argv=None) -> int:
    """CLI: the multi-walker walker process and loader-based configs.
    PYTHONPATH=src python -m om_sampling.runtime.api CONFIG --outdir DIR [--steps N] [--platform NAME] ..."""
    ap = argparse.ArgumentParser(prog="python -m om_sampling.runtime.api",
                                 description="om_sampling unified entry (docs/design_v1_tool.md §2)")
    ap.add_argument("config")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--platform")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ala2-dir")
    ap.add_argument("--sidecar-work-base")
    ap.add_argument("--run-id")
    ap.add_argument("--walker-id", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--endpoint", help=argparse.SUPPRESS)
    ap.add_argument("--resume-from", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    job = Job.from_config(a.config, outdir=a.outdir, platform=a.platform, seed=a.seed, ala2_dir=a.ala2_dir,
                          sidecar_work_base=a.sidecar_work_base, run_id=a.run_id, walker_id=a.walker_id,
                          endpoint=a.endpoint, resume_from=a.resume_from)
    return job.run(a.steps)


if __name__ == "__main__":
    sys.exit(main() or 0)
