"""Alchemical decoupling ladder (solvation / binding free energies) run as Hamiltonian replica exchange; 2026-12-16,
TODOLIST 1215 H61.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.alchemy CONFIG OUTDIR [--steps N]

CONFIG is an api config plus an `alchemy:` block:
    alchemy: {ligand_residues: [...] (0-based Residue.index) or ligand_atoms: [...] (or a "sel:..." string),
              lambdas_elec: [1.0, 0.5, 0.0, 0.0, ...], lambdas_vdw: [1.0, 1.0, 1.0, 0.5, ...] (same length, the window
              ladder; electrostatics off before LJ, as usual), softcore_alpha: 0.5, exchange_every: 500, seed: 1,
              devices / threads (as hrex)}
Decoupling (the ligand's interactions with its environment are switched off; its intramolecular interactions stay):
  * NonbondedForce: ligand charges q -> lambda_elec q (particle offsets on global "alch_e1" = lambda_elec - 1); ligand LJ
    epsilons set to 0 (LJ moves to the softcore force below); every ligand-ligand pair that is not already an exception
    becomes one with the full Coulomb chargeProd q_i q_j and Lorentz-Berthelot LJ, so the intramolecular nonbonded
    energy does not depend on lambda (exceptions are computed directly, not through the particle charges or PME);
  * CustomNonbondedForce (interaction group ligand x environment, the NonbondedForce's cutoff and periodicity, no
    long-range correction): Beutler softcore 4 eps lambda_vdw [1/(a(1-l) + (r/sigma)^6)^2 - 1/(a(1-l) + (r/sigma)^6)],
    a = softcore_alpha, global "alch_vdw".
At lambda_elec = lambda_vdw = 1 the energy equals the original System's exactly without cutoffs (NoCutoff; tested);
with PME / cutoffs it differs by (i) the intramolecular ligand pairs now being plain Coulomb / LJ exceptions instead of
PME (the ligand's interaction with its own periodic images and the cutoff on its intramolecular LJ) and (ii) the
NonbondedForce's LJ dispersion correction / switching on ligand-environment pairs (the softcore force has neither): a
constant offset per configuration of the ligand, the same in every window, so it cancels between windows only in so far
as the ligand's internal configuration distribution is lambda independent - the usual decoupling convention. Run: runtime.hrex with energies: true over windows {alch_e1, alch_vdw}; analysis.hrex gives f_k (kT
units) and the decoupling free energy f_last - f_0 (the ligand-in-environment leg of a thermodynamic cycle). Output
layout as hrex. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

from .hrex import HREX


def apply_alchemy(system, ligand, alpha: float = 0.5) -> dict:
    """Modify `system` in place (globals at full coupling: alch_e1 = 0, alch_vdw = 1). Returns counts."""
    import openmm as mm
    import openmm.unit as u
    E, Q, NM = u.kilojoule_per_mole, u.elementary_charge, u.nanometer
    L = sorted(set(int(a) for a in ligand))
    Ls = set(L)
    nbs = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nbs) != 1:
        raise ValueError(f"alchemy: needs exactly one NonbondedForce, the System has {len(nbs)}")
    nb = nbs[0]
    params = {a: nb.getParticleParameters(a) for a in L}
    params = {a: (q.value_in_unit(Q), s.value_in_unit(NM), e.value_in_unit(E)) for a, (q, s, e) in params.items()}
    existing = set()
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        if i in Ls and j in Ls:
            existing.add((min(i, j), max(i, j)))
    n_new = 0
    for x in range(len(L)):
        for y in range(x + 1, len(L)):
            i, j = L[x], L[y]
            if (i, j) in existing:
                continue
            qi, si, ei = params[i]
            qj, sj, ej = params[j]
            nb.addException(i, j, qi * qj, 0.5 * (si + sj), math.sqrt(ei * ej))
            n_new += 1
    nb.addGlobalParameter("alch_e1", 0.0)
    for a in L:
        q, s, e = params[a]
        nb.setParticleParameters(a, q, s, 0.0)
        if q != 0:
            nb.addParticleParameterOffset("alch_e1", a, q, 0.0, 0.0)
    expr = ("4*eps*alch_vdw*(1/(soft^2) - 1/soft); soft = a*(1-alch_vdw) + (r/sig)^6; "
            f"a = {float(alpha)!r}; sig = 0.5*(sig1 + sig2); eps = sqrt(eps1*eps2)")
    cn = mm.CustomNonbondedForce(expr)
    cn.addGlobalParameter("alch_vdw", 1.0)
    cn.addPerParticleParameter("sig")
    cn.addPerParticleParameter("eps")
    method = nb.getNonbondedMethod()
    if method == mm.NonbondedForce.NoCutoff:
        cn.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
    elif method == mm.NonbondedForce.CutoffNonPeriodic:
        cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    else:
        cn.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    cn.setCutoffDistance(nb.getCutoffDistance())
    cn.setUseLongRangeCorrection(False)
    for a in range(system.getNumParticles()):
        if a in Ls:
            cn.addParticle([params[a][1], params[a][2]])
        else:
            q, s, e = nb.getParticleParameters(a)
            cn.addParticle([s.value_in_unit(NM), e.value_in_unit(E)])
    for k in range(nb.getNumExceptions()):                 # the NonbondedForce's exceptions as exclusions (OpenMM
        i, j, *_ = nb.getExceptionParameters(k)            # wants matching exclusion lists across nonbonded forces)
        cn.addExclusion(i, j)
    env = [a for a in range(system.getNumParticles()) if a not in Ls]
    cn.addInteractionGroup(L, env)
    cn.setForceGroup(nb.getForceGroup())
    system.addForce(cn)
    return {"ligand_atoms": len(L), "new_exceptions": n_new}


def windows(lam_e, lam_v) -> list:
    if len(lam_e) != len(lam_v) or len(lam_e) < 2:
        raise ValueError("alchemy: lambdas_elec and lambdas_vdw need the same length >= 2")
    if any(not 0 <= x <= 1 for x in list(lam_e) + list(lam_v)):
        raise ValueError("alchemy: lambdas in [0, 1]")
    return [{"alch_e1": float(e) - 1.0, "alch_vdw": float(v)} for e, v in zip(lam_e, lam_v)]


class Alchemy(HREX):
    def __init__(self, config_path: str, outdir: str):
        import dataclasses
        import tempfile
        import yaml
        from ..spec.config import load_config
        cfg = load_config(config_path)
        a = dict(cfg.extra.get("alchemy") or {})
        known = {"ligand_residues", "ligand_atoms", "lambdas_elec", "lambdas_vdw", "softcore_alpha", "exchange_every",
                 "seed", "devices", "threads"}
        if set(a) - known:
            raise ValueError(f"alchemy: unknown keys {sorted(set(a) - known)}")
        if ("ligand_residues" in a) == ("ligand_atoms" in a):
            raise ValueError("alchemy: give exactly one of ligand_residues / ligand_atoms")
        self.alch = a
        hrex = {"windows": windows(a.get("lambdas_elec") or [], a.get("lambdas_vdw") or []),
                "exchange_every": a.get("exchange_every", 0), "seed": a.get("seed", 1), "energies": True}
        for k in ("devices", "threads"):
            if k in a:
                hrex[k] = a[k]
        raw = cfg.to_dict() if hasattr(cfg, "to_dict") else None
        if raw is None:
            raise ValueError("alchemy: config cannot be re-serialised")
        raw = {k: v for k, v in raw.items() if k != "alchemy"}
        raw["hrex"] = hrex
        os.makedirs(outdir, exist_ok=True)
        p = os.path.join(outdir, "hrex_config.yaml")
        with open(p, "w") as fh:
            yaml.safe_dump(raw, fh, sort_keys=False)
        super().__init__(p, outdir)

    def run(self, steps: int | None = None) -> dict:
        a = self.alch
        if "ligand_atoms" in a:
            if isinstance(a["ligand_atoms"], str):       # "sel:..." (cv.selection, TODOLIST 1215 H85)
                from ..cv.selection import resolve_entry
                g = resolve_entry(a["ligand_atoms"], self.job.topology)
                lig = list(g) if isinstance(g, tuple) else [g]
            else:
                lig = [int(x) for x in a["ligand_atoms"]]
        else:
            if self.job.topology is None:
                raise ValueError("alchemy.ligand_residues needs a topology")
            want = {int(x) for x in a["ligand_residues"]}
            lig = [at.index for r in self.job.topology.residues() if r.index in want for at in r.atoms()]
        if not lig:
            raise ValueError("alchemy: empty ligand")
        counts = apply_alchemy(self.job.system, lig, float(a.get("softcore_alpha", 0.5)))
        out = super().run(steps)
        out.update(counts)
        out["lambdas_elec"] = list(a["lambdas_elec"])
        out["lambdas_vdw"] = list(a["lambdas_vdw"])
        with open(os.path.join(self.outdir, "alchemy.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(Alchemy(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
