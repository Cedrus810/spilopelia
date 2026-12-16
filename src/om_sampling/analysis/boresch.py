"""Analytic free energy of releasing a Boresch restraint to the standard state (Boresch et al., J. Phys. Chem. B
107, 9535 (2003), eq. 32); 2026-12-16, TODOLIST 1215 H63. No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.boresch CONFIG [--temperature T] [--v0 1.66054]

CONFIG: an api config with harmonic biases on six CVs: one distance r (ligand anchor to receptor anchor), two
angles theta_A, theta_B and three torsions phi_A, phi_B, phi_C (named by `--r --thetaA --thetaB --phiA --phiB
--phiC`, default the CV names r, thetaA, thetaB, phiA, phiB, phiC); E = 0.5 kappa (x - at)^2 each (spec/bias.py).
    dG_restr_off = -kT ln[ 8 pi^2 V0 sqrt(K_r K_thA K_thB K_phA K_phB K_phC) / (r0^2 sin(thA0) sin(thB0) (2 pi kT)^3) ]
is the free energy of turning the restraint off for the decoupled ligand in the standard volume V0 (nm^3, 1.66054 =
1 / (N_A 1 mol/L)); with the convention of the cycle, dG_bind = -(dG_decouple_complex) + dG_decouple_solvent
- dG_restr_off - ... (the sign bookkeeping is the user's: this tool returns the term and its formula's inputs).
Valid when the restraint keeps the angles away from 0 / pi and the distance well above 0 (harmonic Gaussian
approximation of the integral; tests/analysis/test_boresch.py checks it against direct quadrature). No conclusions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

KB = 0.0083144626
V0_NM3 = 1.66054


def boresch_dg(K, r0, thA0, thB0, kt, v0=V0_NM3) -> float:
    """K: (K_r, K_thA, K_thB, K_phA, K_phB, K_phC) in kJ/mol/nm^2 and kJ/mol/rad^2 (E = 0.5 K (x - x0)^2)."""
    num = 8 * math.pi ** 2 * v0 * math.sqrt(math.prod(K))
    den = r0 ** 2 * math.sin(thA0) * math.sin(thB0) * (2 * math.pi * kt) ** 3
    return -kt * math.log(num / den)


def main(argv=None) -> int:
    from ..spec.config import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--v0", type=float, default=V0_NM3)
    names = ("r", "thetaA", "thetaB", "phiA", "phiB", "phiC")
    for n in names:
        ap.add_argument(f"--{n}", default=n)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    t = a.temperature if a.temperature is not None else (cfg.extra.get("run") or {}).get("temperature_K")
    if t is None:
        raise SystemExit("no temperature: --temperature or run.temperature_K")
    bycv = {}
    for b in cfg.biases:
        if b.kind == "harmonic":
            for i, cv in enumerate(b.cvs):
                bycv[cv] = (float(b.parameters["kappa"][i]), float(b.parameters["at"][i]))
    want = [getattr(a, n) for n in names]
    missing = [w for w in want if w not in bycv]
    if missing:
        raise SystemExit(f"no harmonic bias on {missing}")
    K = [bycv[w][0] for w in want]
    x0 = [bycv[w][1] for w in want]
    kt = KB * float(t)
    dg = boresch_dg(K, x0[0], x0[1], x0[2], kt, a.v0)
    print(json.dumps({"dG_restraint_off_kJmol": dg, "kT": kt, "K": dict(zip(names, K)), "x0": dict(zip(names, x0)),
                      "v0_nm3": a.v0}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
