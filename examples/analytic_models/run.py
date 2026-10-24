"""Native one-particle smoke on a separable potential; exports samples and exact Cartesian x FES.

PYTHONPATH=src python examples/analytic_models/run.py --model doublewell --steps 100
Short output is for plumbing only, not an equilibrium or rate estimate.
"""
import argparse
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as u

from om_sampling.models import DoubleWell2D, Harmonic2D


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["harmonic", "doublewell"], default="doublewell")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--platform", default="Reference")
    ap.add_argument("--outdir", default="experiments/2026-10-18_analytic_models/smoke")
    a = ap.parse_args()
    if a.steps < 1 or a.stride < 1:
        ap.error("steps and stride must be positive")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=False)  # preserve earlier evidence; use a new directory for each run
    model = DoubleWell2D() if a.model == "doublewell" else Harmonic2D()
    system = model.create_system()
    integ = mm.LangevinMiddleIntegrator(300*u.kelvin, 10/u.picosecond, .001*u.picoseconds)
    integ.setRandomNumberSeed(1729)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(a.platform))
    ctx.setPositions([[-.5, 0, 0]])
    ctx.setVelocitiesToTemperature(300*u.kelvin, 1730)
    rows = []
    step = 0
    while step < a.steps:
        n = min(a.stride, a.steps-step)
        integ.step(n)
        step += n
        st = ctx.getState(getPositions=True)
        rows.append([step, *st.getPositions(asNumpy=True).value_in_unit(u.nanometer)[0]])
    np.savetxt(out/"positions.dat", rows, header="step x_nm y_nm z_nm")
    x = np.linspace(-1, 1, 401)
    np.savetxt(out/"exact_fes_x.dat", np.column_stack((x, model.exact_fes_x(x))), header="x_nm F_x_kJ_mol_plus_constant")
    print(f"{a.model}: {a.steps} steps on {a.platform}; samples and exact F_x in {out}")


if __name__ == "__main__":
    main()
