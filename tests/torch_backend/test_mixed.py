"""PathABias in mixed precision (float32 positions/torch math) on CUDA, CUDA Graphs on and off.

Tolerance (path A / G0 rule): noise = max |native mixed - native double| for the same bias (diagnostics.native_mirror,
same frames); tol = 10 x noise.
Double precision is NOT judged against the native mirror: its CustomCVForce forces are off from PLUMED by up to 3.4e-7
(experiments/2026-10-15_phase1/diag_native_double.log; magnitudes consistent with inner-CV forces quantized at 2^-32
times dV/ds, not further verified), while TorchForce is within 9.3e-9 of PLUMED. The double-precision authority is
tests/plumed_driver/test_plumed.py; here the double numbers are only printed.
The cross-molecule group CV (cenm) is left out here: native centroid forces cannot unwrap across molecules; it is
covered in double by test_cvset (numpy) and test_plumed.
"""

import pytest

import numpy as np

from ala2_case import context, energy_forces

pytestmark = [pytest.mark.gpu]

def test_mixed_and_native(ala2):
    from om_sampling.diagnostics.native_mirror import native_force
    from om_sampling.runtime.openmm_torchforce import PathABias
    cvs = [c for c in ala2.cvs if c.name != "cenm"]
    biases = [b for b in ala2.biases if "cenm" not in b.cvs]
    res = {}
    for prec in ("mixed", "double"):
        for tag in ("graphs", "nographs", "native"):
            system = ala2.make_system()
            if tag == "native":
                f = native_force(cvs, biases, ala2.masses); f.setForceGroup(1); system.addForce(f)
            else:
                PathABias(cvs, biases, system, ala2.topology, force_group=1, cuda_graphs=(tag == "graphs"))
            ctx = context(system, prec)
            r = [energy_forces(ctx, f, ala2.box) for f in ala2.frames]
            res[prec, tag] = (np.array([x[0] for x in r]), np.array([x[1] for x in r]))
            del ctx
    En, Fn = res["double", "native"]
    nE = np.abs(res["mixed", "native"][0] - En).max()
    nF = np.abs(res["mixed", "native"][1] - Fn).max()
    print(f"  |E| <= {np.abs(En).max():.1f} kJ/mol, |F| <= {np.abs(Fn).max():.1f} kJ/mol/nm; "
          f"noise (native mixed - double): E {nE:.1e} F {nF:.1e}")
    ok = True
    for tag in ("graphs", "nographs"):
        dE = np.abs(res["mixed", tag][0] - En).max(); dF = np.abs(res["mixed", tag][1] - Fn).max()
        print(f"  torch mixed {tag:8s} vs native double: dE {dE:.1e} (tol {10 * nE:.1e})  dF {dF:.1e} (tol {10 * nF:.1e})")
        ok &= dE <= 10 * nE and dF <= 10 * nF
        dE = np.abs(res["double", tag][0] - En).max(); dF = np.abs(res["double", tag][1] - Fn).max()
        print(f"  [info] torch double {tag:8s} vs native double: dE {dE:.1e}  dF {dF:.1e}")
    dG = np.abs(res["double", "graphs"][1] - res["double", "nographs"][1]).max()
    print(f"  [info] torch double graphs vs no graphs: dF {dG:.1e}")
    assert ok
