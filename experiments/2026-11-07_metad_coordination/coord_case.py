"""The heavy CV of this experiment (user 2026-11-07 "好的我们继续吧"; handover 11-06 next step 3: MetaD on a heavy CV):
DHFR (openmmtools JAC), coordination of protein heavy atoms [0:316] x [316:632] (99,856 pairs), r0 0.6 nm, nn 6, no
cutoff (= experiments/2026-11-07_molink_coordination coord316). 1D WT-MetaD on it: sigma 10, height 1.2, pace 500,
biasfactor 6, 300 K, grid [s0 - 400, s0 + 400] with 800 bins, s0 = s at the crd positions (numpy reference)."""
import os

import numpy as np
import openmm.app as app
import openmm.unit as u
import openmmtools

N = 316
SIGMA, HEIGHT, PACE, BIASFACTOR, TEMP, HALF, BINS = 10.0, 1.2, 500, 6.0, 300.0, 400.0, 800


def dhfr():
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    return d, prm, crd


def groups(prm):
    prot = [r for r in prm.topology.residues() if any(x.name == "CA" for x in r.atoms())]
    heavy = [x.index for r in prot for x in r.atoms() if x.element is not None and x.element.symbol != "H"]
    return heavy[:N], heavy[N:2 * N]


def s0_at_crd():
    from om_sampling.cv import reference as cref
    from om_sampling.spec import CVSpec
    d, prm, crd = dhfr()
    a, b = groups(prm)
    pos = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    cv = CVSpec("coord", "coordination", (tuple(a), tuple(b)), True, {"r0": 0.6, "nn": 6})
    return float(cref.evaluate([cv], pos, box, None)["coord"])


def grid():
    s0 = round(s0_at_crd(), 1)
    return s0, s0 - HALF, s0 + HALF
