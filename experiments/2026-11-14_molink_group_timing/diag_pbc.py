"""Why PLUMED disagrees on gyrh / dcomb (RESULTS.md): the three group-unwrapping rules on the DHFR crd structure,
(a) ours (x0 + mic(xi - x0), contract §1 / docs/cv_gyrate_position_secondary.md), (b) PLUMED's chaining in the given
order (x_i = x_{i-1} + mic(x_i - x_{i-1})), (c) raw; restraint energies 0.5 k (s - at)^2 vs the energies the three legs
logged at crd (timing/compare_t16.log). CPU only."""
import os
import numpy as np
import openmm.app as app, openmm.unit as u, openmmtools
d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
x = np.array(crd.positions.value_in_unit(u.nanometer)); box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
s = prm.createSystem(); m = np.array([s.getParticleMass(i).value_in_unit(u.dalton) for i in range(s.getNumParticles())])
top = prm.topology
prot = [r for r in top.residues() if any(a.name == "CA" for a in r.atoms())]
ca = [a.index for r in prot for a in r.atoms() if a.name == "CA"]
heavy = [a.index for r in prot for a in r.atoms() if a.element is not None and a.element.symbol != "H"]
def mic(v):
    v = v.copy()
    for k in (2, 1, 0):
        v = v - np.floor(v[..., k:k + 1] / box[k, k] + 0.5) * box[k]
    return v
def unwrap(idx, rule):
    p = x[idx]
    if rule == "a": return p[0] + mic(p - p[0])
    if rule == "c": return p.copy()
    out = p.copy()
    for i in range(1, len(p)): out[i] = out[i - 1] + mic(p[i] - out[i - 1])
    return out
def rg(idx, w, rule):
    p = unwrap(idx, rule); c = (w[:, None] * p).sum(0) / w.sum()
    return np.sqrt((w * ((p - c) ** 2).sum(1)).sum() / w.sum())
def com(idx, rule):
    p = unwrap(idx, rule); w = m[idx]; return (w[:, None] * p).sum(0) / w.sum()
E = lambda v, at: 0.5 * 100.0 * (v - at) ** 2
print(f"box diag {np.diag(box)}; protein heavy span (raw) {np.ptp(x[heavy], axis=0)} nm")
for name, idx, w in (("gyrca", ca, np.ones(len(ca))), ("gyrh", heavy, m[heavy])):
    print(name, "  ".join(f"{r}: Rg {rg(idx, w, r):.6f} E {E(rg(idx, w, r), 1.6):.6g}" for r in "abc"))
for r in "abc":
    dd = np.linalg.norm(mic(com(heavy[-600:], r) - com(heavy[:600], r)))
    print(f"dcomb rule {r}: d {dd:.6f} E {E(dd, 1.0):.6g}")
print("logged at crd: gyrca torch 0.259110928 molink 0.259110188 plumed 0.259110214; gyrh torch 0.000328571 molink 0.000328494 "
      "plumed 0.0588300; dcomb torch 13.6753845 molink 13.6754279 plumed 7.2141847")
