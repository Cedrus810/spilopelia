"""Kernel-sum OPES with large tables and with angles (2026-12-24, modules 0.8.27 ok_per and 0.8.31 two passes above ok_split = 1024
kernels), ala2. Reference: numpy on the CV values and forces the module itself gives for each CV (cv_value_force), as
test_molink_opes_kernels.py; an angle's exponent term is is2 (1 - cos(y - c)). Each case at 1024 kernels (one pass), 1025 and 5000 (two
passes), and the same tables with the passes forced the other way (ok_split 2^30 / 0).

Tolerances: energy 1e3 eps64 relative, forces the float rounding of the forces involved, both as in test_molink_opes_kernels.py. One pass against
two: the grouping of the sum changes, so energies within the same 1e3 eps64; forces, returned in float, within the same float bound."""
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64

EPS32 = float(np.finfo(np.float32).eps)
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
CVS = [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}, {"name": "psi", "kind": "torsion", "atoms": "psi:1"}] + \
      [{"name": f"r{a}x{b}", "kind": "distance", "atoms": [a, b]} for a, b in ((1, 8), (1, 14), (4, 14), (4, 16))]
CASES = {"distances": ["r1x8", "r1x14", "r4x14"], "angles": ["phi", "psi"], "mixed": ["phi", "r1x8", "psi", "r4x16", "r1x14"]}
SIZES = (1024, 1025, 5000)


def _bias(y, per, c, is2, logw, log_z, log_eps, pref):
    d = y - c
    a = logw - np.where(per, 2 * is2 * np.sin(d / 2) ** 2, 0.5 * is2 * d ** 2).sum(1)
    w = np.exp(a - a.max())
    x = a.max() + np.log(w.sum()) - log_z
    g = (w[:, None] * -np.where(per, is2 * np.sin(d), is2 * d)).sum(0) / w.sum()
    return pref * np.logaddexp(x, log_eps), pref / (1 + np.exp(log_eps - x)) * g


@pytest.mark.parametrize("case", list(CASES))
def test_large_tables(case, monkeypatch):
    import ala2_case
    from om_sampling.runtime import molink_force as mf
    from om_sampling.spec import config_from_dict
    if mf.module_version() < (0, 8, 31):
        pytest.skip("module < 0.8.31")
    ala, names = ala2_case.load(), CASES[case]
    cfg = config_from_dict({"cvs": CVS, "biases": []})
    build = mf.OpesKernelsNative.build_config
    system = ala.make_system()
    pa = mf.PathAMolink.from_config(cfg, mm.XmlSerializer.clone(system), ala.topology)
    byname = {c.name: c for c in pa.cvs}
    oks = {}
    for g, split in enumerate((None, 1 << 30, 0)):                          # default, one pass, two passes
        def with_split(*a, _s=split, **k):
            c, lists = build(*a, **k)
            if _s is not None:
                c["ok_split"] = [_s]
            return c, lists
        monkeypatch.setattr(mf.OpesKernelsNative, "build_config", staticmethod(with_split))
        oks[split] = mf.OpesKernelsNative(pa, names, 8192)
        oks[split].force.setForceGroup(5 + g)
        system.addForce(oks[split].force)
    for j, n in enumerate(names):
        f = mf.cv_value_force(pa, byname, n, f"v{j}_")
        f.setForceGroup(10 + j)
        system.addForce(f)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    ctx.setPeriodicBoxVectors(*(ala.box * u.nanometer))

    def ef(g):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        return st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    per = np.array([byname[n].period > 0 for n in names])
    rng = np.random.default_rng(24)
    ctx.setPositions(ala.frames[0] * u.nanometer)
    y0 = np.array([ef(10 + j)[0] for j in range(len(names))])
    frames = [ala.frames[k] + rng.normal(0, 0.01, ala.frames[k].shape) for k in range(6)]
    for n in SIZES:
        # angles over the whole circle (centers next to +-pi on both sides); distances around the frame
        c = np.where(per, rng.uniform(-np.pi, np.pi, (n, len(names))), y0 + rng.normal(0, 0.05, (n, len(names))))
        is2 = 1.0 / np.where(per, rng.uniform(0.2, 0.6, c.shape), rng.uniform(0.02, 0.05, c.shape)) ** 2
        tab = (c, is2, rng.normal(0, 1, n), 1.0, -12.0, 18.0)
        for ok in oks.values():
            ok.set_values(ctx, ok.pack(*tab))
        we = wf = pe = pf = 0.0
        above = 0
        for x in frames:
            ctx.setPositions(x * u.nanometer)
            y, F = np.array([ef(10 + j)[0] for j in range(len(names))]), [ef(10 + j)[1] for j in range(len(names))]
            b, g = _bias(y, per, *tab)
            above += b > 18.0 * -12.0 + 1e-6
            r = {s: ef(5 + k) for k, s in enumerate(oks)}
            e, f = r[None]
            bound = EPS32 * (np.abs(f) + sum(abs(g[j]) * np.abs(F[j]) for j in range(len(names)))) + 1e-12
            we = max(we, abs(e - b) / max(1.0, abs(b)))
            wf = max(wf, float((np.abs(f - sum(g[j] * F[j] for j in range(len(names)))) / bound).max()))
            pe = max(pe, abs(r[1 << 30][0] - r[0][0]) / max(1.0, abs(b)))
            pf = max(pf, float((np.abs(r[1 << 30][1] - r[0][1]) / bound).max()))
            same = r[1 << 30] if n <= 1024 else r[0]                        # the default takes one pass up to 1024 kernels, two above
            assert e == same[0] and np.array_equal(f, same[1])
        print(f"\n  {case} n {n}: rel |E - numpy| {we:.1e}, |F - ref| / float bound {wf:.2f}; one pass against two: E {pe:.1e}, F / bound {pf:.2f}; "
              f"{above} of {len(frames)} frames above the floor")
        assert above > 0 and we <= 1e3 * EPS64 and wf <= 1.0
        assert pe <= 1e3 * EPS64 and pf <= 1.0
