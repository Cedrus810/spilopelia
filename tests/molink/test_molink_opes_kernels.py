"""Kernel-sum OPES on the MOLINK leg (module 0.8.25 ok_*, molink_force.OpesKernelsNative, 2026-12-12; the MOLINK form of
IBS-OPES's LiveOPES3DModule). ala2 explicit water: y = 3 COMBINE projections of 6 heavy-atom distances; 700 random
kernels (capacity 1024). Reference: per y_j a MOLINKForce whose energy is y_j (cv_value_force: same float positions,
same COMBINE code), so B(y) and dB/dy come from numpy and the force is sum_j dB/dy_j F_{y_j} (energy to double
rounding; forces to float rounding, MOLINK returns forces at float precision). Checked: energy and forces
direct, the same inside a CustomCVForce (table written to the inner clone), an update of the table, the empty table
(B = pref log eps, no force). Needs OM_ES_MOLINK_BUILD and ost_geom_bias >= 0.8.25 (OM_ES_MOLINK_MODULES); the d > 4
cases (12-15, IBS-OPES 6D/7D mainline: direct d 6, projection dz 6 / 7 of 8 distances) need >= 0.8.26.
"""
import os

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest

from conftest import EPS64

EPS32 = float(np.finfo(np.float32).eps)

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("OM_ES_MOLINK_BUILD"), reason="OM_ES_MOLINK_BUILD not set")]
PAIRS = [(1, 8), (1, 14), (4, 14), (4, 16), (8, 16), (10, 18)]
EXTRA = [(5, 15), (6, 18)]          # 12-15: two more distances for the dz 6 / 7 projection (8 inputs)


def _cfg(ny=3, extra=()):
    from om_sampling.spec import config_from_dict
    rng = np.random.default_rng(3)
    d = [f"r{a}x{b}" for a, b in PAIRS]
    cvs = [{"name": n, "kind": "distance", "atoms": [a, b]} for n, (a, b) in zip(d, PAIRS)]
    cvs += [{"name": f"r{a}x{b}", "kind": "distance", "atoms": [a, b]} for a, b in extra]
    for j in range(ny):
        cvs.append({"name": f"y{j}", "kind": "combine", "args": d, "coefficients": rng.normal(0, 3, len(d)).tolist(),
                    "offsets": [0.4] * len(d), "powers": [1] * len(d)})
    return config_from_dict({"cvs": cvs, "biases": []})


def _b_numpy(y, c, is2, logw, log_z, log_eps, pref):
    if len(c) == 0:
        return pref * log_eps, np.zeros(c.shape[1])
    a = logw - 0.5 * (is2 * (y - c) ** 2).sum(1)
    m = a.max()
    w = np.exp(a - m)
    lp = m + np.log(w.sum())
    g = (w[:, None] * (-is2 * (y - c))).sum(0) / w.sum()
    x = lp - log_z
    return pref * np.logaddexp(x, log_eps), pref / (1 + np.exp(log_eps - x)) * g


@pytest.mark.parametrize("ny", [3, 6])
def test_kernel_opes_direct_nested_update(ny):
    import ala2_case
    from om_sampling.runtime.molink_force import OpesKernelsNative, PathAMolink, cv_value_force, periodic_marker
    case = ala2_case.load()
    cfg = _cfg(ny)
    ys = [f"y{j}" for j in range(ny)]

    def build(nested):
        system = case.make_system()
        scratch = mm.XmlSerializer.clone(system)
        pa = PathAMolink.from_config(cfg, scratch, case.topology)
        byname = {c.name: c for c in pa.cvs}
        ok = OpesKernelsNative(pa, ys, 1024)
        if nested:
            cv = mm.CustomCVForce("B")
            cv.addCollectiveVariable("B", ok.force)
            cv.addCollectiveVariable("pbc", periodic_marker())
            cv.setForceGroup(5)
            system.addForce(cv)
        else:
            ok.force.setForceGroup(5)
            system.addForce(ok.force)
        for j, n in enumerate(ys):
            f = cv_value_force(pa, byname, n, f"v{j}_")
            f.setForceGroup(10 + j)
            system.addForce(f)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": "double"})
        ctx.setPeriodicBoxVectors(*(case.box * u.nanometer))
        cvf = [system.getForce(i) for i in range(system.getNumForces())
               if isinstance(system.getForce(i), mm.CustomCVForce)]
        return ctx, ok, (cvf[0] if nested else None)

    def upload(ctx, ok, cvf, packed):
        if cvf is None:
            ok.set_values(ctx, packed)
        else:
            f, inner = OpesKernelsNative.inner_force(cvf, ctx, 0)
            ok.set_values(inner, packed, force=f)

    def ef(ctx, g):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))

    rng = np.random.default_rng(7)
    legs = {k: build(k == "nested") for k in ("direct", "nested")}
    ctx0 = legs["direct"][0]
    ctx0.setPositions(case.frames[0] * u.nanometer)
    y0 = np.array([ef(ctx0, 10 + j)[0] for j in range(ny)])
    n = 700
    tabs = []
    for log_z in (0.0, -2.5):
        c = y0 + rng.normal(0, 0.8, (n, ny))
        is2 = 1.0 / rng.uniform(0.3, 0.8, (n, ny)) ** 2
        logw = rng.normal(0, 1, n)
        tabs.append((c, is2, logw, log_z, -6.0, 18.0))
    tabs.append((np.zeros((0, ny)), np.ones((0, ny)), np.zeros(0), 0.0, -6.0, 18.0))   # empty table
    worst_e, worst_f, worst_nest = 0.0, 0.0, 0.0
    for t in tabs:
        for name, (ctx, ok, cvf) in legs.items():
            upload(ctx, ok, cvf, ok.pack(*t))
        for fr in case.frames[:8]:
            res = {}
            for name, (ctx, ok, cvf) in legs.items():
                ctx.setPositions(fr * u.nanometer)
                res[name] = ef(ctx, 5)
            ctx = legs["direct"][0]
            y = np.array([ef(ctx, 10 + j)[0] for j in range(ny)])
            Fy = [ef(ctx, 10 + j)[1] for j in range(ny)]
            b, dbdy = _b_numpy(y, *t)
            fexp = sum(dbdy[j] * Fy[j] for j in range(ny))
            e, f = res["direct"]
            worst_e = max(worst_e, abs(e - b) / max(1.0, abs(b)))
            # MOLINK forces come back at float precision (12-12: 6.4e-8 relative, ~2^-24): per element, the float
            # rounding of the four forces involved
            bound = EPS32 * (np.abs(f) + sum(abs(dbdy[j]) * np.abs(Fy[j]) for j in range(ny))) + 1e-12
            worst_f = max(worst_f, float((np.abs(f - fexp) / bound).max()))
            worst_nest = max(worst_nest, abs(res["nested"][0] - e), np.abs(res["nested"][1] - f).max())
            if len(t[0]) == 0:
                assert abs(e - 18.0 * -6.0) < 1e-12 and np.abs(f).max() == 0.0
    print(f"\n  kernel OPES d {ny}: rel |E - numpy| {worst_e:.2e}, |F - sum dB/dy F_y| / float bound {worst_f:.2f}, "
          f"nested vs direct {worst_nest:.2e}")
    assert worst_e <= 1e3 * EPS64
    assert worst_f <= 1.0
    assert worst_nest == 0.0


@pytest.mark.parametrize("dz", [3, 6, 7])
def test_kernel_opes_projection_in_table(dz):
    """Projection mode (module ok_dz, 12-12, asked by IBS-OPES): r = the 6 distances directly, y = A r + b with A (3 x 6)
    and b in the table, written after the Context exists. Before the fit (empty table, pref 0): B = 0, no force.
    Then A, b and 600 kernels in one upload, direct and inside a CustomCVForce (inner clone), and a second A. Reference:
    a value force per r_i; expected force sum_i (sum_j dB/dy_j A_ji) F_{r_i} (float rounding), energy numpy (double).
    dz 6 / 7 (12-15, module 0.8.26): r = 8 distances (PAIRS + EXTRA), kernels spread 0.5 instead of 0.8 so that
    log p stays above log eps (the force is then not just the floor's zero)."""
    import ala2_case
    from om_sampling.runtime.molink_force import OpesKernelsNative, PathAMolink, cv_value_force, periodic_marker
    case = ala2_case.load()
    extra = EXTRA if dz > 3 else ()
    cfg = _cfg(extra=extra)
    rs = [f"r{a}x{b}" for a, b in list(PAIRS) + list(extra)]
    spread = 0.8 if dz == 3 else 0.5

    def build(nested):
        system = case.make_system()
        scratch = mm.XmlSerializer.clone(system)
        pa = PathAMolink.from_config(cfg, scratch, case.topology)
        byname = {c.name: c for c in pa.cvs}
        ok = OpesKernelsNative(pa, rs, 1024, dz=dz)
        if nested:
            cv = mm.CustomCVForce("B")
            cv.addCollectiveVariable("B", ok.force)
            cv.addCollectiveVariable("pbc", periodic_marker())
            cv.setForceGroup(5)
            system.addForce(cv)
        else:
            ok.force.setForceGroup(5)
            system.addForce(ok.force)
        for i, n in enumerate(rs):
            f = cv_value_force(pa, byname, n, f"r{i}_")
            f.setForceGroup(10 + i)
            system.addForce(f)
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": "double"})
        ctx.setPeriodicBoxVectors(*(case.box * u.nanometer))
        cvf = [system.getForce(i) for i in range(system.getNumForces())
               if isinstance(system.getForce(i), mm.CustomCVForce)]
        return ctx, ok, (cvf[0] if nested else None)

    def upload(ctx, ok, cvf, packed):
        if cvf is None:
            ok.set_values(ctx, packed)
        else:
            f, inner = OpesKernelsNative.inner_force(cvf, ctx, 0)
            ok.set_values(inner, packed, force=f)

    def ef(ctx, g):
        st = ctx.getState(getEnergy=True, getForces=True, groups={g})
        return (st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))

    legs = {k: build(k == "nested") for k in ("direct", "nested")}
    for name, (ctx, ok, cvf) in legs.items():                     # before the fit: the empty table
        ctx.setPositions(case.frames[0] * u.nanometer)
        e, f = ef(ctx, 5)
        assert e == 0.0 and np.abs(f).max() == 0.0
    rng = np.random.default_rng(11)
    ctx0 = legs["direct"][0]
    r0 = np.array([ef(ctx0, 10 + i)[0] for i in range(len(rs))])
    worst_e, worst_f, worst_nest, above = 0.0, 0.0, 0.0, []
    for t in range(2):
        A = rng.normal(0, 3, (dz, len(rs)))
        b = rng.normal(0, 1, dz)
        y0 = A @ r0 + b
        n = 600
        tab = (y0 + rng.normal(0, spread, (n, dz)), 1.0 / rng.uniform(0.3, 0.8, (n, dz)) ** 2, rng.normal(0, 1, n),
               -1.0, -6.0, 18.0)
        for name, (ctx, ok, cvf) in legs.items():
            upload(ctx, ok, cvf, ok.pack(*tab, A=A, b=b))
        for fr in case.frames[:8]:
            res = {}
            for name, (ctx, ok, cvf) in legs.items():
                ctx.setPositions(fr * u.nanometer)
                res[name] = ef(ctx, 5)
            r = np.array([ef(ctx0, 10 + i)[0] for i in range(len(rs))])
            Fr = [ef(ctx0, 10 + i)[1] for i in range(len(rs))]
            bv, dbdy = _b_numpy(A @ r + b, *tab)
            dbdr = dbdy @ A
            fexp = sum(dbdr[i] * Fr[i] for i in range(len(rs)))
            e, f = res["direct"]
            above.append(bv > 18.0 * -6.0 + 1e-6)
            worst_e = max(worst_e, abs(e - bv) / max(1.0, abs(bv)))
            bound = EPS32 * (np.abs(f) + sum(abs(dbdr[i]) * np.abs(Fr[i]) for i in range(len(rs)))) + 1e-12
            worst_f = max(worst_f, float((np.abs(f - fexp) / bound).max()))
            worst_nest = max(worst_nest, abs(res["nested"][0] - e), np.abs(res["nested"][1] - f).max())
    print(f"\n  kernel OPES ok_dz {dz} of {len(rs)}: rel |E - numpy| {worst_e:.2e}, |F - ref| / float bound "
          f"{worst_f:.2f}, nested vs direct {worst_nest:.2e}, frames above the floor {sum(above)} / {len(above)}")
    assert worst_e <= 1e3 * EPS64
    assert worst_f <= 1.0
    assert worst_nest == 0.0
