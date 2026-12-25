"""Multiple walkers sharing one OPES_METAD (docs/design_multibias.md §3, TODOLIST 1120-08): OPESMethod.on_round vs
PLUMED OPES_METAD ... WALKERS_MPI (`mpirun -np N plumed driver --multi N`, diagnostics.opes_replay_multi). No GPU, no
torch; needs plumed4dev + mpirun (PLUMED host).

N synthetic CV series (one per walker, same steps) are fed round by round: at every PACE step the update samples of all
walkers go to on_round in walker order (MultiWorker strict). Compared, as in test_opes_replay:
  * every deposited kernel (walker 0's KERNELS file, round by round, walker 0 first): centre (identical), sigma, height,
    logweight;
  * every walker's V(s_w) before the round (its COLVAR.r), and rct / zed / neff / nker after the round;
  * the final compressed kernels and counters (STATE).
Tolerance: as test_opes_replay (10x the rounding noise measured with the kernel sums of P(s) in reverse order, floor
64 eps of the quantity's scale). With 3 walkers PLUMED's MPI_Allreduce may sum the walkers' heights in another order;
that is one rounding of a sum of 3 positive doubles, inside the 64 eps floor.
Negative control: the same samples deposited one walker at a time (async semantics: each kernel sees the previous
walker's kernel, counter +1 per kernel, Zed per kernel) must differ from PLUMED by more than 100x the tolerance.
"""

import math
import os

import numpy as np
import pytest

from conftest import OUT
from test_opes_replay import PACE, DT, _config, _walk, _Reversed, _noise_and_tol, _final
from om_sampling.diagnostics.plumed_driver import opes_replay_multi
from om_sampling.sidecar.methods.opes import OPESMethod

pytestmark = [pytest.mark.plumed]

CASES = {
    # name: (walkers, d, periodic, bias parameters beyond the defaults, samples per walker, seed)
    "w2_p2": (2, 2, True, {"sigma": [0.35, 0.3], "barrier": 30.0}, 200, 41),
    "w3_np1": (3, 1, False, {"sigma": [0.06], "barrier": 20.0}, 200, 42),
    "w2_inf_fixed": (2, 2, True, {"sigma": [0.35, 0.3], "barrier": 30.0, "biasfactor": "inf", "fixed_sigma": True,
                                  "compression_threshold": 0.8}, 150, 43),
}


def run_rounds(cfg, cvs, cls=OPESMethod, sequential=False):
    """Feed N series round by round. Per round: per-walker V before it, then (rct, zed, neff, nker) after it."""
    m = cls(cfg, {"walkers": len(cvs)})
    nw, (n, d) = len(cvs), cvs[0].shape
    V, after = np.zeros((n, nw)), []
    for k in range(n):
        samples = []
        for w in range(nw):
            x = [m.grid.bring_back(i, float(cvs[w][k, i])) for i in range(d)]
            V[k, w] = m.bias_and_derivatives(x)[0]
            samples.append({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cvs[w][k]), "update": True,
                            "initial": k == 0, "walker_id": w})
        if sequential:
            for s in samples:
                m.on_sample(s)
        else:
            m.on_round(samples, rescale=True)
        after.append([m.kbt * math.log(m.sum_weights / m.counter), m.zed,
                      (1 + m.sum_weights) ** 2 / (1 + m.sum_weights2), len(m.kernels)])
    K = np.array([[r["time_ps"], *r["center"], *r["sigma"], r["height"], r["logweight"]] for r in m.new_hills])
    return {"V": V, "after": np.array(after), "kernels": K, "method": m}


def _compare(name):
    nw, d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    bias = cfg.biases[0]
    cvs = [_walk(n, d, periodic, seed + 100 * w) for w in range(nw)]
    ours, rev = run_rounds(cfg, cvs), run_rounds(cfg, cvs, cls=_Reversed)
    steps = [k * PACE for k in range(n)]
    pl = opes_replay_multi(os.path.join(OUT, "opes_multi", name), steps, [s * DT for s in steps], cvs,
                           list(bias.cvs), [2 * math.pi if periodic else 0.0] * d, bias, PACE, DT)
    m, K, Kr, PK = ours["method"], ours["kernels"], rev["kernels"], pl["kernels"]
    print(f"\n{name}: {nw} walkers, d={d} {'periodic' if periodic else 'non-periodic'} {extra}; {n} rounds, "
          f"{len(K)} kernels deposited, {len(m.kernels)} after compression")
    assert PK.shape == K.shape == (nw * (n - 1), 2 * d + 3), (PK.shape, K.shape)
    out = {"centre": (float(np.abs(PK[:, 1:1 + d] - K[:, 1:1 + d]).max()), 0.0)}
    for col, label in ((slice(1 + d, 1 + 2 * d), "sigma"), (slice(1 + 2 * d, 2 + 2 * d), "height")):
        rel = lambda A, B: np.abs(A[:, col] - B[:, col]) / np.abs(B[:, col])
        noise, tol = _noise_and_tol(rel(Kr, K), np.zeros(1), 1.0)
        out[label] = (float(rel(PK, K).max()), tol, noise)
    noise, tol = _noise_and_tol(Kr[:, -1], K[:, -1], max(1.0, float(np.abs(K[:, -1]).max())))
    out["logweight"] = (float(np.abs(PK[:, -1] - K[:, -1]).max()), tol, noise)
    PV = np.stack([c[:, 1 + d] for c in pl["colvar"]], axis=1)
    noise, tol = _noise_and_tol(rev["V"], ours["V"], float(np.abs(ours["V"]).max()))
    out["V"] = (float(np.abs(PV - ours["V"]).max()), tol, noise)
    A, Ar = ours["after"], rev["after"]
    for w, c in enumerate(pl["colvar"]):   # every walker reports the same shared rct / zed / neff / nker
        for j, label in enumerate(("rct", "zed", "neff")):
            a, ar, p_ = A[:, j], Ar[:, j], c[:, 2 + d + j]
            if label == "rct":
                noise, tol = _noise_and_tol(ar, a, max(1.0, float(np.abs(a).max())))
                v = float(np.abs(p_ - a).max())
            else:
                noise, tol = _noise_and_tol(ar / a, np.ones_like(a), 1.0)
                v = float(np.abs(p_ / a - 1).max())
            if label not in out or v > out[label][0]:
                out[label] = (v, tol, noise)
        assert int(np.abs(c[:, 5 + d] - A[:, 3]).max()) == 0, f"nker differs (walker {w})"
    st, F, Fr = pl["state"], _final(m), _final(rev["method"])
    assert len(st["kernels"]) == len(F), (len(st["kernels"]), len(F))
    assert int(st["counter"]) == m.counter
    fin = {}
    for col, label, relq in ((slice(0, d), "centre", False), (slice(d, 2 * d), "sigma", True),
                             (slice(2 * d, 2 * d + 1), "height", True)):
        if relq:
            noise, tol = _noise_and_tol(Fr[:, col] / F[:, col], np.ones(1), 1.0)
            fin[label] = (float(np.abs(st["kernels"][:, col] / F[:, col] - 1).max()), tol, noise)
        else:
            noise, tol = _noise_and_tol(Fr[:, col], F[:, col], math.pi)
            fin[label] = (float(np.abs(st["kernels"][:, col] - F[:, col]).max()), tol, noise)
    fin["zed"] = (abs(st["zed"] / m.zed - 1), out["zed"][1], out["zed"][2])
    fin["sum_weights"] = (abs(st["sum_weights"] / m.sum_weights - 1), out["rct"][1] / m.kbt, out["rct"][2] / m.kbt)
    for label, v in out.items():
        print(f"  {label:10s} vs PLUMED: max|d| {v[0]:.2e}" + (f" (tol {v[1]:.1e}, noise {v[2]:.1e})" if len(v) > 2
                                                              else " (identical required)"))
    for label, v in fin.items():
        print(f"  final {label:11s} vs PLUMED STATE: max|d| {v[0]:.2e} (tol {v[1]:.1e}, noise {v[2]:.1e})")
    assert out["centre"][0] == 0.0
    for label, v in list(out.items())[1:] + list(fin.items()):
        assert v[0] <= v[1], (label, v)
    return ours, cfg, cvs, pl, out


@pytest.mark.parametrize("name", list(CASES))
def test_opes_multiwalker_matches_plumed(name):
    ours, *_ = _compare(name)
    nw, d, periodic, extra, n, seed = CASES[name]
    assert ours["method"].counter == 1 + nw * (n - 1)
    if extra.get("compression_threshold", 1.0) != 0:
        assert len(ours["method"].kernels) < nw * (n - 1), "compression must be exercised"


def test_sequential_deposition_is_resolved():
    """Async-style deposition (one walker at a time) is a different algorithm; the comparison must see it."""
    ours, cfg, cvs, pl, out = _compare("w2_p2")
    seq = run_rounds(cfg, cvs, sequential=True)
    d = CASES["w2_p2"][1]
    PK, SK = pl["kernels"], seq["kernels"]
    rel = float(np.max(np.abs(SK[:, 1 + 2 * d] / PK[:, 1 + 2 * d] - 1)))
    print(f"  negative control sequential deposition: max rel height change {rel:.2e} (tol {out['height'][1]:.1e})")
    assert rel > 100 * out["height"][1]
