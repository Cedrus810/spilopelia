"""OPES table blocks (2026-11-25, user "修一修"; sidecar/methods/opes.py grid_values): the per-block node sums are cached and
only blocks whose kernels changed are recomputed. No GPU, no PLUMED.

For every case of test_opes_replay (periodic / non-periodic, 1-D / 2-D, compression with and without recursive merges, no
compression), with TABLE_BLOCK = 8 so that a few hundred kernels make many blocks:
  1. after every update the cached table == the table a fresh OPESMethod rebuilds from state() (load + grid_values),
     bit for bit (the cache is a pure speed-up; an exact resume rebuilds it), checked every 7th update and at the end;
  2. vs the pre-2026-11-25 single-sequence sum over all kernels: the probability on every node within 2 (n - 1) eps
     relative, n = number of kernels (each ordering of a sum of n non-negative terms is within (n - 1) eps of the exact
     sum, Higham Accuracy and Stability §4.2), so the two differ at most by twice that;
  3. the run actually exercises merges that delete a kernel (recursive merges) in at least one case.
"""
import math

import numpy as np
import pytest

from conftest import EPS64
from test_opes_replay import CASES, PACE, DT, _config, _walk
from om_sampling.sidecar.methods import opes as opes_mod
from om_sampling.sidecar.methods.opes import OPESMethod

SHRINKS = {}


@pytest.mark.parametrize("name", list(CASES))
def test_table_blocks(name, monkeypatch):
    monkeypatch.setattr(opes_mod, "TABLE_BLOCK", 8)
    d, periodic, extra, n, seed = CASES[name]
    cfg = _config(d, periodic, extra)
    cv = _walk(n, d, periodic, seed)
    m = OPESMethod(cfg, {})
    size = int(np.prod(m.grid.nbin))
    checked, shrinks, worst = 0, 0, 0.0
    for k in range(n):
        nk0 = len(m.kernels)
        m.on_sample({"step": k * PACE, "sim_time_ps": k * PACE * DT, "cv": list(cv[k]), "update": True,
                     "initial": k == 0})
        shrinks += len(m.kernels) < nk0
        v = m.grid_values()
        if k % 7 == 0 or k == n - 1:
            fresh = OPESMethod(cfg, {})
            fresh.load(m.state())
            vf = fresh.grid_values()
            assert np.array_equal(v.view(np.uint64), vf.view(np.uint64)), f"update {k}: cached != rebuilt"
            checked += 1
    # 2. vs one sequence over all kernels (the pre-2026-11-25 sum)
    nk = len(m.kernels)
    H = np.array([x[0] for x in m.kernels])
    C = np.array([x[1] for x in m.kernels]).reshape(nk, m.d)
    S = np.array([x[2] for x in m.kernels]).reshape(nk, m.d)
    p_old = m._kernel_sums(H, C, S, size)
    p_new = np.zeros(tuple(reversed(m.grid.nbin)))     # 2026-11-27 (1126-03): blocks cached as (support box, values)
    for blk in m._table_cache["sums"]:
        if blk is not None:
            p_new[blk[0]] += blk[1]
    p_new = p_new.reshape(size)
    pos = p_old > 0
    worst = float(np.max(np.abs(p_new[pos] - p_old[pos]) / p_old[pos])) if pos.any() else 0.0
    bound = 2 * max(nk - 1, 1) * EPS64
    SHRINKS[name] = shrinks
    print(f"\n  {name}: {n} updates, {nk} kernels ({math.ceil(nk / 8)} blocks of 8), {shrinks} updates removed a kernel; "
          f"cached == rebuilt at {checked} checks; vs single sequence: max rel {worst:.1e} (bound {bound:.1e})")
    assert worst <= bound


def test_some_case_deletes_kernels():
    if len(SHRINKS) < len(CASES):
        pytest.skip("needs the parametrized cases of this module in the same session")
    assert sum(SHRINKS.values()) > 0, SHRINKS
