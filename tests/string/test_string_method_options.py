"""StringMethod option fixed_metric (docs/STATUS.md T2: the wrong-metric negative control of S-V3), no MD.
Synthetic samples with a non-trivial readout metric: the default evolves with the readout average <M> (decision S3);
with fixed_metric every image evolves with the given matrix and the readout average is logged as metric_readout; both
equal string_method.iterate called directly (bitwise: same arithmetic). Invalid matrices are refused."""


import numpy as np
import pytest

import string_case as C
from om_sampling.sidecar.methods import string_method as S
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.cpu]
N_IMG, DISCARD, STEP = 4, 50, 200


def _run(fixed=None):
    cd = C.config_dict(N_IMG, discard=DISCARD)
    if fixed is not None:
        cd["sidecar"]["string"]["fixed_metric"] = fixed
    cfg = config_from_dict(cd)
    opts = dict(cd["sidecar"])
    m = S.StringMethod(cfg, opts)
    rng = np.random.default_rng(7)
    m.on_round([{"step": 0, "walker_id": w} for w in range(N_IMG)], False)
    z0 = m.z.copy()
    sum_d, sum_m, cnt = np.zeros((N_IMG, 2)), np.zeros((N_IMG, 2, 2)), np.zeros(N_IMG)
    for step in range(25, STEP + 1, 25):
        for w in range(N_IMG):
            xy = z0[w] + rng.normal(0, 0.02, 2)
            full = np.eye(6)
            a = rng.uniform(0.05, 0.2)
            full[4:, 4:] = [[a, 0.3 * a], [0.3 * a, 2 * a]]               # metric of the CVs (x, y), others unused
            m.on_walker_sample({"step": step, "walker_id": w, "initial": False, "cv": [0, 0, 0, 0, *xy],
                                "metric": full.tolist()})
            if step > DISCARD:
                sum_d[w] += xy - z0[w]
                sum_m[w] += full[4:, 4:]
                cnt[w] += 1
    m.on_round([{"step": STEP, "walker_id": w} for w in range(N_IMG)], False)
    rec = m.new_records[-1]
    g = -np.array(cd["biases"][0]["kappa"])[None] * (sum_d / cnt[:, None])
    readout = sum_m / cnt[:, None, None]
    return m, rec, z0, g, readout, cd


def test_default_uses_readout_metric():
    m, rec, z0, g, readout, cd = _run()
    assert "metric_readout" not in rec
    assert np.allclose(rec["metric"], readout, rtol=0, atol=1e-15)
    expect = S.iterate(z0, g, readout, cd["sidecar"]["string"]["h"], [1.0, 1.0], [0.0, 0.0])
    assert np.abs(np.array(rec["z_new"]) - expect).max() <= 1e-15


def test_fixed_metric_is_used_and_readout_logged():
    fixed = [[1 / 12, 0.0], [0.0, 1 / 12]]
    m, rec, z0, g, readout, cd = _run(fixed)
    assert np.array_equal(np.array(rec["metric"]), np.broadcast_to(np.array(fixed), (N_IMG, 2, 2)))
    assert np.allclose(rec["metric_readout"], readout, rtol=0, atol=1e-15)
    expect = S.iterate(z0, g, np.broadcast_to(np.array(fixed), (N_IMG, 2, 2)), cd["sidecar"]["string"]["h"],
                       [1.0, 1.0], [0.0, 0.0])
    assert np.abs(np.array(rec["z_new"]) - expect).max() <= 1e-15
    # negative control: the readout metric here is not I/12, so the two runs must evolve differently
    _, rec_default, *_ = _run()
    assert np.abs(np.array(rec["z_new"]) - np.array(rec_default["z_new"])).max() > 1e-6


@pytest.mark.parametrize("bad", [[[1.0, 0.0]], [[1.0, 0.5], [0.0, 1.0]], [[1.0, 0.0], [0.0, -1.0]]])
def test_fixed_metric_refused(bad):
    cd = C.config_dict(N_IMG, discard=DISCARD)
    cd["sidecar"]["string"]["fixed_metric"] = bad
    with pytest.raises(ValueError, match="fixed_metric"):
        S.StringMethod(config_from_dict(cd), dict(cd["sidecar"]))
