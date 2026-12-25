"""cvgraph.ablation configs, sharing report and table (2026-12-22, plan 12-16 ticket T135); no GPU."""
import pytest

pytestmark = [pytest.mark.cpu]
CVS = [{"name": "d1", "kind": "distance", "atoms": [0, 5]}, {"name": "d2", "kind": "distance", "atoms": [0, 5]},
       {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]}, {"name": "x", "kind": "distance", "atoms": [7, 8]},
       {"name": "c", "kind": "combine", "args": ["d1", "x"], "coefficients": [1.0, 2.0]}]
RAW = {"cvs": CVS, "biases": [{"name": "h", "kind": "harmonic", "cvs": ["d2", "t"], "kappa": [1.0, 2.0], "at": [0.1, 0.2]},
                              {"name": "w", "kind": "upper_wall", "cvs": ["c"], "kappa": 3.0, "at": 0.3}]}


def test_configs_keep_closure_and_terms():
    from om_sampling.cvgraph.ablation import configs
    from om_sampling.spec import config_from_dict
    c = configs(RAW)
    assert list(c) == ["all", "only_d2", "only_t", "only_c", "without_d2", "without_t", "without_c"]
    names = {k: [x["name"] for x in v["cvs"]] for k, v in c.items()}
    assert names["only_c"] == ["d1", "x", "c"] and names["only_t"] == ["t"] and names["without_c"] == ["d2", "t"]
    h = c["only_t"]["biases"]
    assert len(h) == 1 and h[0]["cvs"] == ["t"] and h[0]["kappa"] == [2.0] and h[0]["at"] == [0.2]
    for v in c.values():
        config_from_dict(v)
    with pytest.raises(ValueError, match="static"):
        configs(dict(RAW, biases=[]))


def test_report_and_summary():
    from om_sampling.cvgraph.ablation import report, summarise
    from om_sampling.spec import config_from_dict
    r = report(config_from_dict(RAW).cvs)
    assert r["duplicates"] == [["d1", "d2"]]
    assert {"cvs": ["d1", "t"], "atoms": 1, "of": [2, 4]} in r["shared_atoms"]
    s = summarise({"openmm": [0.1, 0.1, 0.1], "all": [0.5, 0.6, 0.5], "only_a": [0.3], "only_b": [0.35], "without_a": [0.4],
                   "without_b": [0.35]})
    assert s["all"] == pytest.approx(400) and s["cvs"]["a"] == {"alone": pytest.approx(200), "removal": pytest.approx(100)}
    assert s["sum_alone"] == pytest.approx(450)
