"""`python -m om_sampling` listing (2026-12-16, TODOLIST 1215 H79): tools found by their main(), docstring lines."""
import pytest

pytestmark = [pytest.mark.cpu]


def test_listing(capsys):
    from om_sampling.__main__ import main, tools
    names = {m for m, _ in tools("analysis")} | {m for m, _ in tools("runtime")}
    for m in ("om_sampling.analysis.umbrella", "om_sampling.analysis.fes_compare", "om_sampling.runtime.remd",
              "om_sampling.runtime.hrex", "om_sampling.runtime.alchemy", "om_sampling.runtime.api"):
        assert m in names, m
    assert main(["analysis"]) == 0 and "[analysis]" in capsys.readouterr().out
