"""Shared fixtures. Run from the project root with the openmm_dev environment:
    PYTHONPATH=src:/home/ruigengji/molink python -m pytest tests/<dir> -s
Every test prints the compared quantities, their noise and tolerance (global rule §8 / v0.3 §11)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

ALA2_DATA = os.environ.get(
    "OM_ES_ALA2_DIR",
    os.path.join(
        sys.prefix,
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
        "openmmtools",
        "data",
        "alanine-dipeptide-explicit",
    ),
)
EPS64 = float(np.finfo(np.float64).eps)
# scratch outputs of test runs (plumed driver files, restart dirs); OM_ES_TEST_OUT overrides it so two runs of the same
# tests (e.g. two windows / machines) do not share directories (2026-11-20, HANDOVER_2026-11-20 §4)
OUT = os.environ.get("OM_ES_TEST_OUT") or os.path.join(ROOT, "tests", "_out")


@pytest.fixture(scope="session")
def ala2():
    import ala2_case
    return ala2_case.load()


@pytest.fixture(scope="session")
def protein():
    import protein_case
    return protein_case.load()
