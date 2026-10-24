"""Translation to explicit existing spec semantics; unsupported input must fail closed."""
import pytest

from om_sampling.spec import config_from_dict, parse_plumed


def test_parser_matches_explicit_config():
    got = parse_plumed('''# atoms are 1-based here
UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
d: DISTANCE ATOMS=1,4 NOPBC # inline comment
a: ANGLE ATOMS=1-3
t: TORSION ATOMS=1-4
c: COMBINE ARG=d,t COEFFICIENTS=2,-1 PARAMETERS=.2,0 POWERS=2,1 PERIODIC=NO
b: RESTRAINT ARG=d,t AT=.4,-1 KAPPA=10,20
w: UPPER_WALLS ARG=c AT=1 KAPPA=5 EXP=4 EPS=.2 OFFSET=.1
l: LOWER_WALLS ARG=a AT=.3 KAPPA=2
''')
    expected = config_from_dict({"cvs": [
        {"name": "d", "kind": "distance", "atoms": [0, 3], "pbc": False},
        {"name": "a", "kind": "angle", "atoms": [0, 1, 2]},
        {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]},
        {"name": "c", "kind": "combine", "args": ["d", "t"], "coefficients": [2, -1], "offsets": [.2, 0], "powers": [2, 1]}],
        "biases": [
            {"name": "b", "kind": "harmonic", "cvs": ["d", "t"], "at": [.4, -1], "kappa": [10, 20]},
            {"name": "w", "kind": "upper_wall", "cvs": ["c"], "at": 1, "kappa": 5, "exp": 4, "eps": .2, "offset": .1},
            {"name": "l", "kind": "lower_wall", "cvs": ["a"], "at": .3, "kappa": 2}]})
    assert got.to_dict() == expected.to_dict()


@pytest.mark.parametrize("line", [
    "PRINT ARG=d FILE=COLVAR", "p: OPES_METAD ARG=d", "INCLUDE FILE=x", "UNITS LENGTH=A",
    "d: DISTANCE ATOMS=0,2", "d: DISTANCE ATOMS=2-1", "d: DISTANCE ATOMS=1,2 COMPONENTS",
    "d: DISTANCE ATOMS=1,2 ATOMS=2,3", "d: DISTANCE ATOMS=1,2 NOPBC=true",
    "d: DISTANCE ATOMS=1,2 NOPBC NOPBC", "d: DISTANCE ATOMS=1,99999999999-999999999999",
    "c: COMBINE ARG=d PERIODIC=NO", "b: RESTRAINT ARG=d AT=0 KAPPA=1",
    "d: DISTANCE ...", "d: DISTANCE ATOMS=1,2 LABEL=d", "d: DISTANCE ATOMS=1,2;",
    "d: DISTANCE ATOMS=1,2 ATOMS=", "d:"])
def test_rejects_unsupported_or_malformed_input(line):
    with pytest.raises(ValueError, match="PLUMED line 2:"):
        parse_plumed("# comment\n" + line)


@pytest.mark.parametrize("line", [
    "b: RESTRAINT ARG=d AT=0 KAPPA=1 SLOPE=2", "b: RESTRAINT ARG=d AT=0 KAPPA=nan",
    "b: RESTRAINT ARG=d AT=0 KAPPA=1,2", "d: DISTANCE ATOMS=1,2",
    "c: COMBINE ARG=d PERIODIC=-pi,pi", "UNITS LENGTH=nm"])
def test_rejects_invalid_following_line(line):
    with pytest.raises(ValueError, match="PLUMED line 2:"):
        parse_plumed("d: DISTANCE ATOMS=1,2\n" + line)
