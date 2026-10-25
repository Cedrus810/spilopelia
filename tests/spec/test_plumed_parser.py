"""Translation to explicit existing spec semantics; unsupported input must fail closed."""


import pytest

from om_sampling.spec import config_from_dict, parse_plumed

pytestmark = [pytest.mark.cpu]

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


def test_parser_gyrate_position_secondary():
    got = parse_plumed('''MOLINFO STRUCTURE=prot.pdb
rg: GYRATION ATOMS=2-6,9 MASS_WEIGHTED
rc: GYRATION ATOMS=1-4 TYPE=RADIUS NOPBC
p: POSITION ATOM=7
q: POSITION ATOM=8 NOPBC
a: ALPHARMSD RESIDUES=all
e: ALPHARMSD RESIDUES=2-4,7 TYPE=OPTIMAL R_0=0.1 D_0=.02 NN=6 MM=18 NOPBC
b: ANTIBETARMSD RESIDUES=1-9 TYPE=SIMPLE STRANDS_CUTOFF=1.3 STYLE=INTER
m: COMBINE ARG=p.x,q.y COEFFICIENTS=1,2 PERIODIC=NO
r: RESTRAINT ARG=rg,p.z,a AT=.5,.2,1 KAPPA=10,20,30
''')
    expected = config_from_dict({"cvs": [
        {"name": "rg", "kind": "gyrate", "atoms": [1, 2, 3, 4, 5, 8], "center": "mass"},
        {"name": "rc", "kind": "gyrate", "atoms": [0, 1, 2, 3], "pbc": False, "center": "geometric"},
        {"name": "px", "kind": "position", "atoms": [6], "component": "x"},
        {"name": "py", "kind": "position", "atoms": [6], "component": "y"},
        {"name": "pz", "kind": "position", "atoms": [6], "component": "z"},
        {"name": "qx", "kind": "position", "atoms": [7], "component": "x", "pbc": False},
        {"name": "qy", "kind": "position", "atoms": [7], "component": "y", "pbc": False},
        {"name": "qz", "kind": "position", "atoms": [7], "component": "z", "pbc": False},
        {"name": "a", "kind": "alpharmsd", "residues": "all", "type": "drmsd"},
        {"name": "e", "kind": "alpharmsd", "residues": [1, 2, 3, 6], "type": "optimal",
         "r_0": 0.1, "d_0": 0.02, "nn": 6, "mm": 18, "pbc": False},
        {"name": "b", "kind": "antibetarmsd", "residues": list(range(9)), "type": "simple",
         "strands_cutoff": 1.3, "style": "inter"},
        {"name": "m", "kind": "combine", "args": ["px", "qy"], "coefficients": [1, 2]}],
        "biases": [
            {"name": "r", "kind": "harmonic", "cvs": ["rg", "pz", "a"], "at": [.5, .2, 1], "kappa": [10, 20, 30]}]})
    assert got.to_dict() == expected.to_dict()


@pytest.mark.parametrize("line", [
    "MOLINFO", "MOLINFO STRUCTURE=prot.pdb CHAIN=A", "x: MOLINFO STRUCTURE=prot.pdb",
    "g: GYRATION ATOMS=1-4 TYPE=TRACE", "g: GYRATION", "g: GYRATION ATOMS=1-4 WEIGHTS=1,2,3,4",
    "g: GYRATION ATOMS=1-4 MASS=3",
    "p: POSITION ATOM=1,2", "p: POSITION ATOMS=1,2", "p: POSITION ATOM=1 SCALED_COMPONENTS",
    "p: POSITION", "p: POSITION ATOM=1 COMPONENTS",
    "a: ALPHARMSD", "a: ALPHARMSD RESIDUES=all TYPE=QUATERNION", "a: ALPHARMSD RESIDUES=0",
    "a: ALPHARMSD RESIDUES=all R_0=abc", "a: ALPHARMSD RESIDUES=all NN=2.5",
    "a: ALPHARMSD RESIDUES=all LESS_THAN={RATIONAL R_0=0.1}", "a: ALPHARMSD RESIDUES=all AVERAGE",
    "a: ALPHARMSD RESIDUES=all STRANDS_CUTOFF=1", "a: ALPHARMSD RESIDUES=all STYLE=INTRA",
    "b: ANTIBETARMSD RESIDUES=all STYLE=DIAGONAL", "b: ANTIBETARMSD RESIDUES=all STRANDS_CUTOFF=-1",
    "b: RESTRAINT ARG=p.w AT=0 KAPPA=1", "b: RESTRAINT ARG=p.x AT=0 KAPPA=1\ny: POSITION ATOM=2",
])
def test_rejects_unsupported_new_actions(line):
    with pytest.raises(ValueError, match="PLUMED line 2:"):
        parse_plumed("d: DISTANCE ATOMS=1,2\n" + line)
