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
    "PRINT ARG=d FILE=COLVAR", "p: OPES_METAD ARG=d", "INCLUDE FILE=x", "UNITS LENGTH=A",   # (OPES_METAD without
    # SIGMA / BARRIER / grid stays refused after H120)
    "d: DISTANCE ATOMS=0,2", "d: DISTANCE ATOMS=2-1", "d: DISTANCE ATOMS=1,2 SCALED_COMPONENTS",  # COMPONENTS: H126
    "d: DISTANCE ATOMS=1,2 ATOMS=2,3", "d: DISTANCE ATOMS=1,2 NOPBC=true",
    "d: DISTANCE ATOMS=1,2 NOPBC NOPBC", "d: DISTANCE ATOMS=1,99999999999-999999999999",
    "c: COMBINE ARG=d PERIODIC=NO", "b: RESTRAINT ARG=d AT=0 KAPPA=1",
    "d: DISTANCE ...", "d: DISTANCE ATOMS=1,2 LABEL=d", "d: DISTANCE ATOMS=1,2;",
    "d: DISTANCE ATOMS=1,2 ATOMS=", "d:"])
def test_rejects_unsupported_or_malformed_input(line):
    with pytest.raises(ValueError, match="PLUMED line 2:"):
        parse_plumed("# comment\n" + line)


@pytest.mark.parametrize("line", [
    "b: RESTRAINT ARG=d AT=0 KAPPA=nan",      # (KAPPA + SLOPE is supported since H118, test_parser_h118)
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
    "g: GYRATION ATOMS=1-4 TYPE=SPHERE", "g: GYRATION", "g: GYRATION ATOMS=1-4 WEIGHTS=1,2,3,4",   # TYPE=TRACE: H119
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


def test_parser_h118():
    """TODOLIST 1215 H118: PARABETARMSD, ALPHABETA, DISTANCES MIN / ALT_MIN / MAX, RESTRAINT SLOPE (alone and with
    KAPPA), METAD with its options (adds sidecar metad); each equals the explicit config."""
    got = parse_plumed('''d: DISTANCE ATOMS=1,2
pb: PARABETARMSD RESIDUES=all TYPE=OPTIMAL STYLE=INTRA STRANDS_CUTOFF=1.0
ab: ALPHABETA ATOMS1=1,2,3,4 ATOMS2=2,3,4,5 REFERENCE1=-1.0 REFERENCE2=2.5 COEFFICIENT1=1 COEFFICIENT2=0.5
ab2: ALPHABETA ATOMS1=1,2,3,4 REFERENCE=0.7 NOPBC
mn: DISTANCES GROUPA=1-3 GROUPB=5,6 MIN={BETA=50}
mx: DISTANCES GROUPA=1,2 GROUPB=7,8 MAX={BETA=0.05}
s: RESTRAINT ARG=d AT=0.3 KAPPA=0 SLOPE=2
r: RESTRAINT ARG=mn AT=0.4 KAPPA=10 SLOPE=-1
m: METAD ARG=ab SIGMA=0.1 HEIGHT=1.2 PACE=500 BIASFACTOR=8 TEMP=300 GRID_MIN=-1 GRID_MAX=4 GRID_BIN=100 CALC_RCT RCT_USTRIDE=2 DAMPFACTOR=5 CALC_MAX_BIAS ACCELERATION FILE=HILLS
''')
    expected = config_from_dict({"cvs": [
        {"name": "d", "kind": "distance", "atoms": [0, 1]},
        {"name": "pb", "kind": "parabetarmsd", "residues": "all", "type": "optimal", "style": "intra",
         "strands_cutoff": 1.0},
        {"name": "ab", "kind": "alphabeta", "atoms": [[0, 1, 2, 3], [1, 2, 3, 4]], "reference": [-1.0, 2.5],
         "coefficient": [1.0, 0.5]},
        {"name": "ab2", "kind": "alphabeta", "atoms": [[0, 1, 2, 3]], "reference": [0.7], "pbc": False},
        {"name": "mn", "kind": "min_distance", "atoms": [[0, 1, 2], [4, 5]], "beta": 50.0, "type": "min"},
        {"name": "mx", "kind": "min_distance", "atoms": [[0, 1], [6, 7]], "beta": 0.05, "type": "max"}],
        "biases": [
        {"name": "s", "kind": "linear", "cvs": ["d"], "at": [0.3], "kappa": [2.0]},
        {"name": "r", "kind": "harmonic", "cvs": ["mn"], "at": [0.4], "kappa": [10.0]},
        {"name": "rslope", "kind": "linear", "cvs": ["mn"], "at": [0.4], "kappa": [-1.0]},
        {"name": "m", "kind": "metad", "cvs": ["ab"], "sigma": [0.1], "height": 1.2, "pace": 500, "biasfactor": 8.0,
         "temperature": 300.0, "grid_min": [-1.0], "grid_max": [4.0], "grid_bin": [100], "calc_rct": True,
         "rct_ustride": 2, "dampfactor": 5.0, "calc_max_bias": True, "acceleration": True}],
        "sidecar": {"method": "metad"}})
    assert got == expected


@pytest.mark.parametrize("line", [
    "m: DISTANCES GROUPA=1,2 GROUPB=3,4", "m: DISTANCES GROUPA=1,2 GROUPB=3,4 MIN={BETA=5} MAX={BETA=1}",
    "m: DISTANCES GROUPA=1,2 GROUPB=3,4 MIN={NN=5}", "a: ALPHABETA ATOMS1=1,2,3 REFERENCE=0",
    "a: ALPHABETA ATOMS1=1,2,3,4", "m: METAD ARG=d SIGMA=0.1 HEIGHT=1 PACE=10 GRID_MIN=0 GRID_MAX=1 GRID_BIN=10 ADAPTIVE=DIFF",
    "m: METAD ARG=zz SIGMA=0.1 HEIGHT=1 PACE=10 GRID_MIN=0 GRID_MAX=1 GRID_BIN=10",
])
def test_rejects_h118_malformed(line):
    with pytest.raises(ValueError, match="PLUMED line 2:"):
        parse_plumed("d: DISTANCE ATOMS=1,2\n" + line)


def test_parser_h119(tmp_path):
    """TODOLIST 1215 H119: COORDINATION (SWITCH RATIONAL, one / two groups, PAIR), GYRATION TYPE=..., DIPOLE
    (norm / COMPONENTS), PUCKERING (components), DIHCOR, RMSD REFERENCE=; each equals the explicit config."""
    ref = tmp_path / "ref.pdb"
    ref.write_text("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  1.00\n"
                   "ATOM      2  CA  ALA A   2       4.000   5.000   6.000  1.00  1.00\n"
                   "ATOM      4  CA  ALA A   3       7.000   8.000   9.500  1.00  1.00\nEND\n")
    got = parse_plumed(f'''c: COORDINATION GROUPA=1-3 GROUPB=5,6 SWITCH={{RATIONAL R_0=0.4 NN=6 MM=12}}
c1: COORDINATION GROUPA=1-4 SWITCH={{RATIONAL R_0=0.3}} NOPBC
cp: COORDINATION GROUPA=1,2 GROUPB=5,6 PAIR SWITCH={{RATIONAL R_0=0.35 NN=8}}
g: GYRATION ATOMS=1-6 TYPE=KAPPA2 MASS_WEIGHTED
g2: GYRATION ATOMS=1-6 TYPE=TRACE
g3: GYRATION ATOMS=1-6 TYPE=RGYR_2
mu: DIPOLE GROUP=1-6
mv: DIPOLE GROUP=1-6 COMPONENTS
pk: PUCKERING ATOMS=1-5
dc: DIHCOR ATOMS1=1,2,3,4,2,3,4,5
r: RMSD REFERENCE={ref} TYPE=OPTIMAL SQUARED
b: RESTRAINT ARG=mv.x,pk.phs AT=0,1 KAPPA=1,2
''')
    pk = [{"name": f"pk{c}", "kind": "puckering", "atoms": [0, 1, 2, 3, 4], "component": c}
          for c in ("phs", "amp", "Zx", "Zy")]
    expected = config_from_dict({"cvs": [
        {"name": "c", "kind": "coordination", "atoms": [[0, 1, 2], [4, 5]], "r0": 0.4, "nn": 6},
        {"name": "c1", "kind": "coordination", "atoms": [[0, 1, 2, 3], [0, 1, 2, 3]], "r0": 0.3, "nn": 6, "pbc": False},
        {"name": "cp", "kind": "contacts", "atoms": [[0, 4], [1, 5]], "r0": 0.35, "nn": 8},
        {"name": "g", "kind": "gyration_shape", "atoms": [0, 1, 2, 3, 4, 5], "type": "kappa2", "center": "mass"},
        {"name": "g2", "kind": "gyration_shape", "atoms": [0, 1, 2, 3, 4, 5], "type": "trace", "center": "geometric"},
        {"name": "g3", "kind": "gyration_shape", "atoms": [0, 1, 2, 3, 4, 5], "type": "gyration_2",
         "center": "geometric"},
        {"name": "mu", "kind": "dipole", "atoms": [0, 1, 2, 3, 4, 5]},
        *[{"name": f"mv{c}", "kind": "dipole", "atoms": [0, 1, 2, 3, 4, 5], "component": c} for c in "xyz"],
        *pk,
        {"name": "dc", "kind": "dihcor", "atoms": [[0, 1, 2, 3, 1, 2, 3, 4]]},
        {"name": "r", "kind": "rmsd", "atoms": [], "reference_pdb": str(ref), "type": "optimal", "squared": True}],
        "biases": [{"name": "b", "kind": "harmonic", "cvs": ["mvx", "pkphs"], "at": [0, 1], "kappa": [1, 2]}]})
    assert got == expected
    assert got.cvs[-1].atoms == (0, 1, 3)       # the reference's serials 1, 2, 4


@pytest.mark.parametrize("line", [
    "c: COORDINATION GROUPA=1,2 GROUPB=3 R_0=0.3", "c: COORDINATION GROUPA=1,2 SWITCH={RATIONAL R_0=0.3 MM=7}",
    "c: COORDINATION GROUPA=1,2 SWITCH={EXP R_0=0.3}", "c: COORDINATION GROUPA=1,2 SWITCH={RATIONAL R_0=0.3 D_0=0.1}",
    "c: COORDINATION GROUPA=1,2 SWITCH={RATIONAL R_0=0.3} D_MAX=1", "p: PUCKERING ATOMS=1-4",
    "h: DIHCOR ATOMS1=1,2,3,4", "r: RMSD REFERENCE=x.pdb TYPE=MULTI", "g: GYRATION ATOMS=1-4 TYPE=SPHERE",
])
def test_rejects_h119_malformed(line):
    with pytest.raises((ValueError, FileNotFoundError), match="PLUMED line 2:|No such file"):
        parse_plumed("d: DISTANCE ATOMS=1,2\n" + line)


def test_parser_h120_opes():
    """TODOLIST 1215 H120: OPES_METAD with options and GRID_* (our table), EXTRA_BIAS mapped to bias names; the
    PLUMED file keywords are ignored; SIGMA=ADAPTIVE and a missing GRID_* are refused."""
    got = parse_plumed('''phi: TORSION ATOMS=5,7,9,15
r: RESTRAINT ARG=phi AT=-1.2 KAPPA=5
o: OPES_METAD ARG=phi SIGMA=0.3 BARRIER=20 PACE=500 TEMP=300 BIASFACTOR=inf EPSILON=1e-5 SIGMA_MIN=0.1 CALC_WORK FIXED_SIGMA EXTRA_BIAS=r.bias FILE=KERNELS STATE_WFILE=STATE STATE_WSTRIDE=10000 GRID_MIN=-pi GRID_MAX=pi GRID_BIN=100
''')
    expected = config_from_dict({"cvs": [{"name": "phi", "kind": "torsion", "atoms": [4, 6, 8, 14]}],
        "biases": [{"name": "r", "kind": "harmonic", "cvs": ["phi"], "at": [-1.2], "kappa": [5.0]},
                   {"name": "o", "kind": "opes_metad", "cvs": ["phi"], "sigma": [0.3], "barrier": 20.0, "pace": 500,
                    "temperature": 300.0, "biasfactor": "inf", "epsilon": 1e-5, "sigma_min": [0.1], "calc_work": True,
                    "fixed_sigma": True, "extra_bias": ["r"], "grid_min": ["-pi"], "grid_max": ["pi"],
                    "grid_bin": [100]}],
        "sidecar": {"method": "opes"}})
    assert got == expected
    for bad in ("o: OPES_METAD ARG=phi SIGMA=ADAPTIVE BARRIER=20 PACE=500 TEMP=300 GRID_MIN=-pi GRID_MAX=pi GRID_BIN=10",
                "o: OPES_METAD ARG=phi SIGMA=0.3 BARRIER=20 PACE=500 TEMP=300 GRID_MIN=-pi GRID_MAX=pi",
                "o: OPES_METAD ARG=phi SIGMA=0.3 BARRIER=20 PACE=500 TEMP=300 EXTRA_BIAS=r GRID_MIN=-pi GRID_MAX=pi GRID_BIN=10"):
        with pytest.raises(ValueError, match="PLUMED line 2:"):
            parse_plumed("phi: TORSION ATOMS=5,7,9,15\n" + bad)


def test_cli_merges_base(tmp_path):
    """H121: python -m om_sampling.spec.plumed IN --base B --out C: the parsed cvs / biases / sidecar method plus the
    base's system / run / sidecar keys; loads back to the same Config as parse + merge; a base with cvs is refused."""
    import yaml
    from om_sampling.spec.config import load_config
    from om_sampling.spec.plumed import main
    (tmp_path / "p.dat").write_text("phi: TORSION ATOMS=5,7,9,15\n"
                                    "m: METAD ARG=phi SIGMA=0.35 HEIGHT=1.2 PACE=20 BIASFACTOR=8 TEMP=300 "
                                    "GRID_MIN=-pi GRID_MAX=pi GRID_BIN=100\n")
    base = {"system": {"loader": "ala2"}, "sidecar": {"update_stride": 1},
            "run": {"steps": 200, "segment_steps": 20, "temperature_K": 300.0, "friction_per_ps": 1.0,
                    "timestep_ps": 0.002}}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(base))
    assert main([str(tmp_path / "p.dat"), "--base", str(tmp_path / "b.yaml"), "--out", str(tmp_path / "c.yaml")]) == 0
    c = load_config(str(tmp_path / "c.yaml"))
    assert c.extra["sidecar"] == {"update_stride": 1, "method": "metad"} and c.extra["system"] == {"loader": "ala2"}
    assert [x.name for x in c.cvs] == ["phi"] and [b.name for b in c.biases] == ["m"]
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(dict(base, cvs=[{"name": "x", "kind": "distance",
                                                                        "atoms": [0, 1]}])))
    with pytest.raises(SystemExit):
        main([str(tmp_path / "p.dat"), "--base", str(tmp_path / "bad.yaml")])


def test_angle_four_atoms_is_vector_angle():
    """H123: PLUMED ANGLE ATOMS=a,b,c,d = angle(a - b, d - c) = our vector_angle on (b, a, c, d)."""
    got = parse_plumed("v: ANGLE ATOMS=1,2,3,4 NOPBC\n")
    assert got == config_from_dict({"cvs": [{"name": "v", "kind": "vector_angle", "atoms": [1, 0, 2, 3],
                                             "pbc": False}]})


def test_parser_h126_components():
    """H126: DISTANCE COMPONENTS -> displacement x/y/z, PROJECTION_ON_AXIS -> axis_projection proj/ext, VOLUME / CELL
    -> cell; components usable in ARG."""
    got = parse_plumed("""dv: DISTANCE ATOMS=1,5 COMPONENTS
pa: PROJECTION_ON_AXIS AXIS_ATOMS=1,2 ATOM=6 NOPBC
v: VOLUME
c: CELL
b: RESTRAINT ARG=dv.x,pa.ext,c.by AT=0,0.1,3 KAPPA=1,2,3
""")
    expected = config_from_dict({"cvs": [
        *[{"name": f"dv{c}", "kind": "displacement", "atoms": [0, 4], "component": c} for c in "xyz"],
        *[{"name": f"pa{c}", "kind": "axis_projection", "atoms": [0, 1, 5], "component": c, "pbc": False}
          for c in ("proj", "ext")],
        {"name": "v", "kind": "cell", "atoms": [], "component": "volume"},
        *[{"name": f"c{c}", "kind": "cell", "atoms": [], "component": c} for c in ("ax", "by", "cz", "bx", "cx", "cy")]],
        "biases": [{"name": "b", "kind": "harmonic", "cvs": ["dvx", "paext", "cby"], "at": [0, 0.1, 3],
                    "kappa": [1, 2, 3]}]})
    assert got == expected


@pytest.mark.parametrize("text", [
    "b: BF_GAUSSIANS ORDER=4 MINIMUM=0 MAXIMUM=1",                                  # other basis
    "b: BF_LEGENDRE ORDER=4 MINIMUM=0 MAXIMUM=1\nv: VES_LINEAR_EXPANSION ARG=d BASIS_FUNCTIONS=b TEMP=300 "
    "GRID_BINS=50",                                                                 # no optimizer
    "b: BF_LEGENDRE ORDER=4 MINIMUM=0 MAXIMUM=1\nv: VES_LINEAR_EXPANSION ARG=d BASIS_FUNCTIONS=b TEMP=300 "
    "GRID_BINS=50\no: OPT_DUMMY BIAS=v",                                            # other optimizer
    "b: BF_LEGENDRE ORDER=4 MINIMUM=0 MAXIMUM=1\nv: VES_LINEAR_EXPANSION ARG=d BASIS_FUNCTIONS=b TEMP=300 "
    "GRID_BINS=50\no: OPT_AVERAGED_SGD BIAS=w STRIDE=10 STEPSIZE=1",                # wrong BIAS
    "v: VES_LINEAR_EXPANSION ARG=d BASIS_FUNCTIONS=d TEMP=300 GRID_BINS=50",        # not a BF
    "x: OPES_EXPANDED ARG=d PACE=10 GRID_MIN=0 GRID_MAX=1 GRID_BIN=10",             # not an ECV
    "e: ECV_UMBRELLAS_LINE ARG=d TEMP=300 CV_MIN=0.2 CV_MAX=0.8 SIGMA=0.05\n"
    "x: OPES_EXPANDED ARG=e.* PACE=10",                                             # no GRID_*
    "e: ECV_MULTITHERMAL ARG=d TEMP_MAX=400",                                       # other ECV
])
def test_rejects_h131_ves_opes_expanded(text):
    """H131: VES / OPES_EXPANDED forms outside what diagnostics.to_plumed writes fail with a line number."""
    with pytest.raises(ValueError, match="PLUMED line|has no OPT_AVERAGED_SGD"):
        parse_plumed("d: DISTANCE ATOMS=1,2\n" + text)


def test_parser_h134_custom():
    """H134: CUSTOM / MATHEVAL -> custom (default VAR x, y, ...; FUNC={...}); PERIODIC other than NO, unknown args and
    unsupported functions are refused with a line number."""
    got = parse_plumed("""d: DISTANCE ATOMS=1,2
t: TORSION ATOMS=1,2,3,4
f: CUSTOM ARG=d,t FUNC=x^2*cos(y) PERIODIC=NO
g: MATHEVAL ARG=d VAR=r FUNC={exp(-r) + 1} PERIODIC=NO
""")
    expected = config_from_dict({"cvs": [
        {"name": "d", "kind": "distance", "atoms": [0, 1]}, {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]},
        {"name": "f", "kind": "custom", "args": ["d", "t"], "func": "x^2*cos(y)"},
        {"name": "g", "kind": "custom", "args": ["d"], "var": ["r"], "func": "exp(-r) + 1"}]})
    assert got == expected
    for bad in ("f: CUSTOM ARG=d FUNC=x PERIODIC=-pi,pi", "f: CUSTOM ARG=q FUNC=x PERIODIC=NO",
                "f: CUSTOM ARG=d FUNC=floor(x) PERIODIC=NO", "f: CUSTOM ARG=d FUNC=x"):
        with pytest.raises(ValueError, match="PLUMED line 2:"):
            parse_plumed("d: DISTANCE ATOMS=1,2\n" + bad)


def test_parser_h135_biasvalue_and_output_lines(tmp_path, capsys):
    """H135: BIASVALUE -> linear (kappa 1, at 0; PLUMED's bias is the sum of its arguments); PRINT / FLUSH /
    DUMPDERIVATIVES are accepted, not translated, and listed; an output line naming an undeclared label, a labelled
    PRINT and a PRINT without ARG are refused."""
    from om_sampling.spec.plumed import main
    text = """d: DISTANCE ATOMS=1,2
p: POSITION ATOM=3
bv: BIASVALUE ARG=d,p.x
PRINT ARG=d,p.x,bv.bias STRIDE=100 FILE=COLVAR FMT=%8.4f
DUMPDERIVATIVES ARG=d STRIDE=10 FILE=deriv
FLUSH STRIDE=1000
"""
    ign = []
    got = parse_plumed(text, ign)
    assert [b.to_dict() for b in got.biases] == [
        {"name": "bv", "kind": "linear", "cvs": ["d", "px"], "kappa": [1.0, 1.0], "at": [0.0, 0.0]}]
    assert [l.split(":")[0] for l in ign] == ["line 4", "line 5", "line 6"]
    for bad in ("PRINT ARG=q FILE=COLVAR", "o: PRINT ARG=d", "PRINT FILE=COLVAR", "DUMPDERIVATIVES FILE=x"):
        with pytest.raises(ValueError, match="PLUMED line 2:"):
            parse_plumed("d: DISTANCE ATOMS=1,2\n" + bad)
    f = tmp_path / "plumed.dat"
    f.write_text(text)
    assert main([str(f), "--out", str(tmp_path / "c.yaml")]) == 0
    assert capsys.readouterr().err.count("not translated") == 3
