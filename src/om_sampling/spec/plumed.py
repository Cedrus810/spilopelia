"""Strict, deliberately small PLUMED input front end (nm, kJ/mol, ps).

Supported: labelled DISTANCE/ANGLE/TORSION with numeric atoms, GYRATION (TYPE=RADIUS, unit weights or MASS /
MASS_WEIGHTED), POSITION (ATOM=; makes <label>x/y/z, referenced as <label>.x in ARGs), ALPHARMSD / ANTIBETARMSD
(numeric RESIDUES or all; TYPE, R_0/D_0/NN/MM, STRANDS_CUTOFF, STYLE), COMBINE PERIODIC=NO, RESTRAINT (zero
slope), UPPER_WALLS, LOWER_WALLS; optional UNITS with the fixed units above; MOLINFO is accepted (its file is read only for @phi- / @psi-, H136)
(other residue references resolve against the OpenMM Topology by index).
2026-12-16 (TODOLIST 1215 H118): PARABETARMSD (as ANTIBETARMSD); ALPHABETA (ATOMSn=, REFERENCE= or REFERENCEn=,
COEFFICIENTn=); DISTANCES GROUPA= GROUPB= with one of MIN= / ALT_MIN= / MAX={BETA=b} (kind min_distance); RESTRAINT
SLOPE= (KAPPA all 0: one linear bias; otherwise the harmonic bias plus a linear bias "<label>slope"); METAD (ARG,
SIGMA, HEIGHT or TAU, PACE, BIASFACTOR, TEMP, GRID_MIN / GRID_MAX / GRID_BIN, INTERVAL, CALC_RCT, RCT_USTRIDE,
DAMPFACTOR, CALC_MAX_BIAS, ACCELERATION; FILE= accepted and ignored: hills go to the Sidecar's log), which adds
sidecar: {method: metad} (one METAD per input; TAU needs run.timestep_ps added to the config before running).
2026-12-16 (H119): COORDINATION GROUPA= [GROUPB=] [PAIR] with SWITCH={RATIONAL R_0= [NN=6] [MM=2 NN] [D_0=0]} only
(our switch is RATIONAL with MM = 2 NN, D_0 = 0; the R_0= keyword form gets an automatic D_MAX in PLUMED, so it and
D_MAX are refused); GYRATION TYPE= other than RADIUS (gyration_shape: TRACE, KAPPA2, ASPHERICITY, ACYLINDRICITY,
GTPC_1..3, RGYR_1..3 = our gyration_1..3); DIPOLE GROUP= [COMPONENTS] (norm, or <label>.x/.y/.z); PUCKERING ATOMS= (5 or 6 atoms;
one CV per component, referenced as <label>.<component>); DIHCOR ATOMS1= ATOMS2= ...; RMSD REFERENCE=<pdb> TYPE=
[SQUARED] (kind rmsd with reference_pdb: the file is read, its atom serials are the atoms).
2026-12-16 (H120): OPES_METAD (ARG, SIGMA (numbers; ADAPTIVE refused, user decision P1), BARRIER, PACE, TEMP,
BIASFACTOR, EPSILON, KERNEL_CUTOFF, COMPRESSION_THRESHOLD, SIGMA_MIN, FIXED_SIGMA, NO_ZED, RECURSIVE_MERGE_OFF,
CALC_WORK, EXTRA_BIAS=<label>.bias,...; FILE / STATE_RFILE / STATE_WFILE / STATE_WSTRIDE / FMT accepted and ignored)
plus GRID_MIN= / GRID_MAX= / GRID_BIN= on the same line (not PLUMED keywords: the path B table geometry, required),
which adds sidecar: {method: opes}. One METAD or OPES_METAD per input.
2026-12-16 (H126), the forms diagnostics.to_plumed writes: DHENERGY GROUPA= [GROUPB=] I= TEMP= EPSILON=; BRIDGE
BRIDGING_ATOMS= GROUPA= GROUPB= SWITCHA= SWITCHB= (or SWITCH=) {RATIONAL R_0 NN [MM=2 NN]}; CONTACTMAP ATOMSn=a,b
SWITCHn={...} [REFERENCEn=] [WEIGHTn=] with CMDIST (RATIONAL switches with one R_0 / NN: contactmap_dist with w =
WEIGHT^2, since PLUMED squares the weighted difference) or SUM (RATIONAL, no REFERENCE: contacts with the WEIGHTs;
Q switches with WEIGHT = 1/N and one BETA / LAMBDA: native_q, REF the reference distances); DISTANCE ATOMS= COMPONENTS
(<label>.x/.y/.z -> displacement); PROJECTION_ON_AXIS AXIS_ATOMS=a,b ATOM=c (<label>.proj / .ext ->
axis_projection); VOLUME; CELL (<label>.ax/.by/.cz/.bx/.cx/.cy -> cell). Components that a later line does not use
are created anyway (one CV each).
2026-12-16 (H129): OPES_METAD_EXPLORE (as OPES_METAD; FIXED_SIGMA required, since our opes_explore is fixed-sigma and
PLUMED's EXPLORE without it rescales sigma - a different algorithm; EXTRA_BIAS / CALC_WORK / EXCLUDED_REGION refused;
sidecar opes_explore) and PBMETAD (ARG, SIGMA, HEIGHT, PACE, TEMP, BIASFACTOR, GRID_*; FILE ignored; sidecar pbmetad).
2026-12-16 (H136): TORSION ATOMS=@phi-N / @psi-N (or @phi-AN with a chain letter) -> torsion "phi:R" / "psi:R"
(cv/selection.py: C(R-1) N CA C / N CA C N(R+1), PLUMED's definitions), R = the 0-based position of residue N in
MOLINFO's STRUCTURE pdb (read here, path as given; ATOM / HETATM records up to the first ENDMDL), which must list the
System's residues in topology order. Other @ shortcuts are refused.
2026-12-16 (H135): BIASVALUE ARG= -> linear (kappa 1, at 0: PLUMED's bias is the sum of the arguments, bias/
BiasValue.cpp); PRINT / FLUSH / DUMPDERIVATIVES (unlabelled; their ARG must be declared labels or label.component)
are accepted and not translated (output frequency and files are the runtime's run: block), listed in parse_plumed's
`ignored` and on stderr by the command line.
2026-12-16 (H134): CUSTOM / MATHEVAL ARG= [VAR=] FUNC= (or FUNC={...}) PERIODIC=NO -> custom (spec/expression.py
syntax: Lepton's, without delta / nandelta / floor / ceil and the inverse reciprocal / hyperbolic functions).
2026-12-16 (H131), the VES / OPES_EXPANDED forms diagnostics.to_plumed writes: BF_LEGENDRE / BF_FOURIER (ORDER,
MINIMUM, MAXIMUM), TD_WELLTEMPERED (BIASFACTOR), VES_LINEAR_EXPANSION (ARG, BASIS_FUNCTIONS, TEMP, GRID_BINS,
TARGET_DISTRIBUTION) completed by OPT_AVERAGED_SGD (BIAS, STRIDE = pace, STEPSIZE, TARGETDIST_STRIDE; COEFFS_* /
GRADIENT_* / HESSIAN_* / TARGETDIST_AVERAGES_* ignored) -> ves; ECV_UMBRELLAS_LINE (ARG, TEMP, CV_MIN, CV_MAX, SIGMA,
SPACING, BARRIER, ADD_P0) + OPES_EXPANDED ARG=<ecv>.* (PACE, OBSERVATION_STEPS, GRID_* as for OPES_METAD; FILE /
PRINT_STRIDE / FMT / STATE_* ignored) -> opes_expanded. Other basis functions, target distributions, optimizers and
ECVs are refused (unsupported action).
Every action is a single line. Unsupported actions/keywords fail with a line number;
Virtual atoms, macros, includes and multiline actions are not interpreted (PRINT and other output lines: H135).
The returned Config is executed by the normal runtime, with its segment timing contract.
"""
from __future__ import annotations

import math
import re
import shlex

from .config import config_from_dict


def _csv(value, convert=str):
    fields = value.split(",")
    if not all(fields):
        raise ValueError("empty comma-separated field")
    return [convert(v) for v in fields]


def _number(value):
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("numbers must be finite")
    return out


def _ints(value):
    """1-based indices or ascending ranges, PLUMED style (RESIDUES)."""
    out = []
    for field in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", field)
        if match is None:
            raise ValueError("need positive 1-based indices or ascending ranges")
        lo = int(match[1])
        hi = int(match[2]) if match[2] else lo
        if hi < lo:
            raise ValueError("descending range")
        out.extend(range(lo, hi + 1))
    return out


def _atoms(value, cap: int | None = 4):
    atoms = []
    for field in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", field)
        if match is None:
            raise ValueError("ATOMS needs positive 1-based indices or ascending ranges")
        lo = int(match[1])
        hi = int(match[2]) if match[2] else lo
        if hi < lo:
            raise ValueError("descending atom range")
        # Geometry supports at most four atoms; refuse huge expansions before allocating them.
        if cap is not None and len(atoms) + hi - lo + 1 > cap:
            raise ValueError("geometry actions take at most four atoms")
        atoms.extend(range(lo - 1, hi))
    return atoms


def _braced(value: str) -> dict:
    """{KEY=v KEY2=w} -> {"KEY": "v", ...} (PLUMED's braced keyword groups, e.g. MIN={BETA=50})."""
    if not (value.startswith("{") and value.endswith("}")):
        raise ValueError(f"expected {{...}}, got {value!r}")
    out = {}
    for tok in value[1:-1].split():
        k, sep, v = tok.partition("=")
        if not sep or not v:
            raise ValueError(f"bad braced keyword {tok!r}")
        out[k] = v
    return out


def _pdb_residues(path: str) -> list:
    """(chain, resSeq) of each residue of a PDB file's ATOM / HETATM records, in file order (H136: the index in this
    list is the 0-based Residue.index of the System's topology, which MOLINFO's structure must match)."""
    out, last = [], None
    with open(path) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                key = (line[21].strip(), int(line[22:26]), line[26].strip(), line[17:20].strip())
                if key != last:
                    out.append((key[0], key[1]))
                    last = key
            elif line.startswith("ENDMDL"):
                break
    return out


def parse_plumed(text: str, ignored: list | None = None):
    """Translate the supported subset to Config. No files or external commands are executed. ignored: if a list, the
    output-only lines that were accepted and not translated (PRINT / FLUSH / DUMPDERIVATIVES, H135) are appended."""
    cvs, biases, labels = [], [], set()
    sidecar = None
    components = {}                                  # "<label>.x" -> "<label>x" (POSITION)
    molinfo, molres = None, None                     # H136: MOLINFO STRUCTURE path; its residues, read on demand
    helpers = {}                                     # H131: BF_* / TD_* / ECV_* labels -> their fields
    ves_open = None                                  # H131: VES_LINEAR_EXPANSION waiting for its OPT_AVERAGED_SGD
    for lineno, raw in enumerate(text.splitlines(), 1):
        try:
            tokens = shlex.split(raw, comments=True)
            if not tokens:
                continue
            merged, depth = [], 0                     # PLUMED braces may contain spaces: KEY={A B=1 C=2} (H119)
            for t in tokens:
                if depth > 0:
                    merged[-1] += " " + t
                else:
                    merged.append(t)
                depth += t.count("{") - t.count("}")
                if depth < 0:
                    raise ValueError("unbalanced braces")
            if depth != 0:
                raise ValueError("unbalanced braces")
            tokens = merged
            label = None
            if tokens[0].endswith(":"):
                label = tokens.pop(0)[:-1]
            if not tokens:
                raise ValueError("missing action")
            action = tokens.pop(0)
            values = {}
            for token in tokens:
                key, sep, val = token.partition("=")
                if key in values or not key or (sep and not val):
                    raise ValueError(f"duplicate or empty keyword {key!r}")
                values[key] = val if sep else None
            if action == "UNITS":
                if label is not None or cvs or biases:
                    raise ValueError("UNITS must be unlabelled and precede all CVs/biases")
                fixed = {"LENGTH": "nm", "ENERGY": "kj/mol", "TIME": "ps"}
                if any(k not in fixed or v != fixed[k] for k, v in values.items()):
                    raise ValueError("only LENGTH=nm ENERGY=kj/mol TIME=ps are supported")
                continue
            if action == "MOLINFO":
                if label is not None or cvs or biases:
                    raise ValueError("MOLINFO must be unlabelled and precede all CVs/biases")
                if set(values) != {"STRUCTURE"}:
                    raise ValueError("MOLINFO needs STRUCTURE=<file> (read only for @phi-/@psi- shortcuts)")
                molinfo = values["STRUCTURE"]
                continue
            if action in ("PRINT", "FLUSH", "DUMPDERIVATIVES"):   # H135: output only; arguments must exist
                if label is not None:
                    raise ValueError(f"{action} takes no label here")
                for a in _csv(values.get("ARG") or "") if action != "FLUSH" else []:
                    if a.split(".")[0] not in labels:
                        raise ValueError(f"{action} argument {a!r} is not a declared label")
                if action == "DUMPDERIVATIVES" and not values.get("ARG"):
                    raise ValueError("DUMPDERIVATIVES needs ARG")
                if action == "PRINT" and not values.get("ARG"):
                    raise ValueError("PRINT needs ARG")
                if ignored is not None:
                    ignored.append(f"line {lineno}: {raw.strip()}")
                continue
            if label is None or label in labels:
                raise ValueError("each CV/bias needs a unique label")
            labels.add(label)

            def take(key, default=None, required=False):
                if required and key not in values:
                    raise ValueError(f"{action} needs {key}")
                value = values.pop(key, default)
                if value is None:
                    raise ValueError(f"{key} needs a value")
                return value

            def vector(key, default=None, required=False):
                value = take(key, default, required)
                return _csv(value, _number)

            def flag(key):
                if key in values and values.pop(key) is not None:
                    raise ValueError(f"{key} is a flag")

            def args(key, required=False):
                out = []
                for a in _csv(take(key, required=required)):
                    out.append(components.get(a, a))
                return out

            if action == "DISTANCE" and "COMPONENTS" in values:        # H126: displacement components
                atoms = _atoms(take("ATOMS", required=True))
                flag("COMPONENTS")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                for comp in "xyz":
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="displacement", atoms=atoms, component=comp,
                                    pbc=not nopbc))
            elif action == "TORSION" and values.get("ATOMS", "").startswith("@"):   # H136: @phi-N / @psi-[chain]N
                m = re.fullmatch(r"@(phi|psi)-([A-Za-z]?)(-?\d+)", take("ATOMS"))
                if m is None:
                    raise ValueError("TORSION ATOMS=@... supports only @phi-<res> / @psi-<res> (optionally a chain "
                                     "letter before the residue number)")
                if molinfo is None:
                    raise ValueError("@phi- / @psi- need a MOLINFO STRUCTURE= line before")
                if molres is None:
                    molres = _pdb_residues(molinfo)
                hits = [k for k, (ch, rs) in enumerate(molres) if rs == int(m.group(3))
                        and (not m.group(2) or ch == m.group(2))]
                if len(hits) != 1:
                    raise ValueError(f"{m.group(0)}: {len(hits)} residues of {molinfo} match (give the chain letter)")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="torsion", atoms=f"{m.group(1)}:{hits[0]}", pbc=not nopbc))
            elif action in ("DISTANCE", "ANGLE", "TORSION"):
                atoms = _atoms(take("ATOMS", required=True))
                nopbc = "NOPBC" in values
                if nopbc and values.pop("NOPBC") is not None:
                    raise ValueError("NOPBC is a flag")
                if action == "ANGLE" and len(atoms) == 4:    # H123: PLUMED angle(p0 - p1, p3 - p2) = our vector_angle
                    cvs.append(dict(name=label, kind="vector_angle", atoms=[atoms[1], atoms[0], atoms[2], atoms[3]],
                                    pbc=not nopbc))         # (b, a, c, d): angle(b - a, d - c)
                else:
                    cvs.append(dict(name=label, kind=action.lower(), atoms=atoms, pbc=not nopbc))
            elif action == "GYRATION" and values.get("TYPE", "RADIUS") == "RADIUS":
                atoms = _atoms(take("ATOMS", required=True), cap=None)
                if take("TYPE", "RADIUS") != "RADIUS":
                    raise ValueError("GYRATION supports only TYPE=RADIUS")
                center = "geometric"
                for key in ("MASS", "MASS_WEIGHTED"):
                    if key in values:
                        flag(key)
                        center = "mass"
                if "WEIGHTS" in values:
                    if take("WEIGHTS") != "@Masses":
                        raise ValueError("WEIGHTS supports only @Masses")
                    center = "mass"
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="gyrate", atoms=atoms, center=center, pbc=not nopbc))
            elif action == "POSITION":
                atom = take("ATOM", required=True)
                atoms = _atoms(atom)
                if len(atoms) != 1:
                    raise ValueError("POSITION needs exactly one atom (ATOM=)")
                if "SCALED_COMPONENTS" in values:
                    raise ValueError("SCALED_COMPONENTS is not supported")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                for comp in "xyz":
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="position", atoms=atoms,
                                    component=comp, pbc=not nopbc))
            elif action in ("ALPHARMSD", "ANTIBETARMSD", "PARABETARMSD"):
                res = take("RESIDUES", required=True)
                residues = "all" if res == "all" else [r - 1 for r in _ints(res)]
                cv_type = take("TYPE", "DRMSD")
                if cv_type not in ("DRMSD", "OPTIMAL", "SIMPLE"):
                    raise ValueError("TYPE must be DRMSD, OPTIMAL or SIMPLE")
                d = dict(name=label, kind=action.lower(), residues=residues, type=cv_type.lower())
                for key, dest in (("R_0", "r_0"), ("D_0", "d_0")):
                    if key in values:
                        d[dest] = _number(take(key))
                for key in ("NN", "MM"):
                    if key in values:
                        v = take(key)
                        if not re.fullmatch(r"[0-9]+", v):
                            raise ValueError(f"{key} must be an integer")
                        d[key.lower()] = int(v)
                nopbc = "NOPBC" in values
                flag("NOPBC")
                d["pbc"] = not nopbc
                if action in ("ANTIBETARMSD", "PARABETARMSD"):
                    if "STYLE" in values:
                        d["style"] = take("STYLE").lower()
                    if "STRANDS_CUTOFF" in values:
                        d["strands_cutoff"] = _number(take("STRANDS_CUTOFF"))
                cvs.append(d)
            elif action == "GYRATION" and values.get("TYPE", "RADIUS") != "RADIUS":   # H119: gyration_shape
                atoms = _atoms(take("ATOMS", required=True), cap=None)
                typ = take("TYPE").lower().replace("rgyr_", "gyration_")   # PLUMED's RGYR_k = our gyration_k
                center = "geometric"
                for key in ("MASS", "MASS_WEIGHTED"):
                    if key in values:
                        flag(key)
                        center = "mass"
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="gyration_shape", atoms=atoms, type=typ, center=center, pbc=not nopbc))
            elif action == "COORDINATION":                   # H119
                ga = _atoms(take("GROUPA", required=True), cap=None)
                gb = _atoms(take("GROUPB"), cap=None) if "GROUPB" in values else ga
                if "R_0" in values or "D_MAX" in values:
                    raise ValueError("COORDINATION: give SWITCH={RATIONAL R_0=... NN=...} (the R_0= keyword form adds "
                                     "an automatic D_MAX in PLUMED, a different CV)")
                sw = take("SWITCH", required=True)
                if not sw.startswith("{RATIONAL"):
                    raise ValueError("COORDINATION SWITCH must be {RATIONAL ...}")
                opt = _braced("{" + sw[len("{RATIONAL"):].strip())
                if set(opt) - {"R_0", "NN", "MM", "D_0"}:
                    raise ValueError(f"COORDINATION SWITCH: unsupported {sorted(set(opt) - {'R_0', 'NN', 'MM', 'D_0'})}")
                nn = int(_number(opt.get("NN", "6")))
                mm = int(_number(opt.get("MM", "0")))
                if (mm not in (0, 2 * nn)) or _number(opt.get("D_0", "0")) != 0:
                    raise ValueError("COORDINATION SWITCH: only MM = 2 NN (or 0) and D_0 = 0 match our switch")
                pair = "PAIR" in values
                flag("PAIR")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                r0 = _number(opt["R_0"]) if "R_0" in opt else None
                if r0 is None:
                    raise ValueError("COORDINATION SWITCH needs R_0")
                if pair:
                    if len(ga) != len(gb):
                        raise ValueError("COORDINATION PAIR needs GROUPA and GROUPB of equal length")
                    cvs.append(dict(name=label, kind="contacts", atoms=[[a, b] for a, b in zip(ga, gb)], r0=r0, nn=nn,
                                    pbc=not nopbc))
                else:
                    cvs.append(dict(name=label, kind="coordination", atoms=[ga, gb], r0=r0, nn=nn, pbc=not nopbc))
            elif action == "DIPOLE":                         # H119
                atoms = _atoms(take("GROUP", required=True), cap=None)
                nopbc = "NOPBC" in values
                flag("NOPBC")
                if "COMPONENTS" in values:
                    flag("COMPONENTS")
                    for comp in "xyz":
                        components[f"{label}.{comp}"] = f"{label}{comp}"
                        cvs.append(dict(name=f"{label}{comp}", kind="dipole", atoms=atoms, component=comp, pbc=not nopbc))
                else:
                    cvs.append(dict(name=label, kind="dipole", atoms=atoms, pbc=not nopbc))
            elif action == "PUCKERING":                      # H119
                atoms = _atoms(take("ATOMS", required=True), cap=None)
                from .cv import PUCKER_COMPONENTS
                if len(atoms) not in PUCKER_COMPONENTS:
                    raise ValueError("PUCKERING needs 5 or 6 atoms")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                for comp in PUCKER_COMPONENTS[len(atoms)]:
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="puckering", atoms=atoms, component=comp,
                                    pbc=not nopbc))
            elif action == "DIHCOR":                         # H119
                terms, k = [], 1
                while f"ATOMS{k}" in values:
                    terms.append(_atoms(take(f"ATOMS{k}"), cap=None))
                    if len(terms[-1]) != 8:
                        raise ValueError(f"ATOMS{k} needs 8 atoms")
                    k += 1
                if not terms:
                    raise ValueError("DIHCOR needs ATOMS1=, ATOMS2=, ...")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="dihcor", atoms=terms, pbc=not nopbc))
            elif action == "RMSD":                           # H119
                typ = take("TYPE", "SIMPLE")
                if typ not in ("OPTIMAL", "SIMPLE"):
                    raise ValueError("RMSD TYPE must be OPTIMAL or SIMPLE")
                d = dict(name=label, kind="rmsd", atoms=[], reference_pdb=take("REFERENCE", required=True),
                         type=typ.lower())
                if "SQUARED" in values:
                    flag("SQUARED")
                    d["squared"] = True
                nopbc = "NOPBC" in values
                flag("NOPBC")
                d["pbc"] = not nopbc
                cvs.append(d)
            elif action == "PROJECTION_ON_AXIS":             # H126
                ax = _atoms(take("AXIS_ATOMS", required=True))
                at = _atoms(take("ATOM", required=True))
                if len(ax) != 2 or len(at) != 1:
                    raise ValueError("PROJECTION_ON_AXIS needs AXIS_ATOMS=a,b and ATOM=c")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                for comp in ("proj", "ext"):
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="axis_projection", atoms=[ax[0], ax[1], at[0]],
                                    component=comp, pbc=not nopbc))
            elif action == "VOLUME":                         # H126
                cvs.append(dict(name=label, kind="cell", atoms=[], component="volume"))
            elif action == "CELL":                           # H126
                for comp in ("ax", "by", "cz", "bx", "cx", "cy"):
                    components[f"{label}.{comp}"] = f"{label}{comp}"
                    cvs.append(dict(name=f"{label}{comp}", kind="cell", atoms=[], component=comp))
            elif action == "DHENERGY":                       # H126
                ga = _atoms(take("GROUPA", required=True), cap=None)
                groups = [ga] + ([_atoms(take("GROUPB"), cap=None)] if "GROUPB" in values else [])
                d = dict(name=label, kind="dhenergy", atoms=groups)
                for key, dest in (("I", "ionic_strength"), ("TEMP", "temperature"), ("EPSILON", "epsilon")):
                    if key in values:
                        d[dest] = _number(take(key))
                nopbc = "NOPBC" in values
                flag("NOPBC")
                d["pbc"] = not nopbc
                cvs.append(d)
            elif action == "BRIDGE":                         # H126
                k_at = _atoms(take("BRIDGING_ATOMS", required=True), cap=None)
                ga = _atoms(take("GROUPA", required=True), cap=None)
                gb = _atoms(take("GROUPB", required=True), cap=None)

                def rational(sw):
                    if not sw.startswith("{RATIONAL"):
                        raise ValueError("BRIDGE switches must be {RATIONAL ...}")
                    o = _braced("{" + sw[len("{RATIONAL"):].strip())
                    nn_ = int(_number(o.get("NN", "6")))
                    if set(o) - {"R_0", "NN", "MM", "D_0"} or int(_number(o.get("MM", "0"))) not in (0, 2 * nn_) \
                            or _number(o.get("D_0", "0")) != 0 or "R_0" not in o:
                        raise ValueError("BRIDGE switch: RATIONAL with R_0, NN, MM = 2 NN, D_0 = 0 only")
                    return _number(o["R_0"]), nn_
                if "SWITCH" in values:
                    ra, nn = rational(take("SWITCH"))
                    rb = ra
                else:
                    ra, nn = rational(take("SWITCHA", required=True))
                    rb, nnb = rational(take("SWITCHB", required=True))
                    if nnb != nn:
                        raise ValueError("BRIDGE: SWITCHA and SWITCHB need the same NN here")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="bridge", atoms=[ga, gb, k_at], r0_a=ra, r0_b=rb, nn=nn,
                                pbc=not nopbc))
            elif action == "CONTACTMAP":                     # H126
                pairs, sws, refs, ws, k = [], [], [], [], 1
                gsw = take("SWITCH") if "SWITCH" in values else None      # one switch for every pair
                while f"ATOMS{k}" in values:
                    pr = _atoms(take(f"ATOMS{k}"))
                    if len(pr) != 2:
                        raise ValueError(f"ATOMS{k} needs two atoms")
                    pairs.append(pr)
                    sws.append(take(f"SWITCH{k}") if f"SWITCH{k}" in values else gsw)
                    if sws[-1] is None:
                        raise ValueError(f"CONTACTMAP needs SWITCH{k} (or SWITCH)")
                    refs.append(_number(take(f"REFERENCE{k}")) if f"REFERENCE{k}" in values else None)
                    ws.append(_number(take(f"WEIGHT{k}")) if f"WEIGHT{k}" in values else 1.0)
                    k += 1
                if not pairs:
                    raise ValueError("CONTACTMAP needs ATOMS1=, ...")
                cmd, ssum = "CMDIST" in values, "SUM" in values
                if cmd == ssum:
                    raise ValueError("CONTACTMAP: exactly one of CMDIST / SUM is supported")
                flag("CMDIST") if cmd else flag("SUM")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                parsed = []
                for sw in sws:
                    typ = sw[1:].split()[0] if sw.startswith("{") else ""
                    parsed.append((typ, _braced("{" + sw[1 + len(typ):].strip())))
                kinds_ = {t for t, _ in parsed}
                if kinds_ == {"RATIONAL"}:
                    r0s = {o.get("R_0") for _, o in parsed}
                    nns = {int(_number(o.get("NN", "6"))) for _, o in parsed}
                    if len(r0s) != 1 or len(nns) != 1 or None in r0s:
                        raise ValueError("CONTACTMAP: one R_0 / NN for all RATIONAL switches")
                    nn = nns.pop()
                    if any(set(o) - {"R_0", "NN", "MM", "D_0"} or int(_number(o.get("MM", "0"))) not in (0, 2 * nn)
                           or _number(o.get("D_0", "0")) != 0 for _, o in parsed):
                        raise ValueError("CONTACTMAP: RATIONAL with MM = 2 NN, D_0 = 0 only")
                    r0 = _number(r0s.pop())
                    if cmd:
                        if any(r is None for r in refs):
                            raise ValueError("CONTACTMAP CMDIST needs REFERENCEn for every pair")
                        cvs.append(dict(name=label, kind="contactmap_dist", atoms=pairs, r0=r0, nn=nn,
                                        reference=refs, weights=[w * w for w in ws], pbc=not nopbc))
                    else:
                        if any(r not in (None, 0.0) for r in refs):
                            raise ValueError("CONTACTMAP SUM with REFERENCE has no counterpart here")
                        cvs.append(dict(name=label, kind="contacts", atoms=pairs, r0=r0, nn=nn, weights=ws,
                                        pbc=not nopbc))
                elif kinds_ == {"Q"} and ssum:
                    bl = {(o.get("BETA", "50.0"), o.get("LAMBDA", "1.8")) for _, o in parsed}
                    if len(bl) != 1 or any(abs(w - 1.0 / len(pairs)) > 1e-12 for w in ws) or \
                            any(r not in (None, 0.0) for r in refs) or any(set(o) - {"R_0", "BETA", "LAMBDA", "REF"}
                                                                          for _, o in parsed):
                        raise ValueError("CONTACTMAP SUM with Q switches: one BETA / LAMBDA and WEIGHT = 1/N (native_q)")
                    beta, lam = bl.pop()
                    cvs.append(dict(name=label, kind="native_q", atoms=pairs,
                                    reference=[_number(o["REF"]) for _, o in parsed], beta=_number(beta),
                                    **{"lambda": _number(lam)}, pbc=not nopbc))
                else:
                    raise ValueError("CONTACTMAP: RATIONAL (CMDIST / SUM) or Q (SUM) switches only")
            elif action == "ALPHABETA":                      # TODOLIST 1215 H118
                tors, refs, coefs = [], [], []
                k = 1
                while f"ATOMS{k}" in values:
                    tors.append(_atoms(take(f"ATOMS{k}")))
                    if len(tors[-1]) != 4:
                        raise ValueError(f"ATOMS{k} needs 4 atoms")
                    if f"REFERENCE{k}" in values:
                        refs.append(_number(take(f"REFERENCE{k}")))
                    if f"COEFFICIENT{k}" in values:
                        coefs.append(_number(take(f"COEFFICIENT{k}")))
                    k += 1
                if not tors:
                    raise ValueError("ALPHABETA needs ATOMS1=, ATOMS2=, ...")
                if "REFERENCE" in values:
                    if refs:
                        raise ValueError("give REFERENCE= or REFERENCEn=, not both")
                    refs = [_number(take("REFERENCE"))] * len(tors)
                if len(refs) != len(tors) or (coefs and len(coefs) != len(tors)):
                    raise ValueError("one REFERENCEn (and COEFFICIENTn, if any) per ATOMSn")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                d = dict(name=label, kind="alphabeta", atoms=tors, reference=refs, pbc=not nopbc)
                if coefs:
                    d["coefficient"] = coefs
                cvs.append(d)
            elif action == "DISTANCES":                      # TODOLIST 1215 H118: GROUPA / GROUPB + MIN / ALT_MIN / MAX
                ga = _atoms(take("GROUPA", required=True), cap=None)
                gb = _atoms(take("GROUPB", required=True), cap=None)
                red = [k for k in ("MIN", "ALT_MIN", "MAX") if k in values]
                if len(red) != 1:
                    raise ValueError("DISTANCES needs exactly one of MIN= / ALT_MIN= / MAX={BETA=...}")
                opt = _braced(take(red[0]))
                if set(opt) != {"BETA"}:
                    raise ValueError(f"{red[0]} takes only BETA")
                nopbc = "NOPBC" in values
                flag("NOPBC")
                cvs.append(dict(name=label, kind="min_distance", atoms=[ga, gb], beta=_number(opt["BETA"]),
                                type=red[0].lower(), pbc=not nopbc))
                components[f"{label}.{red[0].lower().replace('_', '')}"] = label        # PLUMED's component name
            elif action in ("BF_LEGENDRE", "BF_FOURIER"):     # H131: helper actions of a VES bias
                gb = lambda v: v if v in ("-pi", "pi") else _number(v)
                helpers[label] = dict(kind="bf", basis="legendre" if action == "BF_LEGENDRE" else "fourier",
                                      order=int(_number(take("ORDER", required=True))),
                                      lo=gb(take("MINIMUM", required=True)), hi=gb(take("MAXIMUM", required=True)))
            elif action == "TD_WELLTEMPERED":                # H131
                helpers[label] = dict(kind="td", biasfactor=_number(take("BIASFACTOR", required=True)))
            elif action == "VES_LINEAR_EXPANSION":           # H131
                if sidecar is not None or ves_open is not None:
                    raise ValueError("one table bias (METAD / OPES_* / PBMETAD / VES) per input")
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("VES_LINEAR_EXPANSION arguments must be previously declared CVs")
                bfs = _csv(take("BASIS_FUNCTIONS", required=True))
                if len(bfs) != len(bargs) or any(helpers.get(b, {}).get("kind") != "bf" for b in bfs):
                    raise ValueError("BASIS_FUNCTIONS: one previously declared BF_LEGENDRE / BF_FOURIER per ARG")
                bf = [helpers[b] for b in bfs]
                d = dict(name=label, kind="ves", cvs=bargs, basis=[b["basis"] for b in bf],
                         order=[b["order"] for b in bf], basis_min=[b["lo"] for b in bf],
                         basis_max=[b["hi"] for b in bf], temperature=_number(take("TEMP", required=True)),
                         grid_bin=[int(_number(v)) for v in _csv(take("GRID_BINS", required=True))])
                if "TARGET_DISTRIBUTION" in values:
                    td = helpers.get(take("TARGET_DISTRIBUTION"), {})
                    if td.get("kind") != "td":
                        raise ValueError("TARGET_DISTRIBUTION must be a previously declared TD_WELLTEMPERED")
                    d.update(target="welltempered", biasfactor=td["biasfactor"])
                ves_open = d
            elif action == "OPT_AVERAGED_SGD":               # H131: completes the VES bias
                if ves_open is None or take("BIAS", required=True) != ves_open["name"]:
                    raise ValueError("OPT_AVERAGED_SGD BIAS= must be the VES_LINEAR_EXPANSION declared before it")
                d = dict(ves_open, pace=int(_number(take("STRIDE", required=True))),
                         stepsize=_number(take("STEPSIZE", required=True)))
                if "TARGETDIST_STRIDE" in values:
                    d["targetdist_stride"] = int(_number(take("TARGETDIST_STRIDE")))
                for key in [k for k in values if k.startswith(("COEFFS_", "GRADIENT_", "HESSIAN_",
                                                                "TARGETDIST_AVERAGES_"))]:
                    values.pop(key)                          # output files and formats
                biases.append(d)
                sidecar, ves_open = {"method": "ves"}, None
            elif action == "ECV_UMBRELLAS_LINE":             # H131: helper of OPES_EXPANDED
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("ECV_UMBRELLAS_LINE arguments must be previously declared CVs")
                e = dict(kind="ecv", cvs=bargs, temperature=_number(take("TEMP", required=True)),
                         cv_min=vector("CV_MIN", required=True), cv_max=vector("CV_MAX", required=True),
                         sigma=_number(take("SIGMA", required=True)))
                for key in ("SPACING", "BARRIER"):
                    if key in values:
                        e[key.lower()] = _number(take(key))
                if "ADD_P0" in values:
                    flag("ADD_P0")
                    e["add_p0"] = True
                helpers[label] = e
            elif action == "OPES_EXPANDED":                  # H131
                if sidecar is not None or ves_open is not None:
                    raise ValueError("one table bias (METAD / OPES_* / PBMETAD / VES) per input")
                a = take("ARG", required=True)
                e = helpers.get(a[:-2], {}) if a.endswith(".*") else {}
                if e.get("kind") != "ecv":
                    raise ValueError("OPES_EXPANDED supports only ARG=<ECV_UMBRELLAS_LINE label>.*")
                for key in ("GRID_MIN", "GRID_MAX", "GRID_BIN"):
                    if key not in values:
                        raise ValueError(f"OPES_EXPANDED needs {key}= here (the path B table; not a PLUMED keyword)")
                gb = lambda v: v if v in ("-pi", "pi") else _number(v)
                d = dict({k: v for k, v in e.items() if k != "kind"}, name=label, kind="opes_expanded",
                         pace=int(_number(take("PACE", required=True))),
                         grid_min=_csv(take("GRID_MIN"), gb), grid_max=_csv(take("GRID_MAX"), gb),
                         grid_bin=[int(_number(v)) for v in _csv(take("GRID_BIN"))])
                if "OBSERVATION_STEPS" in values:
                    d["observation_steps"] = int(_number(take("OBSERVATION_STEPS")))
                for key in ("FILE", "PRINT_STRIDE", "FMT", "STATE_RFILE", "STATE_WFILE", "STATE_WSTRIDE"):
                    values.pop(key, None)
                biases.append(d)
                sidecar = {"method": "opes_expanded"}
            elif action == "PBMETAD":                        # H129
                if sidecar is not None or ves_open is not None:
                    raise ValueError("one table bias (METAD / OPES_* / PBMETAD / VES) per input")
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("PBMETAD arguments must be previously declared CVs")
                gb = lambda v: v if v in ("-pi", "pi") else _number(v)
                d = dict(name=label, kind="pbmetad", cvs=bargs, sigma=vector("SIGMA", required=True),
                         height=_number(take("HEIGHT", required=True)), pace=int(_number(take("PACE", required=True))),
                         temperature=_number(take("TEMP", required=True)),
                         grid_min=_csv(take("GRID_MIN", required=True), gb),
                         grid_max=_csv(take("GRID_MAX", required=True), gb),
                         grid_bin=[int(_number(v)) for v in _csv(take("GRID_BIN", required=True))])
                if "BIASFACTOR" in values:
                    d["biasfactor"] = _number(take("BIASFACTOR"))
                for key in ("FILE", "FMT"):
                    values.pop(key, None)
                biases.append(d)
                sidecar = {"method": "pbmetad"}
            elif action in ("OPES_METAD", "OPES_METAD_EXPLORE"):   # TODOLIST 1215 H120 / H129
                explore = action == "OPES_METAD_EXPLORE"
                if sidecar is not None or ves_open is not None:
                    raise ValueError("one table bias (METAD / OPES_* / PBMETAD / VES) per input")
                if explore:
                    if "FIXED_SIGMA" not in values:
                        raise ValueError("OPES_METAD_EXPLORE needs FIXED_SIGMA here (ours is fixed-sigma; without it "
                                         "PLUMED rescales sigma, a different algorithm)")
                    flag("FIXED_SIGMA")
                    bad = [k for k in ("EXTRA_BIAS", "CALC_WORK", "EXCLUDED_REGION") if k in values]
                    if bad:
                        raise ValueError(f"OPES_METAD_EXPLORE: {bad} not supported (decisions OE1-OE3)")
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("OPES_METAD arguments must be previously declared CVs")
                if values.get("SIGMA", "").upper().startswith("ADAPTIVE"):
                    raise ValueError("SIGMA=ADAPTIVE is not supported (user decision P1): give fixed SIGMA")
                for key in ("GRID_MIN", "GRID_MAX", "GRID_BIN"):
                    if key not in values:
                        raise ValueError(f"OPES_METAD needs {key}= here (the path B table; not a PLUMED keyword)")
                gb = lambda v: v if v in ("-pi", "pi") else _number(v)
                d = dict(name=label, kind="opes_explore" if explore else "opes_metad", cvs=bargs,
                         sigma=vector("SIGMA", required=True),
                         barrier=_number(take("BARRIER", required=True)), pace=int(_number(take("PACE", required=True))),
                         temperature=_number(take("TEMP", required=True)),
                         grid_min=_csv(take("GRID_MIN"), gb), grid_max=_csv(take("GRID_MAX"), gb),
                         grid_bin=[int(_number(v)) for v in _csv(take("GRID_BIN"))])
                if "BIASFACTOR" in values:
                    bf = take("BIASFACTOR")
                    d["biasfactor"] = "inf" if bf.lower() == "inf" else _number(bf)
                for key in ("EPSILON", "KERNEL_CUTOFF", "COMPRESSION_THRESHOLD"):
                    if key in values:
                        d[key.lower()] = _number(take(key))
                if "SIGMA_MIN" in values:
                    d["sigma_min"] = vector("SIGMA_MIN")
                for key in ("FIXED_SIGMA", "NO_ZED", "RECURSIVE_MERGE_OFF", "CALC_WORK"):
                    if key in values:
                        flag(key)
                        d[key.lower()] = True
                if "EXTRA_BIAS" in values:
                    eb = _csv(take("EXTRA_BIAS"))
                    if any(not e.endswith(".bias") for e in eb):
                        raise ValueError("EXTRA_BIAS entries must be <label>.bias")
                    d["extra_bias"] = [e[:-len(".bias")] for e in eb]
                for key in ("FILE", "STATE_RFILE", "STATE_WFILE", "STATE_WSTRIDE", "FMT"):
                    values.pop(key, None)
                biases.append(d)
                sidecar = {"method": "opes_explore" if explore else "opes"}
            elif action == "METAD":                          # TODOLIST 1215 H118
                if sidecar is not None or ves_open is not None:
                    raise ValueError("one table bias (METAD / OPES_* / PBMETAD / VES) per input")
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("METAD arguments must be previously declared CVs")
                d = dict(name=label, kind="metad", cvs=bargs, sigma=vector("SIGMA", required=True),
                         pace=int(_number(take("PACE", required=True))),
                         grid_min=_csv(take("GRID_MIN", required=True), lambda v: v if v in ("-pi", "pi") else _number(v)),
                         grid_max=_csv(take("GRID_MAX", required=True), lambda v: v if v in ("-pi", "pi") else _number(v)),
                         grid_bin=[int(_number(v)) for v in _csv(take("GRID_BIN", required=True))])
                for key, dest in (("HEIGHT", "height"), ("TAU", "tau"), ("BIASFACTOR", "biasfactor"),
                                  ("TEMP", "temperature"), ("DAMPFACTOR", "dampfactor")):
                    if key in values:
                        d[dest] = _number(take(key))
                if "INTERVAL" in values:
                    d["interval"] = vector("INTERVAL")
                if "RCT_USTRIDE" in values:
                    d["rct_ustride"] = int(_number(take("RCT_USTRIDE")))
                for key in ("CALC_RCT", "CALC_MAX_BIAS", "ACCELERATION"):
                    if key in values:
                        flag(key)
                        d[key.lower()] = True
                values.pop("FILE", None)                    # hills go to the Sidecar's log
                biases.append(d)
                sidecar = {"method": "metad"}
            elif action in ("CUSTOM", "MATHEVAL"):           # H134: -> custom (terminal; PERIODIC=NO only)
                cargs = args("ARG", required=True)
                if take("PERIODIC", required=True) != "NO":
                    raise ValueError(f"{action} supports only PERIODIC=NO")
                if not set(cargs) <= {c["name"] for c in cvs}:
                    raise ValueError(f"{action} arguments must be previously declared CVs")
                func = take("FUNC", required=True)
                if func.startswith("{") and func.endswith("}"):
                    func = func[1:-1].strip()
                d = dict(name=label, kind="custom", args=cargs, func=func)
                if "VAR" in values:
                    d["var"] = _csv(take("VAR"))
                cvs.append(d)
            elif action == "COMBINE":
                cargs = args("ARG", required=True)
                if take("PERIODIC", required=True) != "NO":
                    raise ValueError("COMBINE supports only PERIODIC=NO")
                if not set(cargs) <= {c["name"] for c in cvs}:      # nested COMBINE allowed (design_cvgraph.md S6)
                    raise ValueError("COMBINE arguments must be previously declared CVs")
                d = dict(name=label, kind="combine", args=cargs)
                for key, dest in (("COEFFICIENTS", "coefficients"), ("PARAMETERS", "offsets"), ("POWERS", "powers")):
                    if key in values:
                        d[dest] = vector(key)
                cvs.append(d)
            elif action == "BIASVALUE":                      # H135: bias = sum of the args = linear, kappa 1, at 0
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("bias arguments must be previously declared CVs")
                biases.append(dict(name=label, kind="linear", cvs=bargs, at=[0.0] * len(bargs),
                                   kappa=[1.0] * len(bargs)))
            elif action in ("RESTRAINT", "UPPER_WALLS", "LOWER_WALLS"):
                bargs = args("ARG", required=True)
                if not set(bargs) <= {c["name"] for c in cvs}:
                    raise ValueError("bias arguments must be previously declared CVs")
                kind = {"RESTRAINT": "harmonic", "UPPER_WALLS": "upper_wall", "LOWER_WALLS": "lower_wall"}[action]
                at, kap = vector("AT", required=True), vector("KAPPA", required=True)
                slope = vector("SLOPE") if (action == "RESTRAINT" and "SLOPE" in values) else None
                has_slope = slope is not None and any(v != 0 for v in slope)          # TODOLIST 1215 H118
                if not (has_slope and all(v == 0 for v in kap)):
                    d = dict(name=label, kind=kind, cvs=bargs, at=at, kappa=kap)
                    if action != "RESTRAINT":
                        for key, dest in (("EXP", "exp"), ("EPS", "eps"), ("OFFSET", "offset")):
                            if key in values:
                                d[dest] = vector(key)
                    biases.append(d)
                if has_slope:
                    lname = label if all(v == 0 for v in kap) else f"{label}slope"   # names: letters and digits only
                    biases.append(dict(name=lname, kind="linear", cvs=bargs, at=at, kappa=slope))
            else:
                raise ValueError(f"unsupported action {action!r}")
            if values:
                raise ValueError(f"unsupported keywords for {action}: {sorted(values)}")
            # Validate each line now so errors retain their source location.
            config_from_dict({"cvs": cvs, "biases": biases})
        except (ValueError, TypeError) as exc:
            raise ValueError(f"PLUMED line {lineno}: {exc}") from exc
    if ves_open is not None:
        raise ValueError(f"VES_LINEAR_EXPANSION {ves_open['name']} has no OPT_AVERAGED_SGD BIAS={ves_open['name']}")
    out = {"cvs": cvs, "biases": biases}
    if sidecar is not None:
        out["sidecar"] = sidecar
    return config_from_dict(out)


def load_plumed(path):
    with open(path) as fh:
        return parse_plumed(fh.read())


def main(argv=None) -> int:
    """python -m om_sampling.spec.plumed PLUMED.dat [--base base.yaml] [--out config.yaml] (2026-12-16, TODOLIST 1215
    H121): the parsed CVs / biases / sidecar method merged into a base config (its system / run / other blocks; a
    base sidecar block's keys are kept, its method must agree), written as YAML (stdout without --out). The base must
    not define cvs or biases."""
    import argparse
    import sys

    import yaml
    ap = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    ap.add_argument("plumed")
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ignored = []
    cfg = parse_plumed(open(a.plumed).read(), ignored).to_dict()
    for line in ignored:                                    # H135
        sys.stderr.write(f"{a.plumed}: not translated (output only; set run: colvar options instead): {line}\n")
    if a.base:
        base = yaml.safe_load(open(a.base)) or {}
        if base.get("cvs") or base.get("biases"):
            raise SystemExit(f"{a.base}: the base must not define cvs / biases (they come from {a.plumed})")
        if "sidecar" in cfg:
            sc = dict(base.get("sidecar") or {})
            if sc.get("method") not in (None, cfg["sidecar"]["method"]):
                raise SystemExit(f"{a.base}: sidecar.method {sc['method']!r} but {a.plumed} needs "
                                 f"{cfg['sidecar']['method']!r}")
            cfg["sidecar"] = dict(sc, **cfg["sidecar"])
        cfg = dict({k: v for k, v in base.items() if k not in cfg}, **cfg)
    out = config_from_dict(cfg)
    txt = yaml.safe_dump(out.to_dict(), sort_keys=False)
    if a.out:
        open(a.out, "w").write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
