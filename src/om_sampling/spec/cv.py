"""CV specification: plain data, no torch / openmm (v0.3 §2 `spec` layer, §3 `CVSpec(name, kind, atoms, pbc, parameters, units)`).

Conventions (fixed, tested):
  * atoms are 0-based indices into the OpenMM System (PLUMED is 1-based; diagnostics.plumed_driver converts).
  * distance -> nm; angle in [0, pi] rad (vertex = middle point, PLUMED ANGLE with 3 atoms);
    torsion in (-pi, pi] rad, periodic, PLUMED TORSION sign convention;
    combine -> sum_i c_i * diff(x_i, p_i)^n_i (PLUMED COMBINE; diff wraps periodic arguments), non-periodic output.
    trig -> c * f(n * diff(x, x0)), f = cos | sin (periodic embedding of one CV, docs/design_ptp1b_base.md §1, B1;
    PLUMED CUSTOM FUNC=c*cos(n*(x-x0)) PERIODIC=NO); non-periodic output; with a periodic argument n must be an
    integer (otherwise the value jumps at the wrap).
    cvpath -> path CV in the space of other CVs (docs/design_ptp1b_base.md §2, B2; PLUMED FUNCPATHGENERAL):
    D_i = sum_j (c_j * diff(x_j, f_ij))^2 over frames i = 1..K (diff wraps periodic arguments; c_j squared as PLUMED),
    s = sum_i i e^{-lambda D_i} / sum_i e^{-lambda D_i}, z = -(1/lambda) ln sum_i e^{-lambda D_i} (evaluated with
    D_min subtracted, contract §1.2); component s or z; non-periodic output.
    combine, trig and cvpath are the DERIVED_KINDS: CVs of other CVs, no atoms; they nest (topological order,
    cv/selection.py) and share one evaluation layer per depth.
  * a point is one atom or a group; a group is its mass-weighted center (PLUMED COM) or, with
    parameters["center"] == "geometric", its geometric center (PLUMED CENTER).
  * pbc=True (PLUMED default): minimum image for vectors between points, and group atoms are made whole before
    averaging by PLUMED's chaining in the given order, X_i = X_{i-1} + mic(x_i - x_{i-1}) (user 2026-11-15 "A"; until
    then relative to the group's first atom, which broke molecules spanning more than half a box). Correct whenever
    consecutive atoms of the group are less than half a box apart (list atoms in molecule order). Has no effect when
    the System is not periodic.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

GEOMETRIC_KINDS = {"distance": 2, "angle": 3, "torsion": 4}
PAIR_KINDS = ("coordination", "contacts")
DRMSD_KINDS = ("drmsd",)      # 2026-11-26, docs/design_drmsd.md
RMSD_KINDS = ("rmsd", "pathmsd")
SS_KINDS = ("alpharmsd", "antibetarmsd")
STEINHARDT_KINDS = ("q4", "q6", "local_q4", "local_q6")
LOCAL_Q_KINDS = ("local_q4", "local_q6")
DERIVED_KINDS = ("combine", "trig", "cvpath")
TRIG_FUNCTIONS = ("cos", "sin")
KINDS = (tuple(GEOMETRIC_KINDS) + PAIR_KINDS + DRMSD_KINDS + RMSD_KINDS + SS_KINDS + ("gyrate", "position", "hydration")
         + DERIVED_KINDS + STEINHARDT_KINDS)
DEFAULT_UNITS = {"distance": "nm", "angle": "rad", "torsion": "rad", "combine": "", "trig": "", "cvpath": "",
                 "coordination": "", "contacts": "", "drmsd": "nm", "rmsd": "nm", "pathmsd": "",
                 "gyrate": "nm", "position": "nm", "alpharmsd": "", "antibetarmsd": "", "hydration": "",
                 "q4": "", "q6": "", "local_q4": "", "local_q6": ""}
RMSD_TYPES = ("optimal", "simple")
SS_TYPES = ("drmsd", "optimal", "simple")
POSITION_COMPONENTS = ("x", "y", "z")
ANTIBETA_STYLES = ("all", "intra", "inter")
CENTERS = ("mass", "geometric")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")  # used inside OpenMM global-parameter names "<bias>_<p>_<cv>"


def _freeze(x):
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    return x


@dataclass(frozen=True)
class CVSpec:
    """One collective variable. See the module docstring for conventions.

    atoms: geometric kinds -> one entry per point: an int, a selection string (om_sampling.cv.selection), or a list of
        those (a group). A torsion may also be given as a single shortcut string "phi:<res>" / "psi:<res>".
    parameters: geometric -> optional "center" ("mass" | "geometric");
        combine -> "args" (names of CVs of the configuration; a combine may use combines since 2026-11-20, no
                   cycles, docs/design_cvgraph.md S6), "coefficients", "offsets" (PLUMED PARAMETERS), "powers".
        coordination -> atoms=(group A, group B), unique unordered non-self pairs of the Cartesian product;
        contacts -> atoms=((a,b),...), explicit unique unordered pairs, optional per-pair "weights".
        Both pair kinds take "r0" (nm), "nn" (even integer, default 6), and optionally both "cutoff_start"/"cutoff".
        Switch = 1/(1+(r/r0)^nn), optionally multiplied by a quintic taper in squared distance. Dimensionless.
        drmsd -> distance RMSD (docs/design_drmsd.md, 2026-11-26): atoms = ((a,b),...) explicit unique unordered pairs
            (as contacts); "reference" = one reference distance d0 > 0 (nm) per pair; "squared" (default False).
            DRMSD = sqrt((1/N) sum_k (r_k - d0_k)^2) (PLUMED DRMSD; SQUARED gives the mean); r_k minimum-imaged if
            pbc. Gradient defined 0 where the mean is exactly 0. nm (nm^2 if squared).
        rmsd -> PLUMED RMSD (docs/rmsd_path.md): atoms = single atoms (order = PLUMED's whole-molecule chaining order);
            "type" (required: "optimal" | "simple"), "squared" (default False), and either "reference" (n x 3, nm) with
            optional "align" / "displace" weights (default 1), or "reference_pdb" (PLUMED format; then atoms come from
            the file). nm (nm^2 if squared).
        pathmsd -> PLUMED PATHMSD component "s" or "z" (use cv.path_cv for both): "lambda" (1/nm^2), and either
            "frames" (list of n x 3, nm) with optional per-frame "align" / "displace", or "reference_pdb" (frames
            separated by END). s dimensionless (1..N), z nm^2.
        gyrate -> PLUMED GYRATION TYPE=RADIUS (docs/cv_gyrate_position_secondary.md): atoms = a flat list of single
            atoms (no groups); Rg = sqrt(sum_i w_i |x_i - c|^2 / sum_i w_i) with w = 1 and c the geometric centre by
            default ("center": "geometric"; PLUMED's default is unit weights), or w = masses ("center": "mass" =
            PLUMED MASS_WEIGHTED). nm.
        position -> PLUMED POSITION component x/y/z of one point ("component" required; cv.position_cv makes all
            three): a single atom or a group (= CENTER/COM + POSITION). pbc=True (default) minimum-images the
            point against the origin (PLUMED's pbcDistance(0, x)); pbc=False is NOPBC. nm.
        alpharmsd / antibetarmsd -> PLUMED ALPHARMSD / ANTIBETARMSD (docs/cv_gyrate_position_secondary.md): no atoms;
            "residues" = "all" or a list of 0-based residue indices (resolved against the Topology into
            parameters["segments"], one 30-atom tuple each); "type" required (drmsd | optimal | simple; PLUMED's
            default is drmsd); switch "r_0" (nm, default 0.08) / "d_0" / "nn" / "mm" (RATIONAL); "bondlength" (nm,
            default 0.17, drmsd pair selection); antibetarmsd also "style" (all | intra | inter, default all) and
            "strands_cutoff" (nm, 0 = off). Dimensionless (sum of switching functions).
        hydration -> pocket hydration number (docs/cv_hydration.md): atoms = (solvent atoms, solute atoms), two
            disjoint groups of single atoms (e.g. water oxygens, ligand heavy atoms); "r_on" < "r_off" (nm).
            N = sum_i [1 - prod_j (1 - S(r_ij))], S = 1 for r <= r_on, 0 for r >= r_off, quintic smoothstep in r^2
            between: each solvent atom counts at most once (-> the hard count of solvent atoms within (r_on+r_off)/2
            of any solute atom as r_off - r_on -> 0). Dimensionless.
        q4 / q6 -> Steinhardt order parameter (contract §1.5, docs/design_steinhardt.md): atoms = (centres,) or
            (centres, neighbours) (PLUMED SPECIES / SPECIESA + SPECIESB; self pairs never count); switch = the pair-CV
            switch with "r0", even "nn" (default 6) and a required "cutoff_start" < "cutoff" (nm). Value = the
            coordination-weighted mean sum_i |q~_l(i)| / sum_i n_i (user decision S1 = (b), 2026-11-13).
        local_q4 / local_q6 -> PLUMED LOCAL_Q (docs/design_steinhardt.md §6): q~(i) as for q4 / q6 (same atoms and
            switch keys); LOCAL pairs = centre pairs i != j with a second §1.1 switch "local_r0", even "local_nn"
            (default 6), required "local_cutoff_start" < "local_cutoff" (nm). Value = sum_{i!=j} s'_ij Re<q~(i), q~(j)>
            / sum_{i!=j} s'_ij |q~(i)| |q~(j)| (user decision S2 = (c), 2026-11-14), 0 if every weight is 0.
    """
    name: str
    kind: str
    atoms: tuple = ()
    pbc: bool = True
    parameters: dict = field(default_factory=dict)
    units: str = ""

    def __post_init__(self):
        if not NAME_RE.match(self.name):
            raise ValueError(f"CV name {self.name!r}: letters and digits only, starting with a letter "
                             "(it becomes part of OpenMM global-parameter names)")
        if self.kind not in KINDS:
            raise ValueError(f"CV {self.name}: kind {self.kind!r} not in {KINDS}")
        atoms = self.atoms if isinstance(self.atoms, str) else _freeze(self.atoms)
        object.__setattr__(self, "atoms", atoms)
        object.__setattr__(self, "parameters", dict(self.parameters))
        if not self.units:
            object.__setattr__(self, "units", DEFAULT_UNITS[self.kind])
        p = self.parameters
        if self.kind == "combine":
            if self.atoms:
                raise ValueError(f"CV {self.name}: combine takes no atoms")
            args = p.get("args")
            if not args:
                raise ValueError(f"CV {self.name}: combine needs parameters['args']")
            n = len(args)
            p["args"] = tuple(args)
            p["coefficients"] = tuple(float(v) for v in p.get("coefficients", [1.0] * n))
            p["offsets"] = tuple(float(v) for v in p.get("offsets", [0.0] * n))
            p["powers"] = tuple(float(v) for v in p.get("powers", [1.0] * n))
            if not (len(p["coefficients"]) == len(p["offsets"]) == len(p["powers"]) == n):
                raise ValueError(f"CV {self.name}: args/coefficients/offsets/powers lengths differ")
            unknown = set(p) - {"args", "coefficients", "offsets", "powers"}
        elif self.kind == "trig":
            if self.atoms:
                raise ValueError(f"CV {self.name}: trig takes no atoms")
            args = p.get("args")
            if not args or len(args) != 1:
                raise ValueError(f"CV {self.name}: trig needs exactly one argument, parameters['args'] = [cv]")
            p["args"] = tuple(args)
            if p.get("function") not in TRIG_FUNCTIONS:
                raise ValueError(f"CV {self.name}: trig function must be one of {TRIG_FUNCTIONS}")
            for k, d in (("coefficient", 1.0), ("offset", 0.0), ("multiplier", 1.0)):
                p[k] = float(p.get(k, d))
                if not math.isfinite(p[k]):
                    raise ValueError(f"CV {self.name}: trig {k} must be finite")
            unknown = set(p) - {"args", "function", "coefficient", "offset", "multiplier"}
        elif self.kind == "cvpath":
            if self.atoms:
                raise ValueError(f"CV {self.name}: cvpath takes no atoms")
            args = p.get("args")
            if not args:
                raise ValueError(f"CV {self.name}: cvpath needs parameters['args'] (the path's CVs)")
            m = len(args)
            p["args"] = tuple(args)
            frames = p.get("frames")
            if not frames or len(frames) < 2 or any(len(f) != m for f in frames):
                raise ValueError(f"CV {self.name}: cvpath needs >= 2 frames, each with one value per argument ({m})")
            p["frames"] = tuple(tuple(float(v) for v in f) for f in frames)
            p["coefficients"] = tuple(float(v) for v in p.get("coefficients", [1.0] * m))
            if len(p["coefficients"]) != m:
                raise ValueError(f"CV {self.name}: cvpath coefficients need one entry per argument ({m})")
            lam = float(p.get("lambda", float("nan")))
            if not (math.isfinite(lam) and lam > 0):
                raise ValueError(f"CV {self.name}: cvpath lambda must be finite > 0")
            p["lambda"] = lam
            if p.get("component", "s") not in ("s", "z"):
                raise ValueError(f"CV {self.name}: cvpath component must be 's' or 'z'")
            p["component"] = p.get("component", "s")
            if not all(math.isfinite(v) for f in p["frames"] for v in f) or \
                    not all(math.isfinite(v) for v in p["coefficients"]):
                raise ValueError(f"CV {self.name}: cvpath frames and coefficients must be finite")
            unknown = set(p) - {"args", "frames", "coefficients", "lambda", "component"}
        elif self.kind in PAIR_KINDS:
            self._init_pairs()
            return
        elif self.kind in DRMSD_KINDS:
            self._init_drmsd()
            return
        elif self.kind in RMSD_KINDS:
            self._init_rmsd()
            return
        elif self.kind in SS_KINDS:
            self._init_secondary()
            return
        elif self.kind == "hydration":
            self._init_hydration()
            return
        elif self.kind in STEINHARDT_KINDS:
            self._init_steinhardt()
            return
        elif self.kind in ("gyrate", "position"):
            default_center = "geometric" if self.kind == "gyrate" else "mass"   # PLUMED GYRATION: unit weights
            if p.get("center", default_center) not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            unknown = set(p) - {"center"}
            if self.kind == "gyrate":
                if isinstance(self.atoms, str) or not self.atoms:
                    raise ValueError(f"CV {self.name}: gyrate needs a list of single atoms")
                if any(isinstance(e, (list, tuple)) for e in self.atoms):
                    raise ValueError(f"CV {self.name}: gyrate takes single atoms (a flat list), not groups")
            else:
                if p.get("component") not in POSITION_COMPONENTS:
                    raise ValueError(f"CV {self.name}: position component must be one of {POSITION_COMPONENTS} "
                                     "(cv.position_cv makes all three)")
                unknown -= {"component"}
                if isinstance(self.atoms, str) or not isinstance(self.atoms, tuple) or len(self.atoms) != 1:
                    raise ValueError(f"CV {self.name}: position needs exactly one atom or group")
        else:
            if p.get("center", "mass") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            if not (isinstance(self.atoms, str) and self.kind == "torsion"):
                if len(self.atoms) != GEOMETRIC_KINDS[self.kind]:
                    raise ValueError(f"CV {self.name}: {self.kind} needs {GEOMETRIC_KINDS[self.kind]} points, got {len(self.atoms)}")
            unknown = set(p) - {"center"}
        if unknown:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(unknown)}")

    def _init_hydration(self):
        """Two atom groups and the switching window; disjointness is checked after resolution (cv.selection)."""
        p = self.parameters
        if set(p) - {"r_on", "r_off"}:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - {'r_on', 'r_off'})}")
        if isinstance(self.atoms, str) or len(self.atoms) != 2:
            raise ValueError(f"CV {self.name}: hydration needs atoms = (solvent atoms, solute atoms)")
        if "r_on" not in p or "r_off" not in p:
            raise ValueError(f"CV {self.name}: hydration needs r_on and r_off (nm)")
        on, off = float(p["r_on"]), float(p["r_off"])
        if not (math.isfinite(on) and math.isfinite(off) and 0 <= on < off):
            raise ValueError(f"CV {self.name}: need finite 0 <= r_on < r_off (nm)")
        p.update(r_on=on, r_off=off)

    def _init_steinhardt(self):
        """One or two atom groups and the §1.1 switch with a required cutoff (contract §1.5); local_q*: also the
        LOCAL switch local_r0 / local_nn / local_cutoff_start / local_cutoff (docs/design_steinhardt.md §6)."""
        p = self.parameters
        allowed = {"r0", "nn", "cutoff_start", "cutoff"}
        if self.kind in LOCAL_Q_KINDS:
            allowed |= {"local_" + k for k in ("r0", "nn", "cutoff_start", "cutoff")}
        if set(p) - allowed:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - allowed)}")
        if isinstance(self.atoms, str) or len(self.atoms) not in (1, 2):
            raise ValueError(f"CV {self.name}: {self.kind} needs atoms = (centres,) or (centres, neighbours)")
        if "r0" not in p or not math.isfinite(float(p["r0"])) or float(p["r0"]) <= 0:
            raise ValueError(f"CV {self.name}: r0 must be finite and > 0 (nm)")
        p["r0"] = float(p["r0"])
        nn = p.get("nn", 6)
        if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
            raise ValueError(f"CV {self.name}: nn must be a positive even integer >= 2")
        p["nn"] = nn
        if "cutoff" not in p or "cutoff_start" not in p:
            raise ValueError(f"CV {self.name}: {self.kind} needs cutoff_start and cutoff (nm): the switch must reach 0 "
                             "smoothly (contract §1.5)")
        start, end = float(p["cutoff_start"]), float(p["cutoff"])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"CV {self.name}: need finite 0 <= cutoff_start < cutoff (nm)")
        p.update(cutoff_start=start, cutoff=end)
        if self.kind in LOCAL_Q_KINDS:
            if "local_r0" not in p or not math.isfinite(float(p["local_r0"])) or float(p["local_r0"]) <= 0:
                raise ValueError(f"CV {self.name}: local_r0 must be finite and > 0 (nm)")
            p["local_r0"] = float(p["local_r0"])
            nn = p.get("local_nn", 6)
            if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
                raise ValueError(f"CV {self.name}: local_nn must be a positive even integer >= 2")
            p["local_nn"] = nn
            if "local_cutoff" not in p or "local_cutoff_start" not in p:
                raise ValueError(f"CV {self.name}: {self.kind} needs local_cutoff_start and local_cutoff (nm)")
            start, end = float(p["local_cutoff_start"]), float(p["local_cutoff"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError(f"CV {self.name}: need finite 0 <= local_cutoff_start < local_cutoff (nm)")
            p.update(local_cutoff_start=start, local_cutoff=end)

    def _init_pairs(self):
        """Static complete pairs; see docs/physics_contract.md for the switch and cutoff semantics."""
        p = self.parameters
        allowed = {"r0", "nn", "cutoff_start", "cutoff"}
        if self.kind == "contacts":
            allowed.add("weights")
        if set(p) - allowed:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - allowed)}")
        if isinstance(self.atoms, str) or not self.atoms:
            raise ValueError(f"CV {self.name}: {self.kind} needs atom groups/pairs")
        if self.kind == "coordination":
            if len(self.atoms) != 2:
                raise ValueError(f"CV {self.name}: coordination needs two atom groups")
        elif any(not isinstance(e, tuple) or len(e) != 2 for e in self.atoms):
            raise ValueError(f"CV {self.name}: contacts needs explicit two-atom pairs")
        if "r0" not in p or not math.isfinite(float(p["r0"])) or float(p["r0"]) <= 0:
            raise ValueError(f"CV {self.name}: r0 must be finite and > 0 (nm)")
        p["r0"] = float(p["r0"])
        nn = p.get("nn", 6)
        if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
            raise ValueError(f"CV {self.name}: nn must be a positive even integer >= 2")
        p["nn"] = nn
        if ("cutoff" in p) != ("cutoff_start" in p):
            raise ValueError(f"CV {self.name}: cutoff and cutoff_start must be specified together")
        if "cutoff" in p:
            start, end = float(p["cutoff_start"]), float(p["cutoff"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError(f"CV {self.name}: need finite 0 <= cutoff_start < cutoff (nm)")
            p.update(cutoff_start=start, cutoff=end)
        if self.kind == "contacts":
            weights = tuple(float(w) for w in p.get("weights", [1.0] * len(self.atoms)))
            if len(weights) != len(self.atoms) or not all(math.isfinite(w) for w in weights):
                raise ValueError(f"CV {self.name}: one finite weight per contact required")
            p["weights"] = weights

    def _init_drmsd(self):
        """docs/design_drmsd.md D1 / D2: explicit pairs, one reference distance each, optional squared."""
        p = self.parameters
        if set(p) - {"reference", "squared"}:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - {'reference', 'squared'})}")
        if isinstance(self.atoms, str) or not self.atoms:
            raise ValueError(f"CV {self.name}: drmsd needs explicit two-atom pairs")
        if any(not isinstance(e, tuple) or len(e) != 2 for e in self.atoms):
            raise ValueError(f"CV {self.name}: drmsd needs explicit two-atom pairs")
        ref = p.get("reference")
        if ref is None or isinstance(ref, (str, bytes)):
            raise ValueError(f"CV {self.name}: drmsd needs parameters['reference'] (one distance per pair, nm)")
        ref = tuple(float(x) for x in ref)
        if len(ref) != len(self.atoms) or not all(math.isfinite(x) and x > 0 for x in ref):
            raise ValueError(f"CV {self.name}: one finite reference distance > 0 (nm) per pair required "
                             f"({len(self.atoms)} pairs, {len(ref)} distances)")
        p["reference"] = ref
        sq = p.get("squared", False)
        if not isinstance(sq, bool):
            raise ValueError(f"CV {self.name}: squared must be true or false")
        p["squared"] = sq
        if sq and self.units == "nm":
            object.__setattr__(self, "units", "nm^2")

    def _init_rmsd(self):
        """Reference structures, weights and options of rmsd / pathmsd (docs/rmsd_path.md). Inline arrays win over
        reference_pdb when both are present (to_dict writes both: the file name is provenance)."""
        import numpy as np
        p = self.parameters
        path = self.kind == "pathmsd"
        key = "frames" if path else "reference"
        allowed = {key, "reference_pdb", "align", "displace"} | ({"component", "lambda"} if path else {"type", "squared"})
        if set(p) - allowed:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - allowed)}")
        if key in p:
            refs = list(p[key]) if path else [p[key]]
            n_frames = len(refs)

            def weights(name):
                w = p.get(name)
                if w is None:
                    return [np.ones(len(refs[0]))] * n_frames
                w = np.asarray(w, dtype=np.float64)
                return [w] * n_frames if w.ndim == 1 else list(w)
            align, displace = weights("align"), weights("displace")
        elif "reference_pdb" in p:
            from .pdb import read_frames
            frames = read_frames(p["reference_pdb"])
            if not path and len(frames) != 1:
                raise ValueError(f"CV {self.name}: {p['reference_pdb']} has {len(frames)} frames, rmsd needs one")
            if any(f["atoms"] != frames[0]["atoms"] for f in frames):
                raise ValueError(f"CV {self.name}: frames of {p['reference_pdb']} must contain the same atoms in the same order")
            if self.atoms and tuple(self.atoms) != tuple(frames[0]["atoms"]):
                raise ValueError(f"CV {self.name}: atoms differ from those of {p['reference_pdb']}; omit atoms to use the file's")
            object.__setattr__(self, "atoms", tuple(frames[0]["atoms"]))
            refs = [f["xyz"] for f in frames]
            align, displace = [f["align"] for f in frames], [f["displace"] for f in frames]
        else:
            raise ValueError(f"CV {self.name}: {self.kind} needs '{key}' or 'reference_pdb'")
        if isinstance(self.atoms, str) or not self.atoms or any(isinstance(e, tuple) for e in self.atoms):
            raise ValueError(f"CV {self.name}: {self.kind} needs a list of single atoms (no groups)")
        n = len(self.atoms)
        if len(set(self.atoms)) != n:
            raise ValueError(f"CV {self.name}: duplicate atoms")
        refs = [np.asarray(r, dtype=np.float64) for r in refs]
        for name, arrs in (("reference", refs), ("align", align), ("displace", displace)):
            shape = (n, 3) if name == "reference" else (n,)
            if len(arrs) != len(refs) or any(a.shape != shape or not np.all(np.isfinite(a)) for a in arrs):
                raise ValueError(f"CV {self.name}: every {name} must be finite with shape {shape}")
        frz = lambda a: tuple(tuple(float(v) for v in r) for r in a) if a.ndim == 2 else tuple(float(v) for v in a)
        if path:
            if p.get("component") not in ("s", "z"):
                raise ValueError(f"CV {self.name}: pathmsd component must be 's' or 'z' (cv.path_cv makes both)")
            lam = float(p.get("lambda", float("nan")))
            if not (math.isfinite(lam) and lam > 0):
                raise ValueError(f"CV {self.name}: lambda must be finite and > 0 (1/nm^2)")
            p.update(frames=tuple(frz(r) for r in refs), align=tuple(frz(a) for a in align),
                     displace=tuple(frz(d) for d in displace), **{"lambda": lam})
            if p["component"] == "z" and self.units == DEFAULT_UNITS["pathmsd"]:
                object.__setattr__(self, "units", "nm^2")
        else:
            if p.get("type") not in RMSD_TYPES:
                raise ValueError(f"CV {self.name}: rmsd type must be given explicitly, one of {RMSD_TYPES} "
                                 "(PLUMED's silent default is simple)")
            sq = p.get("squared", False)
            if not isinstance(sq, bool):
                raise ValueError(f"CV {self.name}: squared must be true or false")
            p.update(reference=frz(refs[0]), align=frz(align[0]), displace=frz(displace[0]), squared=sq)
            if sq and self.units == DEFAULT_UNITS["rmsd"]:
                object.__setattr__(self, "units", "nm^2")

    def _init_secondary(self):
        """alpharmsd / antibetarmsd parameters (docs/cv_gyrate_position_secondary.md). The segments themselves are
        filled in by om_sampling.cv.protein.resolve_ss against a Topology (parameters["segments"], one 30-atom
        tuple each)."""
        p = self.parameters
        allowed = {"type", "r_0", "d_0", "nn", "mm", "bondlength", "residues", "segments"}
        if self.kind == "antibetarmsd":
            allowed |= {"style", "strands_cutoff"}
        if set(p) - allowed:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(set(p) - allowed)}")
        if p.get("type") not in SS_TYPES:
            raise ValueError(f"CV {self.name}: {self.kind} type must be given explicitly, one of {SS_TYPES} "
                             "(PLUMED's silent default is drmsd)")
        residues = p.get("residues")
        if residues != "all":
            if not isinstance(residues, (list, tuple)) or not residues:
                raise ValueError(f"CV {self.name}: residues must be \"all\" or a non-empty list of 0-based indices")
            residues = [int(r) for r in residues]
            if any(r < 0 for r in residues) or len(set(residues)) != len(residues):
                raise ValueError(f"CV {self.name}: residues must be unique non-negative indices")
            p["residues"] = tuple(residues)
        r0 = float(p.get("r_0", 0.08))
        d0 = float(p.get("d_0", 0.0))
        if not (math.isfinite(r0) and r0 > 0) or not math.isfinite(d0):
            raise ValueError(f"CV {self.name}: r_0 must be finite > 0 (nm) and d_0 finite")
        nn = p.get("nn", 8)
        mm = p.get("mm", 12)
        for name, v in (("nn", nn), ("mm", mm)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"CV {self.name}: {name} must be an integer >= 1")
        if not nn < mm:
            raise ValueError(f"CV {self.name}: need nn < mm (PLUMED RATIONAL)")
        bl = float(p.get("bondlength", 0.17))
        if not (math.isfinite(bl) and bl > 0):
            raise ValueError(f"CV {self.name}: bondlength must be finite > 0 (nm)")
        p.update(r_0=r0, d_0=d0, nn=nn, mm=mm, bondlength=bl)
        if self.kind == "antibetarmsd":
            style = p.get("style", "all")
            if style not in ANTIBETA_STYLES:
                raise ValueError(f"CV {self.name}: style must be one of {ANTIBETA_STYLES}")
            cut = float(p.get("strands_cutoff", 0.0))
            if not (math.isfinite(cut) and cut >= 0):
                raise ValueError(f"CV {self.name}: strands_cutoff must be finite >= 0 (nm; 0 = off)")
            p.update(style=style, strands_cutoff=cut)

    @property
    def period(self) -> float:
        """Period of the CV, 0.0 if non-periodic."""
        return 2 * math.pi if self.kind == "torsion" else 0.0

    @property
    def resolved(self) -> bool:
        if self.kind in DERIVED_KINDS:
            return True
        if self.kind in SS_KINDS:
            return "segments" in self.parameters
        if isinstance(self.atoms, str):
            return False
        return all(isinstance(a, int) or (isinstance(a, tuple) and all(isinstance(b, int) for b in a)) for a in self.atoms)

    def to_dict(self) -> dict:
        def thaw(x):
            return [thaw(v) for v in x] if isinstance(x, tuple) else x
        d = {"name": self.name, "kind": self.kind}
        if self.kind not in DERIVED_KINDS:
            d["atoms"] = thaw(self.atoms)
            d["pbc"] = self.pbc
        d.update({k: thaw(v) for k, v in self.parameters.items()})
        d["units"] = self.units
        return d
