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
    displacement -> one Cartesian component ("component" x | y | z) of the vector from point 0 to point 1
    (minimum image if pbc; PLUMED DISTANCE COMPONENTS), nm, non-periodic.
    axis_projection -> points (a, b, c): u = b - a, w = c - a (minimum image if pbc); "component" proj = w . u / |u|
    (signed, nm) or ext = |w - proj u / |u|| (distance from the axis, nm; PLUMED PROJECTION_ON_AXIS AXIS_ATOMS=a,b
    ATOM=c); non-periodic. Both 2026-12-15 (TODOLIST 1215 H3); groups as for distance ("center"). MOLINK: module >= 0.8.29.
    dipole -> PLUMED DIPOLE: atoms = a flat list of >= 2 single atoms, made whole by chaining (as gyrate) if pbc;
    charges q_i ("charges", e; default: the System's NonbondedForce charges, filled in by the TorchForce leg's
    PathABias) shifted by their mean so the group is neutral; mu = sum_i q_i' x_i; "component" norm (default, |mu|)
    | x | y | z; e nm, non-periodic. 2026-12-16 (TODOLIST 1215 H14); MOLINK: module >= 0.8.32.
    dihcor -> PLUMED DIHCOR: atoms = ((a1..a8), ...) one tuple of 8 single atoms per term (torsion a1-a4 and torsion
    a5-a8); s = sum_terms 0.5 (1 + cos(phi - psi)); minimum image on the bond vectors if pbc; dimensionless,
    non-periodic. 2026-12-16 (TODOLIST 1215 H14). MOLINK since 2026-12-22 (as torsion, combine and trig rows).
    puckering -> PLUMED PUCKERING (2026-12-16, TODOLIST 1215 H14): atoms = the 5 or 6 ring atoms in ring order (single
    atoms, made whole by chaining if pbc); "component" for 5: phs (rad, periodic), amp (rad), Zx, Zy (rad; from the
    torsions (1,2,3,4) and (3,4,0,1), Altona-Sundaralingam form as PLUMED); for 6 (Cremer-Pople): qx, qy, qz,
    amplitude (nm), theta (rad, computed as atan2(sqrt(2(A^2+B^2)), C), equal to PLUMED's acos form), phi (rad,
    periodic, atan2(-A, B) in (-pi, pi]; PLUMED declares [0, 2pi): the same angle modulo 2pi). MOLINK: module >= 0.8.32.
    gyration_shape -> PLUMED GYRATION TYPE = TRACE | KAPPA2 | ASPHERICITY | ACYLINDRICITY | GTPC_1..3 | GYRATION_1..3
    ("type" lower case; 2026-12-16, TODOLIST 1215 H20): atoms a flat list of single atoms (made whole if pbc), weights
    unit ("center" geometric, PLUMED default) or masses ("center" mass, MASS_WEIGHTED); T = sum_i w_i d_i d_i^T / W
    (W = sum w), eigenvalues l0 >= l1 >= l2; trace = 2 W tr(T) (PLUMED's unnormalized form), kappa2 =
    1 - 3 (l0 l1 + l1 l2 + l0 l2) / tr^2, asphericity = sqrt(l0 - (l1 + l2) / 2), acylindricity = sqrt(l1 - l2),
    gtpc_k = sqrt(l_{k-1}), gyration_1 = sqrt(l1 + l2), gyration_2 = sqrt(l0 + l2), gyration_3 = sqrt(l0 + l1).
    TorchForce leg (eigenvalues in closed form, no eigh: CUDA-Graph safe; gradients diverge at degenerate
    eigenvalues, as any eigenvalue function).
    dhenergy -> PLUMED DHENERGY (2026-12-16, TODOLIST 1215 H31): atoms = (A,) or (A, B), groups of single atoms;
    E = (138.935458111 / epsilon) sum_pairs q_i q_j exp(-k r_ij) / r_ij, k = sqrt(I / (epsilon T)) * 502.903741125
    nm^-1 (PLUMED's constants), pairs i < j within A (one group) or A x B (two groups; a pair of an atom with itself is
    skipped), minimum image if pbc; kJ/mol, non-periodic. Parameters "ionic_strength" (M, default 1.0), "temperature"
    (K, default 300.0), "epsilon" (default 80.0) - PLUMED's defaults; "charges" (e, one per atom of A then B; default:
    the System's NonbondedForce charges, filled in by the TorchForce leg's PathABias). Dense pair list (no neighbour
    list): meant for small groups. MOLINK: module >= 0.8.29.
    cell -> PLUMED VOLUME / CELL (2026-12-16, TODOLIST 1215 H37): no atoms (atoms = ()); "component" volume (default,
    nm^3, det of the box = ax by cz for OpenMM's reduced triclinic box) | ax | by | cz | bx | cx | cy (nm; box vectors
    a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz)). Depends on the box only (no atom forces; a bias on it acts on
    the volume through the barostat's energy differences). Needs a periodic System. TorchForce leg.
    plane_distance -> points (a, b, c, d): n = (b - a) x (c - a) / |...| (minimum image if pbc), value = (d - a) . n
    ("component" signed, default, nm; abs = its absolute value): the distance of d from the plane through a, b, c,
    signed by the right-hand rule. 2026-12-16 (TODOLIST 1215 H40); groups as for distance. MOLINK: module >= 0.8.29.
    contactmap_dist -> PLUMED CONTACTMAP CMDIST (2026-12-16, TODOLIST 1215 H71): atoms = ((a, b), ...) pairs of single
    atoms, s_ij = 1 / (1 + (r / r0)^nn) (the coordination switch; "r0" nm, "nn" even, default 6), "reference" = one
    target value per pair (or "reference_distances" in nm, converted with the same switch), "weights" (default 1):
    value = sum w (s_ij - ref_ij)^2; minimum image if pbc; dimensionless. A separate kind (contacts is shared with the
    MOLINK / PLUMED legs). TorchForce leg. PLUMED's CMDIST squares the weighted difference, sum (w (s - ref))^2
    (colvar/ContactMap.cpp), so it equals this one with WEIGHT = sqrt(w) (w >= 0); the two agree as written only for
    w in {0, 1} (corrected 2026-12-16, H124; the definition itself is unchanged).
    hbond_count -> smooth hydrogen-bond count (2026-12-16, TODOLIST 1215 H89): atoms = (((D, H), (D, H), ...),
    (A, A, ...)) donor-hydrogen pairs and acceptors (single atoms); N = sum_{(D,H), A, A != D} s(r_HA) a(theta),
    s(r) = 1 / (1 + (r / r0)^nn) ("r0" nm, default 0.25; "nn" even, default 6), theta = the D-H...A angle at H,
    a(theta) = 1 / (1 + exp(-(theta - theta0) / w)) ("theta0" rad, default 2.356 = 135 deg; "width" rad, default 0.1);
    minimum image if pbc; dense (|DH| x |A| terms). TorchForce leg.
    pca_projection -> projection on a Cartesian PCA eigenvector (the idea of PLUMED PCAVARS, TYPE=OPTIMAL, uniform
    weights; not compared against PLUMED), 2026-12-16 (TODOLIST 1215 H101): atoms = a flat list of single atoms (made
    whole by chaining if pbc); x_c = positions minus their centroid, R = the rotation minimizing sum |R x_c - ref|^2
    (ref = "reference" centred), value = sum_a (R x_c,a - ref_a) . v_a ("vector" (n, 3)); nm for a unit vector. Inline
    reference / vector, or "file" = an analysis.cart_pca npz + "component". The rotation's derivative enters the
    gradient (first-order perturbation of the quaternion eigenvector, as rmsd with align != displace). TorchForce leg.
    alphabeta -> PLUMED ALPHABETA (2026-12-16, TODOLIST 1215 H112): atoms = ((a, b, c, d), ...) one tuple of 4 single
    atoms per torsion; "reference" (rad) and "coefficient" (default 1): one value for all or one per torsion;
    s = sum_i c_i (0.5 + 0.5 cos(phi_i - ref_i)); minimum image on the bond vectors if pbc; dimensionless. MOLINK as
    dihcor.
    min_distance -> PLUMED DISTANCES GROUPA=A GROUPB=B with MIN={BETA=b} (2026-12-16, TODOLIST 1215 H102): atoms =
    (A, B) two disjoint groups of single atoms, r over all A x B pairs (minimum image if pbc); "beta" (> 0, required, as
    PLUMED) and "type": min (default) b / log sum exp(b / r) | alt_min -(1/b) log sum exp(-b r) | max b log sum
    exp(r / b) (PLUMED MultiColvarShortcuts; log-sum-exp evaluated shifted, same value without overflow); nm.
    MOLINK: module >= 0.8.32.
    native_q -> fraction of native contacts (Best, Hummer & Eaton, PNAS 110, 17874 (2013)), 2026-12-16 (TODOLIST 1215
    H43): atoms = ((a, b), ...) explicit pairs of single atoms, "reference" = their native distances r0 (nm, > 0),
    Q = (1/N) sum_pairs 1 / (1 + exp(beta (r - lambda r0))), "beta" (nm^-1, default 50) and "lambda" (default 1.8:
    the paper's heavy-atom values); minimum image if pbc; dimensionless, non-periodic. cv.native.native_pairs builds
    the pairs from a reference structure (heavy atoms of residues more than 3 apart within 0.45 nm). MOLINK: module >= 0.8.29.
    cylinder_count -> smooth count of atoms inside a cylinder (channel / pore occupancy; 2026-12-16, TODOLIST 1215 H50):
    atoms = (a, b, (s_1, s_2, ...)): axis from point a to point b (atoms or groups, "center" as distance), counted atoms
    s_i (single atoms); with u = (b - a) / L, L = |b - a|, z_i = (s_i - a) . u, rho_i = |s_i - a - z_i u| (minimum
    image if pbc), N = sum_i sig((R - rho_i) / w) sig(z_i / w) sig((L - z_i) / w), sig = logistic; "radius" R (nm),
    "width" w (nm, default 0.02). Dimensionless, non-periodic. TorchForce leg.
    bridge -> PLUMED BRIDGE (2026-12-16, TODOLIST 1215 H51): atoms = (A, B, K) groups of single atoms (K = the bridging
    atoms, e.g. water oxygens); N = sum_{a in A} sum_{b in B} sum_{k in K} s_A(r_ak) s_B(r_kb) (pairs of an atom with
    itself count 0, as PLUMED), s(r) = 1 / (1 + (r / r0)^nn) (PLUMED RATIONAL with MM = 2 NN, the coordination
    switch), "r0_a" / "r0_b" (nm; or "r0" for both), "nn" (even, default 6); minimum image if pbc. Evaluated as
    sum_k (sum_a s_A)(sum_b s_B): cost (|A| + |B|) |K|, dense (no neighbour list). Dimensionless. TorchForce leg.
    bridge2 -> bridges through two different atoms of K (2026-12-22, plan 12-16 T142): atoms = (A, B, K) as bridge;
    N = sum_{k != l in K} u_k W(r_kl) v_l, u_k = sum_{a in A} S(r_ak), v_l = sum_{b in B} S(r_lb); S = 1 up to "r_on", 0
    from "r_off", W the same with "rw_on" / "rw_off" (nm; quintic smoothstep in r^2, contract §1.1). "max_waters" (default
    32): the most atoms of K allowed within r_off of A, and of B; more -> NaN (not a truncated sum). One-water bridges
    are not in it (bridge). Dimensionless, minimum image if pbc. TorchForce leg.
    cavity_volume -> free volume of a pocket, nm^3 (2026-12-22, plan 12-16 T143): atoms = (a, b, c, P): frame origin a, x axis
    a->b, c in the xy plane (atoms or groups, geometric centres), P = pocket atoms (single atoms). Voxels of "spacing" (nm)
    fill "box_min" .. "box_max" (3 values each, nm, in that frame); V = dV sum_m exp(-alpha sum_i S_i(|r_i - g_m|)), S_i = 1
    up to radius_i - smooth, 0 from radius_i + smooth ("radius" one value or one per atom of P, nm; "smooth" default 0.05;
    "alpha" default 3). Cost voxels x |P|.
    pocket_water -> the part of that volume taken by water: atoms = (a, b, c, P, W), W e.g. all water oxygens;
    dV sum_m exp(-L_P) (1 - exp(-L_W)), "water_radius" (default 0.14), "max_waters" (default 64) atoms nearest to the box
    centre are looked at; if more can reach the box -> NaN.
    graph_heat_trace -> Tr exp(-t L), L = D - A of the graph on the points `atoms` (atoms or groups) with edges S(r) (1 up to
    "r_on", 0 from "r_off", nm), "t" > 0: a smooth count of connected components for large t (T144).
    graph_fiedler -> lambda_2 of the same L: 0 when the graph falls apart. Readout only (no bias: its gradient jumps at
    lambda_2 = lambda_3).
    piv -> permutation-invariant pair descriptor: atoms = (A, B), over the distinct pairs the values S(r): "power" q (1-8):
    sum S^q; or "rank" k: the k-th largest S, readout only. All of these: minimum image if pbc, TorchForce leg.
    site_match -> how many sites are filled by different atoms: atoms = (site_1, ..., site_M, W), a site an atom or a group
    (geometric centre), W the interchangeable atoms (e.g. water oxygens, ions). Soft matching in which a site takes at most
    one atom and an atom at most one site, with weights "strength" x S(r) (default 100; one site with one atom at r <= "r_on"
    counts 0.90; 1000: 0.97), S = 1 up to "r_on", 0 from "r_off" (nm). Between 0 and M; smooth; swapping two atoms of W
    changes nothing; an atom near two sites is not counted twice (hydration does). "max_atoms" (default 64) atoms nearest to a site
    are used; if more are within r_off -> NaN (2026-12-23). MOLINK: module >= 0.8.33 (sites single atoms, at most 32, max_atoms <= 128).
    sprint -> SPRINT coordinates (Pietrucci and Andreoni 2011) of the contact graph on the points `atoms`, A_ij = S(r_ij):
    s_i = sqrt(N) lambda v_i, lambda and v >= 0 the leading eigenpair of A. "component": lambda (default) | total (sum of s_i) |
    node (s of point "index", from 1) | rank (the "index"-th smallest s_i, readout only: its gradient jumps where two swap
    order). If the graph falls apart into parts with equal lambda, v is not defined and the gradient of total / node diverges;
    lambda has the kink of a level crossing there (2026-12-23), TorchForce leg. Both: minimum image if pbc.
    water_wire -> how much is missing for a water wire between two points, nm (2026-12-23, TODOLIST 16): atoms = (A, B, W), A and B atoms or
    groups (geometric centres), W the waters (oxygens). Over all chains A - w - ... - B of at most "max_links" links (default 12), whose
    waters lie in the tube of radius "r_off" about the segment A-B (weight S, 1 up to "r_on"):
    W = -(1/beta) ln sum_chains prod S(w) prod exp(-beta c(d)), c(d) = hop + smooth ln(1 + e^((d - r0) / smooth)): a soft minimum over chains of
    (sum of what the links exceed "r0" by) + hop x (number of links). About hop x links when a chain of links <= r0 exists, plus the width of the gap when
    not; with no water |AB| - r0. Every link pulls with at most 1, and a change of the best chain is smooth. "r0" default 0.35 (O-O limit of a
    hydrogen bond, Luzar and Chandler 1996), "smooth" 0.01 nm, "beta" 100 nm^-1, "hop" 0.02 nm (without it the number of detours would lower W; the
    neighbours of a water times e^(-beta hop) should stay below 1). "max_atoms" (default 64): more waters in the tube -> NaN. |AB|, and |AB| / 2 + r_off, must
    stay below half the box. Positions only: no hydrogens, no direction. analysis.water_wire gives chain, break and lifetime of a trajectory.
    ligand_pose -> pose of a ligand in the frame of three receptor points (2026-12-23, TODOLIST 17): atoms = (P1, P2, P3, L): origin P1, axis e1 = P1 -> P2,
    P3 in the e1 e2 plane (atoms or groups, geometric centres), L the ligand's single atoms (made whole by chaining if pbc). "component":
    axial (centre of L along e1, nm) | radial (its distance from the axis, nm; no gradient on the axis) | cosine (of the angle between e1 and the vector L_i -> L_j, "vector": [i, j],
    counted from 0 in L) | cosine2 (its square: the same for a vector and its reverse) | rmsd, msd (nm, nm^2; to "reference", the (n, 3) coordinates of L in that
    frame, no fit of the ligand: shift, turn and shape all count). "permutations": equivalent orders of L (from 0; default only the given one); the msd is then
    sum_p m_p e^(-b m_p) / sum_p e^(-b m_p), b = "sharpness" (nm^-2, default 1000: poses within 0.001 nm^2 of the best one are mixed), smooth where two equivalents swap.
    cv.pose writes reference and permutations from a PDB. Both kinds: minimum image if pbc, TorchForce leg.
    point_distance -> distance of one point (atom or group, "center" as distance) from a fixed point in space
    "point" = [x, y, z] (nm) (PLUMED FIXEDATOM + DISTANCE), minimum image if pbc; "component" norm (default, nm) | x |
    y | z (the minimum-imaged displacement point - fixed). 2026-12-16 (TODOLIST 1215 H56); MOLINK: module >= 0.8.32.
    plane_angle -> points (a, b, c, d, e, f): the angle between the normals n1 = (b - a) x (c - a) and n2 = (e - d) x
    (f - d) (minimum image if pbc), "component" angle (default, [0, pi] rad) | acute (acos|cos|, [0, pi/2]: planes
    without orientation, e.g. ring stacking; not differentiable at pi/2). 2026-12-16 (TODOLIST 1215 H68); MOLINK: module >= 0.8.32.
    vector_angle -> points (a, b, c, d), angle between b - a and d - c in [0, pi] rad (minimum image if pbc;
    "component" defaults to angle); non-periodic; MOLINK: module >= 0.8.29. 2026-12-16 (TODOLIST 1215 H25). PLUMED ANGLE ATOMS=a,b,c,d with 4
    atoms takes the vectors a - b and d - c (colvar/Angle.cpp: delta(pos[1], pos[0]), delta(pos[2], pos[3])), i.e.
    pi minus this angle; this one is PLUMED ANGLE ATOMS=b,a,c,d (corrected 2026-12-16, H123: the earlier note said
    "PLUMED ANGLE with 4 atoms" without the order; the definition itself is unchanged).
    model -> frozen TorchScript model of other CVs (2026-12-15, TODOLIST 1215 H2; 2.0 plan Pillar 4.1): value =
    model(x).reshape(-1)[output], x = the argument CVs' values (1-D, length len(args), in "dtype" float32 | float64,
    default float32); "file" = a torch.jit.save'd module. Terminal: its arguments are non-model CVs and no other
    CV may use it (biases may); evaluated after every derived layer; non-periodic output; TorchForce leg only.
    custom -> a Lepton-style expression of other CVs (2026-12-16, TODOLIST 1215 H132; PLUMED CUSTOM / MATHEVAL with
    PERIODIC=NO): parameters args (CVs), var (their names in func; default x, y, z, t as PLUMED), func (syntax and
    functions: spec/expression.py). Terminal like model (args are non-terminal CVs; only biases use it); non-periodic;
    TorchForce leg only (MOLINK refuses it as an unknown kind).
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
SS_KINDS = ("alpharmsd", "antibetarmsd", "parabetarmsd")   # parabeta 2026-12-16 (TODOLIST 1215 H98)
STEINHARDT_KINDS = ("q4", "q6", "local_q4", "local_q6")
LOCAL_Q_KINDS = ("local_q4", "local_q6")
DERIVED_KINDS = ("combine", "trig", "cvpath")
VEC_KINDS = {"displacement": 2, "axis_projection": 3, "vector_angle": 4, "plane_distance": 4, "plane_angle": 6}   # 2026-12-15 (TODOLIST 1215 H3), see the module docstring
VEC_COMPONENTS = {"displacement": ("x", "y", "z"), "axis_projection": ("proj", "ext"), "vector_angle": ("angle",), "plane_distance": ("signed", "abs"),
                   "plane_angle": ("angle", "acute")}
PUCKER_COMPONENTS = {5: ("phs", "amp", "Zx", "Zy"), 6: ("qx", "qy", "qz", "phi", "theta", "amplitude")}
PUCKER_PERIODIC = ("phs", "phi")
GYRATION_TYPES = ("trace", "kappa2", "asphericity", "acylindricity", "gtpc_1", "gtpc_2", "gtpc_3",
                  "gyration_1", "gyration_2", "gyration_3")
DIPOLE_COMPONENTS = ("norm", "x", "y", "z")  # dipole (2026-12-16, TODOLIST 1215 H14), see the module docstring
MODEL_KINDS = ("model",)                     # 2026-12-15 (TODOLIST 1215 H2): terminal, see the module docstring
CUSTOM_KINDS = ("custom",)                   # 2026-12-16 (TODOLIST 1215 H132): terminal like model
TERMINAL_KINDS = MODEL_KINDS + CUSTOM_KINDS
MODEL_DTYPES = ("float32", "float64")
TRIG_FUNCTIONS = ("cos", "sin")
CELL_COMPONENTS = ("volume", "ax", "by", "cz", "bx", "cx", "cy")   # cell (2026-12-16, TODOLIST 1215 H37)
KINDS = (tuple(GEOMETRIC_KINDS) + PAIR_KINDS + DRMSD_KINDS + RMSD_KINDS + SS_KINDS + ("gyrate", "position", "hydration")
         + DERIVED_KINDS + STEINHARDT_KINDS + MODEL_KINDS + CUSTOM_KINDS + tuple(VEC_KINDS)
         + ("dipole", "dihcor", "puckering", "gyration_shape", "dhenergy", "cell", "native_q", "cylinder_count", "bridge", "bridge2", "cavity_volume", "pocket_water", "graph_heat_trace", "graph_fiedler", "piv", "site_match", "sprint", "water_wire", "ligand_pose", "point_distance", "contactmap_dist", "hbond_count", "pca_projection", "min_distance", "alphabeta"))
DEFAULT_UNITS = {"distance": "nm", "angle": "rad", "torsion": "rad", "combine": "", "trig": "", "cvpath": "",
                 "coordination": "", "contacts": "", "drmsd": "nm", "rmsd": "nm", "pathmsd": "",
                 "gyrate": "nm", "position": "nm", "alpharmsd": "", "antibetarmsd": "", "parabetarmsd": "", "hydration": "",
                 "q4": "", "q6": "", "local_q4": "", "local_q6": "", "model": "", "custom": "",
                 "displacement": "nm", "axis_projection": "nm", "vector_angle": "rad", "plane_distance": "nm", "plane_angle": "rad", "dipole": "e nm", "dihcor": "", "puckering": "", "gyration_shape": "", "dhenergy": "kJ/mol", "cell": "nm", "native_q": "", "cylinder_count": "", "bridge": "", "bridge2": "", "cavity_volume": "nm^3", "pocket_water": "nm^3", "graph_heat_trace": "", "graph_fiedler": "", "piv": "", "site_match": "", "sprint": "", "water_wire": "nm", "ligand_pose": "nm", "point_distance": "nm", "contactmap_dist": "", "hbond_count": "", "pca_projection": "nm", "min_distance": "nm", "alphabeta": ""}
READOUT_ONLY = ("graph_fiedler",)     # plus piv with rank: gradients that jump; no bias may act on them (readout_only)


def readout_only(cv) -> bool:
    return cv.kind in READOUT_ONLY or (cv.kind == "piv" and "rank" in cv.parameters) or \
        (cv.kind == "sprint" and cv.parameters.get("component") == "rank")


MIN_DISTANCE_TYPES = ("min", "alt_min", "max")   # PLUMED DISTANCES MIN / ALT_MIN / MAX (TODOLIST 1215 H102)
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
        parabetarmsd -> PLUMED PARABETARMSD: as antibetarmsd (style, strands_cutoff), parallel strand pairs, each
            segment's RMSD the lower of PLUMED's two parallel references (LOWEST).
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
        elif self.kind == "model":
            if self.atoms:
                raise ValueError(f"CV {self.name}: model takes no atoms")
            args = p.get("args")
            if not args:
                raise ValueError(f"CV {self.name}: model needs parameters['args'] (the input CVs)")
            p["args"] = tuple(args)
            if not isinstance(p.get("file"), str) or not p["file"]:
                raise ValueError(f"CV {self.name}: model needs parameters['file'] (a torch.jit.save'd module)")
            out = p.get("output", 0)
            if isinstance(out, bool) or not isinstance(out, int) or out < 0:
                raise ValueError(f"CV {self.name}: model output must be an integer >= 0, got {out!r}")
            p["output"] = int(out)
            p["dtype"] = p.get("dtype", "float32")
            if p["dtype"] not in MODEL_DTYPES:
                raise ValueError(f"CV {self.name}: model dtype must be one of {MODEL_DTYPES}")
            unknown = set(p) - {"args", "file", "output", "dtype"}
        elif self.kind == "custom":                 # H132
            from .expression import parse as parse_expression
            if self.atoms:
                raise ValueError(f"CV {self.name}: custom takes no atoms")
            args = p.get("args")
            if not args:
                raise ValueError(f"CV {self.name}: custom needs parameters['args'] (the input CVs)")
            p["args"] = tuple(args)
            var = p.get("var")
            if var is None:
                if len(args) > 4:
                    raise ValueError(f"CV {self.name}: custom with more than 4 args needs var (names)")
                var = ["x", "y", "z", "t"][:len(args)]          # PLUMED CUSTOM's default VAR
            p["var"] = tuple(var)
            if len(p["var"]) != len(args):
                raise ValueError(f"CV {self.name}: custom var has {len(p['var'])} names for {len(args)} args")
            try:
                parse_expression(p.get("func"), p["var"])
            except ValueError as e:
                raise ValueError(f"CV {self.name}: {e}") from None
            unknown = set(p) - {"args", "var", "func"}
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
        elif self.kind in VEC_KINDS:
            if p.get("center", "mass") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            if self.kind == "vector_angle":
                p["component"] = p.get("component", "angle")
            if self.kind == "plane_distance":
                p["component"] = p.get("component", "signed")
            if self.kind == "plane_angle":
                p["component"] = p.get("component", "angle")
            if p.get("component") not in VEC_COMPONENTS[self.kind]:
                raise ValueError(f"CV {self.name}: {self.kind} component must be one of {VEC_COMPONENTS[self.kind]}")
            if isinstance(self.atoms, str) or len(self.atoms) != VEC_KINDS[self.kind]:
                raise ValueError(f"CV {self.name}: {self.kind} needs {VEC_KINDS[self.kind]} points")
            unknown = set(p) - {"center", "component"}
        elif self.kind == "gyration_shape":
            if isinstance(self.atoms, str) or len(self.atoms) < 3 or any(isinstance(e, (list, tuple)) for e in self.atoms):
                raise ValueError(f"CV {self.name}: gyration_shape needs a flat list of >= 3 single atoms")
            if p.get("type") not in GYRATION_TYPES:
                raise ValueError(f"CV {self.name}: gyration_shape type must be one of {GYRATION_TYPES}")
            if p.get("center", "geometric") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            unknown = set(p) - {"type", "center"}
        elif self.kind == "puckering":
            if isinstance(self.atoms, str) or len(self.atoms) not in (5, 6) or \
                    any(isinstance(e, (list, tuple)) for e in self.atoms):
                raise ValueError(f"CV {self.name}: puckering needs 5 or 6 single ring atoms")
            if p.get("component") not in PUCKER_COMPONENTS[len(self.atoms)]:
                raise ValueError(f"CV {self.name}: puckering component for a {len(self.atoms)}-ring must be one of "
                                 f"{PUCKER_COMPONENTS[len(self.atoms)]}")
            unknown = set(p) - {"component"}
        elif self.kind == "alphabeta":
            if isinstance(self.atoms, str) or not self.atoms or any(
                    not isinstance(t, tuple) or len(t) != 4 or any(isinstance(a, tuple) for a in t) for t in self.atoms):
                raise ValueError(f"CV {self.name}: alphabeta needs atoms = ((4 single atoms), ...), one tuple per torsion")
            n_t = len(self.atoms)
            for key, dflt in (("reference", None), ("coefficient", 1.0)):
                v = p.get(key, dflt)
                if v is None:
                    raise ValueError(f"CV {self.name}: alphabeta needs reference (rad; one value or one per torsion)")
                v = [float(v)] * n_t if isinstance(v, (int, float)) else [float(x) for x in v]
                if len(v) != n_t or not all(math.isfinite(x) for x in v):
                    raise ValueError(f"CV {self.name}: alphabeta {key}: one finite value or one per torsion ({n_t})")
                p[key] = tuple(v)
            unknown = set(p) - {"reference", "coefficient"}
        elif self.kind == "dihcor":
            if isinstance(self.atoms, str) or not self.atoms or any(
                    not isinstance(t, tuple) or len(t) != 8 or any(isinstance(a, tuple) for a in t) for t in self.atoms):
                raise ValueError(f"CV {self.name}: dihcor needs atoms = ((8 single atoms), ...), one tuple per term")
            unknown = set(p)
        elif self.kind == "point_distance":
            if isinstance(self.atoms, str) or len(self.atoms) != 1:
                raise ValueError(f"CV {self.name}: point_distance needs exactly one atom or group")
            pt = tuple(float(v) for v in (p.get("point") or ()))
            if len(pt) != 3 or not all(math.isfinite(v) for v in pt):
                raise ValueError(f"CV {self.name}: point_distance needs point = [x, y, z] (nm)")
            p["point"] = pt
            p["component"] = p.get("component", "norm")
            if p["component"] not in ("norm", "x", "y", "z"):
                raise ValueError(f"CV {self.name}: point_distance component must be norm | x | y | z")
            if p.get("center", "mass") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            unknown = set(p) - {"point", "component", "center"}
        elif self.kind == "bridge":
            if isinstance(self.atoms, str) or len(self.atoms) != 3:
                raise ValueError(f"CV {self.name}: bridge needs atoms = (A, B, K) groups")
            r0 = p.pop("r0", None)
            for key in ("r0_a", "r0_b"):
                v = p.get(key, r0)
                if v is None or not (math.isfinite(float(v)) and float(v) > 0):
                    raise ValueError(f"CV {self.name}: bridge needs {key} (or r0) finite and > 0 (nm)")
                p[key] = float(v)
            nn = p.get("nn", 6)
            if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
                raise ValueError(f"CV {self.name}: nn must be a positive even integer >= 2")
            p["nn"] = nn
            unknown = set(p) - {"r0_a", "r0_b", "nn"}
        elif self.kind == "bridge2":
            if isinstance(self.atoms, str) or len(self.atoms) != 3:
                raise ValueError(f"CV {self.name}: bridge2 needs atoms = (A, B, K) groups")
            for on, off in (("r_on", "r_off"), ("rw_on", "rw_off")):
                if on not in p or off not in p or not 0 < float(p[on]) < float(p[off]) < math.inf:
                    raise ValueError(f"CV {self.name}: bridge2 needs 0 < {on} < {off} (nm)")
                p[on], p[off] = float(p[on]), float(p[off])
            m = p.get("max_waters", 32)
            if isinstance(m, bool) or not isinstance(m, int) or m < 2:
                raise ValueError(f"CV {self.name}: max_waters must be an integer >= 2")
            p["max_waters"] = m
            unknown = set(p) - {"r_on", "r_off", "rw_on", "rw_off", "max_waters"}
        elif self.kind in ("cavity_volume", "pocket_water"):
            n = 4 if self.kind == "cavity_volume" else 5
            if isinstance(self.atoms, str) or len(self.atoms) != n:
                raise ValueError(f"CV {self.name}: {self.kind} needs atoms = (a, b, c, pocket atoms{', waters' * (n == 5)})")
            for k in ("box_min", "box_max"):
                v = tuple(float(x) for x in (p.get(k) or ()))
                if len(v) != 3 or not all(math.isfinite(x) for x in v):
                    raise ValueError(f"CV {self.name}: {k} needs 3 values (nm)")
                p[k] = v
            if any(a >= b for a, b in zip(p["box_min"], p["box_max"])):
                raise ValueError(f"CV {self.name}: box_min < box_max needed on every axis")
            for k, dflt in (("spacing", None), ("smooth", 0.05), ("alpha", 3.0)) + ((("water_radius", 0.14),) if n == 5 else ()):
                v = p.get(k, dflt)
                if v is None or not (math.isfinite(float(v)) and float(v) > 0):
                    raise ValueError(f"CV {self.name}: {self.kind} needs {k} finite and > 0")
                p[k] = float(v)
            r = p.get("radius")
            if r is None:
                raise ValueError(f"CV {self.name}: {self.kind} needs radius (nm; one value or one per pocket atom)")
            p["radius"] = tuple(float(x) for x in r) if isinstance(r, (list, tuple)) else float(r)
            rs = p["radius"] if isinstance(p["radius"], tuple) else (p["radius"],)
            if any(not x > p["smooth"] for x in rs + ((p["water_radius"],) if n == 5 else ())):
                raise ValueError(f"CV {self.name}: radii must be larger than smooth")
            if n == 5:
                p["max_waters"] = int(p.get("max_waters", 64))
                if p["max_waters"] < 1:
                    raise ValueError(f"CV {self.name}: max_waters must be >= 1")
            unknown = set(p) - {"box_min", "box_max", "spacing", "smooth", "alpha", "radius"} - \
                ({"water_radius", "max_waters"} if n == 5 else set())
        elif self.kind in ("graph_heat_trace", "graph_fiedler", "piv"):
            if isinstance(self.atoms, str) or len(self.atoms) < 2 or (self.kind == "piv" and len(self.atoms) != 2):
                raise ValueError(f"CV {self.name}: {self.kind} needs " + ("atoms = (A, B)" if self.kind == "piv" else "at least 2 points"))
            if "r_on" not in p or "r_off" not in p or not 0 < float(p["r_on"]) < float(p["r_off"]) < math.inf:
                raise ValueError(f"CV {self.name}: {self.kind} needs 0 < r_on < r_off (nm)")
            p["r_on"], p["r_off"] = float(p["r_on"]), float(p["r_off"])
            allowed = {"r_on", "r_off"}
            if self.kind == "graph_heat_trace":
                p["t"] = float(p.get("t", 0.0))
                if not (math.isfinite(p["t"]) and p["t"] > 0):
                    raise ValueError(f"CV {self.name}: graph_heat_trace needs t > 0")
                allowed.add("t")
            if self.kind == "piv":
                if ("power" in p) == ("rank" in p):
                    raise ValueError(f"CV {self.name}: piv needs exactly one of power and rank")
                k = "power" if "power" in p else "rank"
                if isinstance(p[k], bool) or not isinstance(p[k], int) or p[k] < 1 or (k == "power" and p[k] > 8):
                    raise ValueError(f"CV {self.name}: piv {k} must be an integer >= 1 (power <= 8)")
                allowed.add(k)
            unknown = set(p) - allowed
        elif self.kind == "water_wire":
            if isinstance(self.atoms, str) or len(self.atoms) != 3:
                raise ValueError(f"CV {self.name}: water_wire needs atoms = (A, B, waters)")
            if "r_on" not in p or "r_off" not in p or not 0 < float(p["r_on"]) < float(p["r_off"]) < math.inf:
                raise ValueError(f"CV {self.name}: water_wire needs 0 < r_on < r_off (nm)")
            p["r_on"], p["r_off"] = float(p["r_on"]), float(p["r_off"])
            for k, dflt in (("r0", 0.35), ("smooth", 0.01), ("beta", 100.0), ("hop", 0.02)):
                p[k] = float(p.get(k, dflt))
                if not math.isfinite(p[k]) or p[k] < 0 or (p[k] == 0 and k != "hop"):
                    raise ValueError(f"CV {self.name}: water_wire needs {k} > 0")
            p["max_links"], p["max_atoms"] = int(p.get("max_links", 12)), int(p.get("max_atoms", 64))
            if p["max_links"] < 2 or p["max_atoms"] < 1:
                raise ValueError(f"CV {self.name}: water_wire needs max_links >= 2 and max_atoms >= 1")
            unknown = set(p) - {"r_on", "r_off", "r0", "smooth", "beta", "hop", "max_links", "max_atoms"}
        elif self.kind == "ligand_pose":
            if isinstance(self.atoms, str) or len(self.atoms) != 4:
                raise ValueError(f"CV {self.name}: ligand_pose needs atoms = (P1, P2, P3, ligand atoms)")
            c = p.get("component")
            if c not in ("axial", "radial", "cosine", "cosine2", "rmsd", "msd"):
                raise ValueError(f"CV {self.name}: ligand_pose component must be axial, radial, cosine, cosine2, rmsd or msd")
            allowed = {"component"}
            if c in ("cosine", "cosine2"):
                v = p.get("vector")
                if not isinstance(v, (list, tuple)) or len(v) != 2 or v[0] == v[1] or any(isinstance(k, bool) or not isinstance(k, int) for k in v):
                    raise ValueError(f"CV {self.name}: ligand_pose {c} needs vector = [i, j], two positions in the ligand's atom list")
                allowed.add("vector")
            elif c in ("rmsd", "msd"):
                r = p.get("reference")
                if not isinstance(r, (list, tuple)) or not r or any(not isinstance(q, (list, tuple)) or len(q) != 3 for q in r):
                    raise ValueError(f"CV {self.name}: ligand_pose {c} needs reference = one [x, y, z] (nm, receptor frame) per ligand atom (cv.pose writes it)")
                p["reference"] = tuple(tuple(float(z) for z in q) for q in r)
                p["sharpness"] = float(p.get("sharpness", 1000.0))
                if not (math.isfinite(p["sharpness"]) and p["sharpness"] > 0):
                    raise ValueError(f"CV {self.name}: ligand_pose needs sharpness > 0")
                allowed |= {"reference", "permutations", "sharpness"}
            if self.units == DEFAULT_UNITS["ligand_pose"] and c in ("cosine", "cosine2", "msd"):
                object.__setattr__(self, "units", "nm^2" if c == "msd" else "")
            unknown = set(p) - allowed
        elif self.kind in ("site_match", "sprint"):
            if isinstance(self.atoms, str) or len(self.atoms) < 2:
                raise ValueError(f"CV {self.name}: {self.kind} needs " + ("atoms = (site, ..., movable atoms)" if self.kind == "site_match" else "at least 2 points"))
            if "r_on" not in p or "r_off" not in p or not 0 < float(p["r_on"]) < float(p["r_off"]) < math.inf:
                raise ValueError(f"CV {self.name}: {self.kind} needs 0 < r_on < r_off (nm)")
            p["r_on"], p["r_off"] = float(p["r_on"]), float(p["r_off"])
            allowed = {"r_on", "r_off"}
            if self.kind == "site_match":
                p["strength"], p["max_atoms"] = float(p.get("strength", 100.0)), int(p.get("max_atoms", 64))
                if not (math.isfinite(p["strength"]) and p["strength"] > 0) or p["max_atoms"] < 1:
                    raise ValueError(f"CV {self.name}: site_match needs strength > 0 and max_atoms >= 1")
                allowed |= {"strength", "max_atoms"}
            else:
                p["component"] = p.get("component", "lambda")
                if p["component"] not in ("lambda", "total", "node", "rank"):
                    raise ValueError(f"CV {self.name}: sprint component must be lambda, total, node or rank")
                allowed.add("component")
                if p["component"] in ("node", "rank"):
                    k = p.get("index")
                    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(self.atoms):
                        raise ValueError(f"CV {self.name}: sprint {p['component']} needs index 1 .. {len(self.atoms)}")
                    allowed.add("index")
            unknown = set(p) - allowed
        elif self.kind == "cylinder_count":
            if isinstance(self.atoms, str) or len(self.atoms) != 3:
                raise ValueError(f"CV {self.name}: cylinder_count needs atoms = (a, b, (counted atoms...))")
            for key, dflt in (("radius", None), ("width", 0.02)):
                v = p.get(key, dflt)
                if v is None or not (math.isfinite(float(v)) and float(v) > 0):
                    raise ValueError(f"CV {self.name}: cylinder_count {key} must be finite and > 0 (nm)")
                p[key] = float(v)
            if p.get("center", "mass") not in CENTERS:
                raise ValueError(f"CV {self.name}: center must be one of {CENTERS}")
            unknown = set(p) - {"radius", "width", "center"}
        elif self.kind == "hbond_count":
            if isinstance(self.atoms, str) or len(self.atoms) != 2:
                raise ValueError(f"CV {self.name}: hbond_count needs atoms = (((D, H), ...), (A, ...))")
            for key, dflt in (("r0", 0.25), ("theta0", 2.356194490192345), ("width", 0.1)):
                v = float(p.get(key, dflt))
                if not (math.isfinite(v) and v > 0):
                    raise ValueError(f"CV {self.name}: hbond_count {key} must be finite and > 0")
                p[key] = v
            nn = p.get("nn", 6)
            if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
                raise ValueError(f"CV {self.name}: nn must be a positive even integer >= 2")
            p["nn"] = nn
            unknown = set(p) - {"r0", "theta0", "width", "nn"}
        elif self.kind == "contactmap_dist":
            if isinstance(self.atoms, str) or not self.atoms or any(
                    not isinstance(e, tuple) or len(e) != 2 or any(isinstance(a, tuple) for a in e) for e in self.atoms):
                raise ValueError(f"CV {self.name}: contactmap_dist needs atoms = ((a, b), ...) pairs of single atoms")
            r0 = float(p.get("r0", float("nan")))
            if not (math.isfinite(r0) and r0 > 0):
                raise ValueError(f"CV {self.name}: contactmap_dist r0 must be finite and > 0 (nm)")
            p["r0"] = r0
            nn = p.get("nn", 6)
            if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2 or nn % 2:
                raise ValueError(f"CV {self.name}: nn must be a positive even integer >= 2")
            p["nn"] = nn
            n = len(self.atoms)
            if ("reference" in p) == ("reference_distances" in p):
                raise ValueError(f"CV {self.name}: give exactly one of reference / reference_distances")
            if "reference_distances" in p:
                d = [float(v) for v in p.pop("reference_distances")]
                if len(d) != n or not all(math.isfinite(v) and v > 0 for v in d):
                    raise ValueError(f"CV {self.name}: one reference distance > 0 per pair")
                p["reference"] = [1.0 / (1.0 + (v / r0) ** nn) for v in d]
            ref = tuple(float(v) for v in p["reference"])
            w = tuple(float(v) for v in p.get("weights", [1.0] * n))
            if len(ref) != n or len(w) != n or not all(math.isfinite(v) for v in ref + w):
                raise ValueError(f"CV {self.name}: one finite reference and weight per pair")
            p["reference"], p["weights"] = ref, w
            unknown = set(p) - {"r0", "nn", "reference", "weights"}
        elif self.kind == "pca_projection":
            self._init_pca()
            return
        elif self.kind == "min_distance":
            if isinstance(self.atoms, str) or len(self.atoms) != 2:
                raise ValueError(f"CV {self.name}: min_distance needs atoms = (A, B), two groups of single atoms")
            b = float(p.get("beta", float("nan")))
            if not (math.isfinite(b) and b > 0):
                raise ValueError(f"CV {self.name}: min_distance needs beta finite > 0 (PLUMED BETA)")
            p["beta"] = b
            p["type"] = p.get("type", "min")
            if p["type"] not in MIN_DISTANCE_TYPES:
                raise ValueError(f"CV {self.name}: min_distance type must be one of {MIN_DISTANCE_TYPES}")
            unknown = set(p) - {"beta", "type"}
        elif self.kind == "native_q":
            if isinstance(self.atoms, str) or not self.atoms or any(
                    not isinstance(e, tuple) or len(e) != 2 or any(isinstance(a, tuple) for a in e) for e in self.atoms):
                raise ValueError(f"CV {self.name}: native_q needs atoms = ((a, b), ...) pairs of single atoms")
            ref = tuple(float(v) for v in (p.get("reference") or ()))
            if len(ref) != len(self.atoms) or not all(math.isfinite(v) and v > 0 for v in ref):
                raise ValueError(f"CV {self.name}: native_q needs one reference distance > 0 (nm) per pair")
            p["reference"] = ref
            for key, dflt in (("beta", 50.0), ("lambda", 1.8)):
                v = float(p.get(key, dflt))
                if not (math.isfinite(v) and v > 0):
                    raise ValueError(f"CV {self.name}: native_q {key} must be finite and > 0")
                p[key] = v
            unknown = set(p) - {"reference", "beta", "lambda"}
        elif self.kind == "cell":
            if isinstance(self.atoms, str) or len(self.atoms) != 0:
                raise ValueError(f"CV {self.name}: cell takes no atoms (atoms = [])")
            p["component"] = p.get("component", "volume")
            if p["component"] not in CELL_COMPONENTS:
                raise ValueError(f"CV {self.name}: cell component must be one of {CELL_COMPONENTS}")
            unknown = set(p) - {"component"}
        elif self.kind == "dhenergy":
            if isinstance(self.atoms, str) or len(self.atoms) not in (1, 2):
                raise ValueError(f"CV {self.name}: dhenergy needs atoms = (A,) or (A, B), groups of single atoms")
            for key, dflt in (("ionic_strength", 1.0), ("temperature", 300.0), ("epsilon", 80.0)):
                v = float(p.get(key, dflt))
                if not (math.isfinite(v) and (v > 0 or (key == "ionic_strength" and v == 0))):
                    raise ValueError(f"CV {self.name}: dhenergy {key} must be finite and > 0 (ionic_strength >= 0)")
                p[key] = v
            if p.get("charges") is not None:
                q = tuple(float(v) for v in p["charges"])
                if not all(math.isfinite(v) for v in q):
                    raise ValueError(f"CV {self.name}: dhenergy charges must be finite")
                p["charges"] = q
            unknown = set(p) - {"ionic_strength", "temperature", "epsilon", "charges"}
        elif self.kind == "dipole":
            if isinstance(self.atoms, str) or len(self.atoms) < 2 or \
                    any(isinstance(e, (list, tuple)) for e in self.atoms):
                raise ValueError(f"CV {self.name}: dipole needs a flat list of >= 2 single atoms")
            p["component"] = p.get("component", "norm")
            if p["component"] not in DIPOLE_COMPONENTS:
                raise ValueError(f"CV {self.name}: dipole component must be one of {DIPOLE_COMPONENTS}")
            if p.get("charges") is not None:
                q = tuple(float(v) for v in p["charges"])
                if len(q) != len(self.atoms) or not all(math.isfinite(v) for v in q):
                    raise ValueError(f"CV {self.name}: dipole charges need one finite value per atom")
                p["charges"] = q
            unknown = set(p) - {"component", "charges"}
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

    def _init_pca(self):
        """pca_projection (2026-12-16, TODOLIST 1215 H101): inline "reference" + "vector" ((n, 3) nm / unit-free) win
        over "file" (an analysis.cart_pca npz: reference, eigenvectors (K, n, 3), atoms) + "component" (0-based
        eigenvector index, default 0); atoms may be omitted with "file" (then the file's atoms)."""
        import numpy as np
        p = self.parameters
        unknown = set(p) - {"reference", "vector", "file", "component"}
        if unknown:
            raise ValueError(f"CV {self.name}: unknown parameters {sorted(unknown)}")
        if "reference" not in p or "vector" not in p:
            if "file" not in p:
                raise ValueError(f"CV {self.name}: pca_projection needs reference + vector, or file (analysis.cart_pca)")
            k = p.get("component", 0)
            if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                raise ValueError(f"CV {self.name}: pca_projection component must be an integer >= 0")
            with np.load(p["file"]) as z:
                if k >= z["eigenvectors"].shape[0]:
                    raise ValueError(f"CV {self.name}: {p['file']} has {z['eigenvectors'].shape[0]} eigenvectors")
                p["reference"], p["vector"] = z["reference"], z["eigenvectors"][k]
                file_atoms = tuple(int(a) for a in z["atoms"])
            if not self.atoms:
                object.__setattr__(self, "atoms", file_atoms)
            p["component"] = k
        if isinstance(self.atoms, str) or not self.atoms or any(isinstance(e, (list, tuple)) for e in self.atoms):
            raise ValueError(f"CV {self.name}: pca_projection needs a flat list of single atoms")
        ref, vec = (np.asarray(p[k], dtype=np.float64) for k in ("reference", "vector"))
        if ref.ndim != 2 or ref.shape[1] != 3 or vec.shape != ref.shape or len(ref) < 3 or \
                not (np.all(np.isfinite(ref)) and np.all(np.isfinite(vec))):
            raise ValueError(f"CV {self.name}: pca_projection reference and vector must be finite (n >= 3, 3) arrays")
        frz = lambda a: tuple(tuple(float(v) for v in r) for r in a)
        p["reference"], p["vector"] = frz(ref), frz(vec)

    def _init_secondary(self):
        """alpharmsd / antibetarmsd parameters (docs/cv_gyrate_position_secondary.md). The segments themselves are
        filled in by om_sampling.cv.protein.resolve_ss against a Topology (parameters["segments"], one 30-atom
        tuple each)."""
        p = self.parameters
        allowed = {"type", "r_0", "d_0", "nn", "mm", "bondlength", "residues", "segments"}
        if self.kind in ("antibetarmsd", "parabetarmsd"):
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
        if self.kind in ("antibetarmsd", "parabetarmsd"):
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
        if self.kind == "puckering":
            return 2 * math.pi if self.parameters.get("component") in PUCKER_PERIODIC else 0.0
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
