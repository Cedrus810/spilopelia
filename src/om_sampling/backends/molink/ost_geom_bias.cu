/*
 * ost_geom_bias.cu — MOLINK leg M1 (docs/design_molink_leg.md; user 2026-11-05 "明确 MOLINK 做起来 多个方法 都做起来"):
 * geometric CVs + static biases as one C ABI module (molink/sdk/include/molink/abi.h 0.1, loader design §2.3-§2.5),
 * executed by MOLINKForce("abi.module") inside OpenMM's CUDA context.
 *
 * Semantics = the TorchForce leg (cv/reference.py, bias/reference.py, contract §1-§2):
 *   CVs (points are single atoms; pbc: every difference vector is minimum-imaged with the box, OpenMM reduced form,
 *   c then b then a, floor(d / L + 0.5), as backends/torch/geometry.mic):
 *     distance  |P1 - P0|
 *     angle     atan2(|r1 x r2|, r1 . r2), r1 = P0 - P1, r2 = P2 - P1
 *     torsion   atan2(|b1| b0 . (b1 x b2), (b0 x b1) . (b1 x b2)), b0 = P1 - P0, b1 = P2 - P1, b2 = P3 - P2
 *     position  one component of P0 (pbc: P0 minimum-imaged against the origin, PLUMED POSITION)
 *   terms on one CV each, d = s - at (wrapped into [-period/2, period/2) by remainder if period > 0):
 *     harmonic   0.5 kappa d^2                                   (PLUMED RESTRAINT)
 *     upper_wall kappa ((d + offset) / eps)^exp    if > 0         (UPPER_WALLS)
 *     lower_wall kappa (-(d - offset) / eps)^exp   if (d - offset) < 0   (LOWER_WALLS)
 *   kappa and at come from the runtime's host `globals` buffer (slots named in the config), exp / eps / offset are
 *   constants. Gradients: distance / angle analytic, torsion Blondel & Karplus (1996).
 * One thread, double arithmetic, forces accumulated per atom in double and written once as float: a call is bitwise
 * reproducible. All 3N force components are written (memset, then the CV atoms).
 *
 * Create JSON (§2.4): "molink_abi_module": 1, "n_atoms", "periodic", "globals" (names, buffer order),
 * "per_particle": [] (none), "config": flat numeric lists, one entry per CV / per term:
 *   cv_kind   0 distance, 1 angle, 2 torsion, 3 position x, 4 position y, 5 position z
 *   cv_atoms  4 per CV (unused slots -1);  cv_pbc  0 / 1
 *   term_cv, term_kind (0 harmonic, 1 upper_wall, 2 lower_wall), term_exp, term_eps, term_offset, term_period,
 *   term_kappa, term_at (indices into "globals")
 * Buffers: positions (read, device float[3N]), forces (write, device float[3N]), energy (write, device double[1]),
 * globals (read, host double[G]; required if G > 0), box (read, host double[9]; required if any cv_pbc = 1),
 * cv_values (write, device double[n_cv]; optional, not in the standard table). Others are ignored.
 * A failed create has no module: its reason is exported as molink_module_create_error() (NULL after a success).
 *
 * 0.2.0 (M2, decision K2 (a), user 2026-11-05 "走 a"): optional extras, all keys optional (0.1.0 configs unchanged):
 *   cv_kind 6 = xdiff: x of atom 1 minus x of atom 0 (no PBC; the eABF dummy pair lambda = x2 - x1);
 *   springs: spring_a, spring_b (CV indices), spring_kappa (global slot), spring_period:
 *     0.5 kappa wrap(s_a - s_b)^2 (eABF coupling);
 *   one table (path B bias): table_cv (1-3 CV indices), table_min, table_max, table_n (nodes per axis),
 *     table_periodic (one flag, as OpenMM), table_lo / table_hi (clamp limits of non-periodic axes). Its coefficients
 *     are the host's OpenMM SplineFitter coefficients (ost_spline_host.cpp) in the runtime's `tables` buffer
 *     (device double, read): 1D [y_0..y_{n-1}, y''_0..y''_{n-1}]; 2D 16 per cell, cell i + (nx-1) j, f = sum
 *     c[4a+b] t^a s^b; 3D 64 per cell, cell i + (nx-1)(j + (ny-1) k), f = sum c[a+4b+16k] t^a s^b r^k
 *     (experiments/2026-11-05_molink_m2_spline/RESULTS.md). Argument: periodic -> min + (s - min) mod (max - min);
 *     non-periodic -> clamp to [lo, hi] (zero table force outside), as PathBMetaD.
 *
 * 0.3.0 (M3, coordination first; user 2026-11-07 "可以试试"): cv_kind 7 = pair sum (contract §1.1, coordination and
 * contacts): s = sum_p w_p sw(r_p) over a fixed pair list, sw = 1 / (1 + (r^2/r0^2)^(nn/2)), optionally times the
 * quintic taper (1-t)^3 (1 + 3t + 6t^2), t = clamp((r^2 - start^2) / (end^2 - start^2), 0, 1), exactly 0 for
 * r >= end; pair vectors minimum-imaged with the box if cv_pbc. Its 4 cv_atoms slots are -1. Optional keys (absent:
 * no pair CV; 0.2.0 configs unchanged): pair_i, pair_j, pair_cv (CV index of kind 7), pair_w (one per pair; pairs
 * unique per CV, no self pairs); pcv_cv, pcv_r0, pcv_nn (even >= 2), pcv_cut_start, pcv_cut_end (0 = no cutoff)
 * (one per pair CV). Evaluation, all on the runtime's stream, no atomics, so a call is bitwise reproducible:
 *   pairValueKernel   one thread per pair (256 per block; each pair CV's range is padded with w = 0 dummy pairs to a
 *                     multiple of 256, so a block belongs to one CV): w d sw / d(x_j - x_i) into module-owned scratch,
 *                     w sw summed by a fixed shared-memory tree into one partial per block;
 *   pairReduceKernel  one block per pair CV: its block partials, fixed-order strided sums + fixed tree -> s;
 *   geomBiasKernel    as before; reads the pair CVs' s, writes their dE/ds;
 *   pairForceKernel   one warp per atom in a pair: lanes take its pairs strided (fixed), then a fixed shuffle tree;
 *                     -sum of dE/ds * +-grad, added to the forces geomBiasKernel wrote.
 * cv_kind 8 = ALPHARMSD / ANTIBETARMSD with TYPE=DRMSD (contract §1.3, backends/torch/secondary.py): sum over
 * 30-atom segments of the RATIONAL switch of the segment's DRMSD to an ideal reference; alpha chains the segment
 * (minimum-image steps if cv_pbc), antibeta translates the second strand (CA 6 / 21, always; optional strands cutoff).
 * Keys (one per SS CV): ss_cv, ss_alpha (1 alpha / 0 antibeta), ss_r0, ss_d0, ss_nn, ss_mm (integers 1 <= nn < mm),
 * ss_bond (drmsd pairs: reference distance > bond), ss_cut (0 = off), ss_ref (90 numbers, nm); per segment: ss_seg_cv,
 * ss_seg_atoms (30). ssKernel: one block per segment (fixed-order reduction), its s into the same partials array as
 * the pair blocks and ds/dX of its 30 atoms into gradient slots, gathered by pairForceKernel like the pairs.
 * The scratch and the static pair arrays are allocated once (cudaMalloc in the Context's CUDA context at the first
 * enqueue) and keep their addresses for the module's lifetime (what a later CUDA Graph capture would need).
 *
 * 0.4.0 (M3 R1, docs/design_molink_leg.md §3.1; user 2026-11-08 "可以" / "对的"): cv_kind 9 = PLUMED RMSD (contract
 * §1.2, docs/rmsd_path.md, backends/torch/rmsd.py MSDBlock with one frame): align / displace weights normalised to sum 1
 * (uniform if the sum <= DBL_EPSILON), reference centred with the align weights at create; the atoms made whole by
 * chaining in the given order (minimum-image steps, if msd_whole); centre c with the align weights; OPTIMAL: rotation R
 * from the lowest eigenvector of PLUMED's 4x4 quaternion matrix of rr01 = sum w'_i (x_i - c) (x) y_i, found by cyclic
 * Jacobi in double by one thread (Numerical Recipes rotations, at most 10 sweeps as the TorchForce leg's JACOBI_SWEEPS,
 * stops when the off-diagonal is exactly 0; from sweep 4 on an element negligible against both diagonal entries is set
 * to 0, as NR); SIMPLE: R = 1; MSD = sum w_i |x_i - c - R y_i|^2 computed directly (PLUMED's "safe" mode); value MSD
 * (msd_squared) or sqrt(MSD). Gradient of MSD: 2 w_k e_k - 2 w'_k sum_i w_i e_i (+ the rotation term if OPTIMAL and
 * w' != w: PLUMED's first-order perturbation of the lowest eigenvector, sum_{l=1..3} v_l (v_l^T dm q0) / (l0 - l_l),
 * as MSDBlock); w' = w: R held fixed (Hellmann-Feynman). Keys (one per RMSD CV): msd_cv (CV index of kind 9),
 * msd_optimal, msd_squared, msd_whole (needs cv_pbc 1), msd_n (atoms); concatenated per atom: msd_atoms, msd_align,
 * msd_displace; msd_ref (3 per atom, nm, not centred). msdKernel: one block per RMSD CV, 256 threads looping over the
 * atoms (block scan for the chaining, fixed-tree reductions), its value into the partials after the segments and
 * ds/dx of its atoms into gradient slots after the segments', gathered by pairForceKernel like the pairs.
 *
 * 0.4.1 (M3+ gyrate, user 2026-11-08 "gyrate 做" / "顺序接着做 gyrate"): msd_whole = 2 makes the atoms whole against
 * the first atom (x_0 + mic(x_i - x_0), the group rule of contract §1 used by gyrate, not chaining). PLUMED GYRATION
 * TYPE=RADIUS (contract §1.3) is then a kind-9 entry with reference 0, SIMPLE, not squared, align = displace = the
 * weights (1 or the masses): MSD = sum w~_i |x_i - c|^2 = Rg^2 (runtime/molink_force.py _gyrate_entries).
 *
 * 0.5.0 (A1 of docs/design_molink_leg.md §3.2, Atlas §3.1; user 2026-11-10 "我 觉得 不是不可以 我们往大做一做" / "同意"):
 * cv_kind 10 = hydration (contract §1.4, docs/cv_hydration.md): N = sum_i [1 - prod_j q_ij] over solvent atoms i and
 * solute atoms j, q = 1 - S = t^3 (10 - 15 t + 6 t^2), t = clamp((r^2 - r_on^2) / (r_off^2 - r_on^2), 0, 1), pair vectors
 * x_j - x_i minimum-imaged if cv_pbc. Every W x L pair on every call (no neighbour list, as the TorchForce leg). The
 * product is exact (no log / exp, no floor): dN/dr^2_ij = -(prod_{k != j} q_ik) dq_ij/dr^2, the exclusive product from a
 * warp prefix product times a suffix product (times the other 32-lane tiles' products), so a saturated solvent atom
 * (some q = 0) has an exactly zero gradient without 0/0. Keys (one per hydration CV): hyd_cv (CV index of kind 10),
 * hyd_r_on, hyd_r_off (nm, 0 <= r_on < r_off), hyd_nw, hyd_nl (atom counts, 1 <= nl <= 256); concatenated: hyd_solvent,
 * hyd_solute (disjoint within a CV). hydKernel: one warp per solvent atom, kHydPerWarp consecutive solvent atoms per
 * warp, kHydWarps warps per block, a block belongs to one CV; lane j of tile t = solute atom 32 t + j; per solvent atom
 * its gradient (fixed shuffle tree) into a gradient slot, per block its sum of (1 - prod) into the partials (warp
 * order) and its per-solute gradient sums (shared, warp order) into block partials; hydSoluteKernel: one warp per
 * solute atom sums its block partials (strided lanes, fixed shuffle tree) into the solute's gradient slot. No atomics:
 * bitwise reproducible. Differs from the TorchForce leg's exp(sum log max(q, 1e-30)) by < ~1e-19 per solvent atom.
 *
 * 0.6.0 (A2 of docs/design_molink_leg.md §3.2, = M1b; user 2026-11-10 "A2  工作量大 开始"): group points and COMBINE.
 *   Group points (contract §1): a point of distance / angle / torsion / position may be an atom group, its weighted
 *   centre sum_i w~_i X_i (w~ = weights normalised to sum 1: masses = COM, ones = CENTER), X_i = x_0 + mic(x_i - x_0)
 *   for i > 0 if the group is made whole (the group rule: unwrapped against its first atom), else x_i. Keys (optional):
 *   cv_grp (4 per CV, -1 = none; a slot holding a group index has cv_atoms -1), grp_n, grp_whole (one per group;
 *   whole needs every CV using the group to have cv_pbc 1), grp_atoms, grp_w (concatenated). groupKernel: one block per
 *   group, fixed-tree reductions, centre into scratch; geomBiasKernel treats group g as point kMaxUnique + g and writes
 *   the force on it (-dE/dP) to scratch; groupForceKernel: one warp per atom of any group, lanes over its (group,
 *   weight) entries in group order, fixed shuffle tree, w~ F_g added to the atom's force. At most kMaxGroups groups.
 *   cv_kind 11 = COMBINE (contract §1): s = sum_r c_r wrap(s_arg(r) - o_r)^n_r, wrap into [-P/2, P/2) if the argument's
 *   period P > 0; non-periodic; arguments are any CV of the module except kind 11 (no nesting, as cv.selection). Keys:
 *   comb_cv, comb_arg, comb_coef, comb_off, comb_pow, comb_period (one per row). geomBiasKernel evaluates kind 11 after
 *   all other CVs, and before the forces adds dE/ds_comb c n wrap(.)^(n-1) to dE/ds_arg (rows in order).
 *
 * 0.6.1 (performance, user 2026-11-10 "是的 做起来"; RTX 5090 nsys: hydKernel was 67 / 124 / 479 us for L = 25 / 64 /
 * 256, experiments/2026-11-10_molink_perf): hydKernel skips its second pass (prefix / suffix products and the gradient)
 * for a solvent atom with no pair inside (r_on, r_off) - every dq = 0, so its gradient is exactly 0 - and its minimum
 * image multiplies by the reciprocal box lengths instead of dividing (identical except at |d| ~ L / 2, beyond r_off).
 *
 * 0.7.0 (molink's neighbor list, its design step 4, molink/docs/NEIGHBOR_LIST_DESIGN.md; user 2026-11-10 "搞起来"):
 * a hydration CV with hyd_list 1 takes its pairs from the runtime's neighbor list named "hyd<CV index>" (create JSON
 * "neighbor_lists": groupA = its solvent atoms, groupB = its solute atoms, d_max >= r_off; buffers neighbor_pairs
 * int32[2C] (system order, A atom first) and neighbor_counts int32[2 * lists] (offset, count)). hydMaskKernel: one
 * thread per listed pair sets bit (solvent i, solute j) of a per-solvent-atom mask by atomicOr (order-independent, so
 * deterministic); hydKernel then evaluates q only for set bits and takes q = 1, dq = 0 for the others, and skips a
 * solvent atom with an empty mask. The list is a superset of every pair within the nonbonded cutoff (>= r_off), so a
 * pair not in it has q = 1 exactly in the all-pairs evaluation too: list mode gives the all-pairs numbers bit for bit
 * (same products, same order, same sums).
 *
 * 0.8.0 (A3 of docs/design_molink_leg.md §3.2 = R2 of §3.1; user 2026-11-11 "好了看 handoff 然后继续干"): cv_kind 12 =
 * PLUMED PATHMSD component (contract §1.2, docs/rmsd_path.md, backends/torch/cvset.py path rows): frames k = 1..F of a
 * path block, each an OPTIMAL squared MSD d_k (own align / displace weights, the block's atoms, chaining iff the block
 * is whole) evaluated by msdKernel as ordinary MSD entries placed after the RMSD entries (their partials after the
 * hydration blocks, so the sum CVs' partial ranges stay contiguous); then with p_k = e^{-lam (d_k -
 * d_min)} / sum_j e^{-lam (d_j - d_min)}: s = sum_k k p_k (ds/dd_k = -lam p_k (k - s)), z = -(1/lam) ln sum_k e^{-lam
 * (d_k - d_min)} + d_min (dz/dd_k = p_k). Keys (optional; absent: 0.7.0 configs unchanged): per path CV path_cv (CV
 * index of kind 12), path_blk (block), path_lambda (1/nm^2, > 0), path_z (0 = s, 1 = z); per block pblk_n (atoms),
 * pblk_nf (frames), pblk_whole (0 / 1 chaining; needs cv_pbc 1 on every path CV of the block); concatenated per block:
 * pblk_atoms (n), pblk_ref (F x n x 3, nm, frame-major, not centred), pblk_align, pblk_displace (F x n). The s and z CVs
 * of one block share its MSDs. pathKernel (one block per path CV, thread 0, frames in order) writes s / z into pair_s
 * and ds/dd_k into scratch; after geomBiasKernel, pathGradKernel (one thread per frame entry, path CVs in order) forms
 * dE/dd_k = sum over the block's path CVs of dE/ds ds/dd_k into pair_dEds[n_cv + frame entry], which pairForceKernel
 * gathers like any sum CV. The MSD entries' flags (optimal, squared, whole, rotation term) are now per entry (device
 * array msd_flag) instead of per CV. No atomics: bitwise reproducible.
 *
 * 0.8.1 (A4 of docs/design_molink_leg.md §3.2 = R3 of §3.1; user 2026-11-13 "A4 写代码"): ALPHARMSD / ANTIBETARMSD
 * with TYPE=OPTIMAL / SIMPLE (contract §1.3, backends/torch/secondary.py with rmsd.segment_msd): optional key ss_type
 * (one per SS CV: 0 drmsd, 1 optimal, 2 simple; absent = all drmsd, 0.8.0 configs unchanged). After the same segment
 * preparation, the segment's distance is the RMSD D = sqrt(MSD) to the ideal reference with uniform align = displace
 * weights 1/30 (PLUMED RMSD semantics): both centred with the mean, OPTIMAL rotation from the lowest eigenvector of
 * PLUMED's 4x4 quaternion matrix (jacobi4, as msdKernel), SIMPLE R = 1, MSD = (1/30) sum |x_i - c - R y_i|^2 computed
 * directly; w' = w, so R is held fixed (Hellmann-Feynman, as segment_msd). Same RATIONAL switch / strands cutoff as
 * DRMSD. The reference centred with the mean is uploaded after the drmsd reference distances (ss_xoff). ssRmsdKernel:
 * one 32-thread block per segment (thread 0 does the preparation, the 30-atom sums and the Jacobi, threads 0..29 the
 * gradients); a separate kernel so that ssKernel (DRMSD) keeps its 72 registers / no stack; each kernel skips the
 * other type's segments and is launched only if the module has such segments. No atomics.
 *
 * 0.8.2 (A6 of docs/design_molink_leg.md §3.2, docs/design_steinhardt.md; user 2026-11-13 "可以   施工前改文档。。。
 * 然后 开始准备开干", S1 = "b"): cv_kind 13 = Steinhardt q4 / q6 (contract §1.5): for centre i and neighbour j != i (by
 * atom index), r = x_j - x_i (minimum image if cv_pbc), sigma = the pair-CV switch with its required cutoff taper (§1.1),
 * q~_lm(i) = sum_j sigma Y_lm(r / |r|), Y_lm = N_lm P_l^(m)(z / r) ((x + iy) / r)^m (PLUMED SphericalHarmonic.cpp; host
 * tables st_poly), m = 0..l only (|q~_{-m}| = |q~_m|, |q~|^2 = |q~_0|^2 + 2 sum_{m>0} |q~_m|^2), n_i = sum_j sigma;
 * CV = sum_i |q~(i)| / sum_i n_i (0 if every centre is isolated). Keys (one per CV): st_cv, st_l (4 / 6), st_r0, st_nn
 * (even >= 2), st_start, st_end (0 <= start < end, nm), st_na, st_nb; concatenated st_centres, st_neigh. Kernels, all
 * fixed orders, no atomics: stCentreKernel (one warp per centre: q~, n, |q~| into scratch; pairs beyond the cutoff are
 * skipped, where sigma and its gradient are exactly 0), stSumKernel (one block per CV: the two sums, the value into
 * pair_s); after geomBiasKernel stForceKernel (one warp per atom that is a centre or a neighbour of any Steinhardt CV,
 * its entries in CV order) recomputes each pair's dE/dr from the stored per-centre q~ and adds the force once per atom
 * (an atom in several CVs / roles has one row: no write races).
 *
 * 0.8.3 (user 2026-11-13 "可以", answering "要我开始接邻居表吗？"): optional st_list (one per Steinhardt CV, 0 / 1):
 * the CV takes its pairs from the runtime's neighbor list named "st<CV index>" (groupA = the centres and groupB = the
 * neighbours if the two groups are disjoint; otherwise groupA = their union (centres first, then the other neighbours)
 * and groupB empty = every pair inside it; d_max >= cutoff). stMaskKernel: one thread per listed pair (p, q) sets bit
 * (centre of p, neighbour row of q) and (centre of q, neighbour row of p) where those exist (atomicOr: order- and
 * direction-independent), in a centre-major mask and a transposed neighbour-major one; stCentreKernel and the centre
 * entries of stForceKernel read the first, the neighbour entries the second, and skip unset bits (an all-zero 32-bit word
 * skips 32 rows / centres at once). Pairs within the
 * cutoff are always listed and pairs beyond it are skipped in either mode, with the same loops, lanes and sums: list
 * mode gives the all-pairs numbers bit for bit (as hydration 0.7.0). At most kStMaskWords mask words per module.
 * Both modes first test each pair in float (stNear: cutoff + 1e-3 nm); only pairs that pass take the exact double path,
 * so the per-pair FP64 minimum image no longer runs for the (many) pairs beyond the cutoff. Numbers unchanged.
 * 0.8.3 v5 (user 2026-11-13 "量清楚 然后（看看能不能修一修？"; ncu of v4: ~10 of 32 lanes active, local memory):
 * stCentreKernel / stForceKernel take kStCPW centres / kStRPW force rows per warp, gather the pairs that pass the mask
 * and the float prefilter into a per-warp ring in a fixed order and evaluate them 32 at a time with every lane busy;
 * each centre / row is the left-to-right sum of its pairs in gather order (no shuffle tree), so list == all pairs bit
 * for bit still, but the rounding differs from v4. Y_lm and the pair gradient are templated on l (4 / 6): no local
 * memory. Still all double.
 * Tuned on the RTX 5090 (<gpu-host-a> nsys, DHFR q6 over 2000 water oxygens, experiments/2026-11-13_steinhardt RESULTS): one
 * centre / force row per warp (kStCPW = kStRPW = 1) is fastest; batching several centres per warp loses warps (8 per
 * warp: 2x slower than v4's 1) and unrolling the gather (kStUnroll) gave nothing. The sums do not depend on these
 * constants (left-to-right in gather order).
 *
 * 0.8.4 (A6 step 2, docs/design_steinhardt.md §6; user 2026-11-14 S2 = (c), "开工"): local_q4 / local_q6 = cv_kind 13
 * with st_local = 1 and a second switch s' (st_lr0, st_lnn, st_lstart, st_lend; optional keys, absent = no LOCAL CV) on
 * the pairs of distinct centres: Q_loc = sum_{i!=j} s'_ij Re<q~(i), q~(j)> / sum_{i!=j} s'_ij |q~(i)| |q~(j)| (0 if the
 * denominator D is 0). stLocalKernel (one warp per centre, v6 gather / compaction): A_i = sum_j s'_ij q~(j),
 * B_i = sum_j s'_ij |q~(j)|; stSumKernel: N = sum_i Re<q~(i), A_i>, D = sum_i |q~(i)| B_i. Forces: through q~(i) with the
 * cotangent 2 (A_i - Q_loc B_i q~(i) / |q~(i)|) / D on the existing pair path (stPairGradT), and through s'_ij as new
 * force-row entries e = st_ctot + ci (LOCAL pairs of centre ci: 2 (Re<q~(i), q~(j)> - Q_loc |q~(i)| |q~(j)|) / D ds'/dr).
 * LOCAL pairs always all pairs (st_list applies to the q~ pairs only). q4 / q6 arithmetic unchanged.
 *
 * 0.8.5 (user 2026-11-14 "可以都做一做": the two open A6 items): (1) stForceKernel works pair by pair, one warp per
 * centre (v6 gather / compaction over its q~ rows and, for LOCAL CVs, its LOCAL partners after it): each pair's dE/dr is
 * evaluated once (up to 0.8.4 twice, in the centre's and in the partner's force row) and added to both atoms in 64-bit
 * fixed point (scale 2^32, as OpenMM) with integer atomics: order-free, so bit-for-bit reproducible and list == all pairs
 * still; stApplyKernel converts per atom and zeroes the accumulator. Forces differ from 0.8.4 by the fixed-point
 * rounding (<= 2^-33 kJ/mol/nm per term). (2) In list mode a LOCAL_Q CV also takes its LOCAL pairs from the list
 * "stl<CV index>" (groupA = the centres, groupB empty, d_max >= st_lend): a centre x centre mask (stLMaskKernel, both
 * orientations) read by stLocalKernel and the LOCAL pass of stForceKernel; pairs within the LOCAL cutoff are always
 * listed, so the numbers equal all pairs.
 *
 * 0.8.6 (user 2026-11-15 "A"): group points with grp_whole 1 are made whole by PLUMED's chaining (groupKernel block
 * scan), as the RMSD / PATHMSD entries (msd_whole 1) always were; the runtime now sends gyrate with msd_whole 1 too.
 * msd_whole 2 (against the first atom, 0.4.1-0.8.5 gyrate) is still accepted but no longer sent: it breaks a whole
 * molecule whose atoms lie more than half a box from the first atom (DHFR whole-protein gyrate / COM distances vs
 * PLUMED, experiments/2026-11-14_molink_group_timing/RESULTS.md).
 *
 * 0.8.7 (docs/design_pbmetad_molink.md, user decisions PM1-PM4 2026-11-18 "可以"): the PBMetaD combiner. Optional keys,
 * exclusive with table_*: pb_cv (one CV per family), pb_n (nodes, >= 3), pb_min, pb_max, pb_periodic (one flag per
 * family), pb_lo, pb_hi (clamp limits of non-periodic families), pb_kbt (one value, kJ/mol). The `tables` buffer holds
 * the families' 1D spline tables back to back (PM1: one runtime table), family q at pb_off[q] = sum_{r<q} 2 n_r as
 * [y_0..y_{n-1}, y''_0..y''_{n-1}] (the 1D layout above). geomBiasKernel: V_q = table_q(arg_q) (argument as the
 * single table: periodic wrap / non-periodic clamp with zero table force outside), B = min_q V_q (in family order),
 * E = sum_q exp((B - V_q)/kT), V = B - kT log(E/N), dE/ds_q = exp((B - V_q)/kT)/E * dV_q/ds_q (PLUMED PBMetaD.cpp
 * :1228-1252, the bmin-shifted sum of PathBPBMetaD's CustomCVForce). N <= kMaxCV (PM2).
 */
#include "molink/abi.h"

#include <cuda_runtime.h>
#include <math.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace {

const int kMaxCV = 64;
const int kMaxTerms = 128;
const int kMaxGlobals = 256;
const int kMaxUnique = 256;
const long kFormat = 1;

const int kMaxSprings = 8;
const int kMaxGroups = 128;           // group points per module (0.6.0)

struct GeomParams {                   // passed by value (CUDA >= 12.1 allows 32 KB of kernel parameters on sm_70+)
    int n_cv, n_terms, n_unique, use_box;
    int n_springs, table_dim, table_periodic;
    int spring_a[kMaxSprings], spring_b[kMaxSprings];
    double spring_kappa[kMaxSprings], spring_period[kMaxSprings];   // kappa: value (from globals at enqueue)
    int table_cv[3], table_n[3];
    double table_min[3], table_max[3], table_lo[3], table_hi[3];
    const double* table;                                            // device coefficients (bound per enqueue)
    int cv_kind[kMaxCV];
    int cv_pbc[kMaxCV];
    int cv_u[kMaxCV][4];              // index into unique[] per point, -1 unused
    int unique[kMaxUnique];           // system atom indices
    int term_cv[kMaxTerms], term_kind[kMaxTerms];
    double term_exp[kMaxTerms], term_eps[kMaxTerms], term_offset[kMaxTerms], term_period[kMaxTerms];
    double term_kappa[kMaxTerms], term_at[kMaxTerms];   // values (from globals at enqueue)
    double box[9];
    const double* pair_s;             // device, n_cv: s of the pair CVs (kind 7), written by pairReduceKernel
    double* pair_dEds;                // device, n_cv: dE/ds of the pair CVs, read by pairForceKernel
    // 0.6.0: group points (centres from groupKernel, forces for groupForceKernel) and COMBINE rows
    int n_grp, n_comb;
    const double* grp_x;              // device, 3 per group
    double* grp_f;                    // device, 3 per group: -dE/dP
    int comb_cv[kMaxTerms], comb_arg[kMaxTerms];
    double comb_coef[kMaxTerms], comb_off[kMaxTerms], comb_pow[kMaxTerms], comb_period[kMaxTerms];
    // 0.8.7: PBMetaD families (one 1D table each, packed in `table`), exclusive with table_dim > 0
    int n_pb;
    int pb_cv[kMaxCV], pb_n[kMaxCV], pb_periodic[kMaxCV], pb_off[kMaxCV];
    double pb_min[kMaxCV], pb_max[kMaxCV], pb_lo[kMaxCV], pb_hi[kMaxCV], pb_kbt;
};
static_assert(sizeof(GeomParams) <= 32764, "GeomParams is a kernel parameter: at most 32764 bytes (CUDA >= 12.1)");

struct GroupParams {                  // group points (0.6.0), passed by value to groupKernel / groupForceKernel
    int n_grp, n_rows;
    const int* first;                 // device, n_grp + 1
    const int* atoms;                 // device: system indices, group by group
    const double* w;                  // device: normalised weights
    const int* row_atom;              // device, n_rows: atoms of any group, ascending
    const int* row_start;             // device, n_rows + 1
    const int* ent_g;                 // device: group of each row entry (ascending within a row)
    const double* ent_w;              // device: that group's weight of the row atom
    double* x;                        // device scratch, 3 per group: centres
    const double* f;                  // device scratch, 3 per group: forces on the centres
    int whole[kMaxGroups];
    double box[9];
};

const int kMaxSSPairs = 435;          // 30 atoms: at most 30 * 29 / 2 drmsd pairs per segment

struct PairParams {                   // passed by value to the pair / secondary-structure kernels
    int n_pairs, n_rows, n_pcv, use_box;   // n_pcv: all sum CVs (kind 7 pair sums and kind 8 secondary structure)
    int n_seg, seg_part0, seg_slot0;  // segments; their partials start at pair_val[seg_part0], gradients at slot seg_slot0
    const int* pair_i;                // device, n_pairs (i < j)
    const int* pair_j;
    const int* pair_cv;               // module CV index
    const double* pair_w;
    const int* row_atom;              // device, n_rows: atoms that appear in a pair, ascending
    const int* row_start;             // device, n_rows + 1
    const int* ent_pair;              // device: gradient slot of each row entry (pair p, or seg_slot0 + 30 seg + k)
    const int* ent_sign;              // +1: the row atom is the pair's j (or a segment atom), -1: the pair's i
    const int* ent_cv;                // module CV index of each row entry
    const int* pcv_first;             // device, n_pcv + 1: sum CV k owns partials pair_val[first[k] .. first[k+1])
    const int* pcv_index;             // device, n_pcv: module CV index of sum CV k
    double* pair_val;                 // device scratch: n_pairs / kReduceThreads pair-block partials, then one per segment
    double* pair_grad;                // device scratch: 3 per gradient slot (pairs, then 30 per segment)
    const int* seg_atoms;             // device, 30 per segment (system indices, PLUMED backbone order)
    const int* seg_cv;                // device, per segment: module CV index (segments sorted by sum CV)
    const int* ss_pi;                 // device: drmsd pairs (segment-local i < j) of every SS CV, concatenated
    const int* ss_pj;
    const double* ss_ref;             //   their reference distances (nm)
    const int* ap_start;              // device: per SS CV 31 offsets into ap_pair / ap_sign (pairs of each local atom)
    const int* ap_pair;
    const int* ap_sign;               //   +1: the atom is the pair's i (d = X_i - X_j), -1: its j
    double* pair_s;                   // device scratch, n_cv
    const double* pair_dEds;          // device scratch, n_cv
    int cv_pbc[kMaxCV], cv_cut[kMaxCV], cv_m[kMaxCV];
    double cv_r02[kMaxCV], cv_start2[kMaxCV], cv_end2[kMaxCV];
    int ss_alpha[kMaxCV], ss_np[kMaxCV], ss_poff[kMaxCV], ss_apoff[kMaxCV], ss_nn[kMaxCV], ss_mm[kMaxCV];
    int ss_type[kMaxCV], ss_xoff[kMaxCV];   // 0.8.1: 0 drmsd, 1 optimal, 2 simple; centred reference at ss_ref[xoff]
    int ss_any_drmsd, ss_any_rmsd;          // 0.8.1: which segment kernels to launch
    double ss_r0[kMaxCV], ss_d0[kMaxCV], ss_cut2[kMaxCV];
    // MSD entries (kind 9 RMSD / gyrate CVs, 0.4.0; then the frames of the path blocks, 0.8.0): partials start at
    // pair_val[msd_part0], gradient slots at msd_slot0 (one per atom of every entry)
    int n_msd, msd_part0, msd_slot0;
    const int* msd_cv;                // device, n_msd: module CV index of entry k (-1 for a path frame)
    const int* msd_first;             // device, n_msd + 1: atoms of entry k = msd_atoms[first[k] .. first[k+1])
    const int* msd_atoms;             // device: system indices, chaining order
    const int* msd_flag;              // device, 4 per entry: optimal, squared, whole (0 / 1 / 2), rotation term
    const double* msd_ref;            // device: 3 per atom, centred with the align weights (nm)
    const double* msd_wa;             // device: normalised align weights
    const double* msd_wd;             // device: normalised displace weights
    double* msd_X;                    // device scratch: 3 per atom (the atoms made whole)
    // PATHMSD CVs (kind 12, 0.8.0), path CV r: its block's frames are MSD entries path_e0[r] .. + path_nf[r]
    int n_path, n_fent, fent0;        // path CVs; frame entries (all blocks), the first of them (= RMSD entries)
    int fent_part0;                   // partials of the frame entries: pair_val[fent_part0 + (k - fent0)], after the
                                      // hydration blocks, so the sum CVs' partial ranges stay contiguous
    int path_cv[kMaxCV], path_e0[kMaxCV], path_nf[kMaxCV], path_z[kMaxCV], path_coff[kMaxCV];
    double path_lam[kMaxCV];
    double* path_coef;                // device scratch: ds/dd_k of path CV r at path_coff[r] + k
    double* path_dEdd;                // device scratch, n_fent (= pair_dEds + n_cv): dE/dd of each frame entry
    // Steinhardt q4 / q6 CVs (kind 13, 0.8.2), indexed by k = 0..n_st-1
    int n_st, st_ctot, st_ntot;
    int st_cv[kMaxCV], st_l[kMaxCV], st_half[kMaxCV], st_cfirst[kMaxCV + 1], st_nfirst[kMaxCV + 1];
    double st_r02[kMaxCV], st_start2[kMaxCV], st_iw2[kMaxCV], st_end2[kMaxCV];
    double st_poly[2][7][7];          // [l == 6][m][k]: N_lm-scaled d^m P_l / du^m in the power basis
    const int* st_centres;            // device, st_ctot: system indices, CV by CV
    const int* st_neigh;              // device, st_ntot
    const int* st_ck;                 // device, st_ctot: CV k of each centre
    const int* st_nk;                 // device, st_ntot: CV k of each neighbour row
    double* st_q;                     // device scratch, kStStride per centre: Re q~_m, Im q~_m (m = 0..6), n, |q~|
    double* st_sum;                   // device scratch, 2 per CV: sum n, Q
    int st_nrows;                     // force rows: atoms that are a centre or a neighbour of any Steinhardt CV
    const int* st_row_atom;           // device, st_nrows (ascending)
    const int* st_row_start;          // device, st_nrows + 1 (row entries: used by the force kernel up to 0.8.4)
    const int* st_ent;                // device: >= 0 centre index, < 0 -(neighbour row + 1); unused since 0.8.5
    // 0.8.3: neighbor-list mode per Steinhardt CV
    int st_list[kMaxCV];              // index of the CV's neighbor list, -1 = all pairs
    int st_W[kMaxCV];                 // mask words per centre = ceil(n_b / 32)
    long long st_mbase[kMaxCV];       // first mask word of the CV
    int st_mapoff[kMaxCV];            // offset of the CV's maps in st_map
    const int* st_map;                // device: per list-mode CV, n_atoms centre-local indices then n_atoms neighbour rows (-1)
    unsigned* st_mask;                // device scratch: per centre of a list-mode CV, st_W words
    float st_pre2[kMaxCV];            // float prefilter: (cutoff + kStPreMargin)^2
    // 0.8.4: local_q4 / local_q6 (docs/design_steinhardt.md §6, user decision S2 = (c)): per Steinhardt CV
    int st_local[kMaxCV];             // 1 = LOCAL_Q CV
    int st_lhalf[kMaxCV];
    double st_lr02[kMaxCV], st_lstart2[kMaxCV], st_liw2[kMaxCV], st_lend2[kMaxCV];
    float st_lpre2[kMaxCV];           // float prefilter of the LOCAL pairs
    int n_st_local;                   // LOCAL_Q CVs in the module
    double* st_lq;                    // device scratch, kStStride per centre: Re A_m, Im A_m (m = 0..6), B (LOCAL CVs)
    // 0.8.5: LOCAL pairs on a neighbor list ("stl<CV>"); fixed-point force accumulation
    int st_llist[kMaxCV];             // index of the CV's LOCAL list, -1 = all pairs
    int st_lW[kMaxCV];                // LOCAL mask words per centre = ceil(n_a / 32)
    long long st_lmbase[kMaxCV];      // first LOCAL mask word of the CV
    long long* st_facc;               // device scratch, 3 per atom: forces in fixed point (2^32), zero between uses
    float fbox[9], finv[3];           // the box in float and its reciprocal diagonal (set per enqueue)
    // hydration CVs (kind 10, 0.5.0), indexed by k = 0..n_hyd-1: value partials pair_val[hyd_part0 + block], gradient
    // slots hyd_slot0 + (solvent atoms of every CV, then solute atoms of every CV)
    int n_hyd, hyd_part0, hyd_slot0, hyd_wtot, hyd_ltot, hyd_nblk;
    const int* hyd_solvent;           // device, hyd_wtot: system indices, CV by CV
    const int* hyd_solute;            // device, hyd_ltot
    const int* hyd_blk_k;             // device, hyd_nblk: hydration CV of each block
    const int* hyd_row_k;             // device, hyd_ltot: hydration CV of each solute atom
    double* hyd_gpart;                // device scratch: per block of CV k, 3 per solute atom of k (at hyd_gbase[k])
    int hyd_cv[kMaxCV], hyd_gbase[kMaxCV];
    int hyd_wfirst[kMaxCV + 1], hyd_lfirst[kMaxCV + 1], hyd_bfirst[kMaxCV + 1];
    double hyd_on2[kMaxCV], hyd_iw[kMaxCV];   // r_on^2, 1 / (r_off^2 - r_on^2)
    double box[9];
    double inv_box[3];                // 1 / box[0], 1 / box[4], 1 / box[8] (0.6.1: hydration's minimum image)
    // 0.7.0: hydration on molink's neighbor list
    int n_atoms;
    int hyd_list[kMaxCV];             // per hydration CV k: index of its neighbor list, -1 = all pairs
    int hyd_amap_off[kMaxCV];         // per list-mode CV k: offset of its atom maps in hyd_amap
    const int* hyd_amap;              // device: per list-mode CV, n_atoms solvent-local indices then n_atoms solute-local (-1)
    unsigned* hyd_mask;               // device scratch: kHydMaxTiles words per solvent atom (all hydration CVs)
    const int* nb_pairs;              // bound per enqueue: neighbor_pairs
    const int* nb_counts;             //                    neighbor_counts
    long long nb_capacity;            // pairs that fit in neighbor_pairs
};

__device__ inline void cross3(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

__device__ inline void mic(double* d, const double* box) {   // rows a, b, c of the reduced box
    double k = floor(d[2] / box[8] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[6 + i] * k;
    k = floor(d[1] / box[4] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[3 + i] * k;
    k = floor(d[0] / box[0] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[i] * k;
}

// b - a (minimum-imaged if pbc)
__device__ inline void vec(const double x[][3], int a, int b, bool pbc, const double* box, double* out) {
    for (int i = 0; i < 3; i++) out[i] = x[b][i] - x[a][i];
    if (pbc) mic(out, box);
}

const int kReduceThreads = 256;

__global__ void pairValueKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double part[kReduceThreads];
    const int p = blockIdx.x * kReduceThreads + threadIdx.x;   // n_pairs is a multiple of kReduceThreads (padding)
    const int i = q.pair_i[p], j = q.pair_j[p], c = q.pair_cv[p];
    double v[3];
    for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
    if (q.cv_pbc[c]) mic(v, q.box);
    const double r2 = dot3(v, v), r02 = q.cv_r02[c];
    const int m = q.cv_m[c];
    double f = 0.0, dfdr2 = 0.0;
    if (!(q.cv_cut[c] && r2 >= q.cv_end2[c])) {
        const double x = r2 / r02;
        double xm1 = 1.0;                                   // x^(m-1), exact integer power
        for (int k = 1; k < m; k++) xm1 *= x;
        const double xm = xm1 * x, den = 1.0 + xm;
        const double sw = 1.0 / den;
        const double dsw = -m * xm1 / r02 / (den * den);   // d sw / d r2, finite at r2 = 0
        f = sw;
        dfdr2 = dsw;
        if (q.cv_cut[c]) {
            const double w2 = q.cv_end2[c] - q.cv_start2[c];
            const double t = r2 <= q.cv_start2[c] ? 0.0 : (r2 - q.cv_start2[c]) / w2;
            const double om = 1.0 - t;
            const double taper = om * om * om * (1.0 + 3.0 * t + 6.0 * t * t);
            const double dtaper = r2 <= q.cv_start2[c] ? 0.0 : -30.0 * t * t * om * om / w2;   // d taper / d r2
            f = sw * taper;
            dfdr2 = dsw * taper + sw * dtaper;
        }
    }
    const double w = q.pair_w[p];
    for (int k = 0; k < 3; k++) q.pair_grad[3 * p + k] = w * dfdr2 * 2.0 * v[k];   // d(w f) / d x_j
    const int t = threadIdx.x;
    part[t] = w * f;
    __syncthreads();
    for (int h = kReduceThreads / 2; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    if (t == 0) q.pair_val[blockIdx.x] = part[0];
}

__global__ void pairReduceKernel(const PairParams q) {
    __shared__ double part[kReduceThreads];
    const int k = blockIdx.x, t = threadIdx.x;
    const int a = q.pcv_first[k], b = q.pcv_first[k + 1];
    double acc = 0.0;
    for (int p = a + t; p < b; p += kReduceThreads) acc += q.pair_val[p];   // block partials of this CV
    part[t] = acc;
    __syncthreads();
    for (int h = kReduceThreads / 2; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    if (t == 0) q.pair_s[q.pcv_index[k]] = part[0];
}

__device__ inline double ipow(double x, int n) {
    double r = 1.0;
    for (int k = 0; k < n; k++) r *= x;
    return r;
}

__device__ void jacobi4(double a[4][4], double w[4], double v[4][4]);
__device__ void rotation_q(const double* q, double* R, double dR[4][9]);

// PLUMED RATIONAL switch of the segment distance D (as in the DRMSD branch of ssKernel): sw and d sw / d q.
__device__ inline void ssSwitch(const PairParams& q, int c, double D, double& sw, double& dsdq) {
    const double qq = (D - q.ss_d0[c]) / q.ss_r0[c], x1 = qq - 1.0;
    const double n = q.ss_nn[c], m = q.ss_mm[c];
    if (fabs(x1) < 1e-6) {
        const double pre_d = 0.5 * n * (n - m) / m;
        const double pre_dd = (n * (m * m - 3.0 * m * (n - 1.0) + n * (-3.0 + 2.0 * n))) / (6.0 * m);
        sw = n / m + x1 * (pre_d + 0.5 * x1 * pre_dd);
        dsdq = pre_d + x1 * pre_dd;
    } else {
        const double qn = ipow(qq, q.ss_nn[c]), qm = ipow(qq, q.ss_mm[c]);
        const double qn1 = ipow(qq, q.ss_nn[c] - 1), qm1 = ipow(qq, q.ss_mm[c] - 1);
        const double den = 1.0 - qm;
        sw = (1.0 - qn) / den;
        dsdq = (-n * qn1 * den + m * qm1 * (1.0 - qn)) / (den * den);
    }
}

// 0.8.1: TYPE=OPTIMAL / SIMPLE for segment g of SS CV c on the prepared coordinates X (shared, written by thread 0).
// Thread 0: centre c = mean X, rr01 = (1/30) sum (X_i - c) (x) y_i, R (Jacobi; SIMPLE: 1), MSD and S = (1/30) sum e_i,
// e_i = X_i - c - R y_i; D = sqrt(MSD); switch. Threads 0..29: ds/dX_k = sw'(q) / r0 / (2 D) (2/30) (e_k - S).
__device__ void ssRmsdTail(const PairParams& q, int g, int c, int t, const double (*X)[3]) {
    __shared__ double cen[3], R[9], fac;
    const double* Y = q.ss_ref + q.ss_xoff[c];
    const double w = 1.0 / 30.0;
    if (t == 0) {
        for (int k = 0; k < 3; k++) {
            double a = 0.0;
            for (int i = 0; i < 30; i++) a += X[i][k];
            cen[k] = a * w;
        }
        if (q.ss_type[c] == 1) {
            double r[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, m[4][4], wv[4], V[4][4];
            for (int i = 0; i < 30; i++)
                for (int a = 0; a < 3; a++) {
                    const double xa = w * (X[i][a] - cen[a]);
                    for (int b = 0; b < 3; b++) r[3 * a + b] += xa * Y[3 * i + b];
                }
            m[0][0] = 2.0 * (-r[0] - r[4] - r[8]);
            m[1][1] = 2.0 * (-r[0] + r[4] + r[8]);
            m[2][2] = 2.0 * (r[0] - r[4] + r[8]);
            m[3][3] = 2.0 * (r[0] + r[4] - r[8]);
            m[0][1] = m[1][0] = 2.0 * (-r[5] + r[7]);
            m[0][2] = m[2][0] = 2.0 * (r[2] - r[6]);
            m[0][3] = m[3][0] = 2.0 * (-r[1] + r[3]);
            m[1][2] = m[2][1] = 2.0 * (-r[1] - r[3]);
            m[1][3] = m[3][1] = 2.0 * (-r[2] - r[6]);
            m[2][3] = m[3][2] = 2.0 * (-r[5] - r[7]);
            jacobi4(m, wv, V);
            const double q0[4] = {V[0][0], V[1][0], V[2][0], V[3][0]};
            double Rl[9];
            rotation_q(q0, Rl, nullptr);
            for (int v = 0; v < 9; v++) R[v] = Rl[v];
        } else {
            for (int v = 0; v < 9; v++) R[v] = (v % 4 == 0) ? 1.0 : 0.0;
        }
        double msd = 0.0, S[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 30; i++) {
            double e[3];
            for (int a = 0; a < 3; a++)
                e[a] = X[i][a] - cen[a] - (R[3 * a] * Y[3 * i] + R[3 * a + 1] * Y[3 * i + 1] + R[3 * a + 2] * Y[3 * i + 2]);
            msd += w * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            for (int a = 0; a < 3; a++) S[a] += w * e[a];
        }
        const double D = msd > 0.0 ? sqrt(msd) : 0.0;
        double sw, dsdq;
        ssSwitch(q, c, D, sw, dsdq);
        q.pair_val[q.seg_part0 + g] = sw;
        fac = D > 0.0 ? dsdq / q.ss_r0[c] / (2.0 * D) : 0.0;   // ds/dMSD
        for (int a = 0; a < 3; a++) cen[a] += S[a];             // c + S: then ds/dX_k = fac 2 w (X_k - (c + S) - R y_k)
    }
    __syncthreads();
    if (t < 30) {
        const size_t slot = static_cast<size_t>(q.seg_slot0) + 30 * static_cast<size_t>(g) + t;
        for (int a = 0; a < 3; a++) {
            const double e = X[t][a] - cen[a] - (R[3 * a] * Y[3 * t] + R[3 * a + 1] * Y[3 * t + 1] + R[3 * a + 2] * Y[3 * t + 2]);
            q.pair_grad[3 * slot + a] = fac * 2.0 * w * e;
        }
    }
}

// Segment preparation (thread 0; contract §1.3): ALPHARMSD chains the 30 atoms (minimum-image steps if pbc),
// ANTIBETARMSD translates the second strand by x6 + dca - x21 (dca minimum-imaged if pbc). Returns true if a strands
// cutoff is set and |dca| >= cutoff (the segment then contributes exactly 0).
__device__ bool ssPrepare(const PairParams& q, int c, const int* A, const float* __restrict__ pos, double (*X)[3]) {
    bool zero = false;
    if (q.ss_alpha[c]) {
        double prev[3];
        for (int k = 0; k < 3; k++) X[0][k] = prev[k] = (double) pos[3 * A[0] + k];
        for (int a = 1; a < 30; a++) {
            double raw[3], d[3];
            for (int k = 0; k < 3; k++) {
                raw[k] = (double) pos[3 * A[a] + k];
                d[k] = raw[k] - prev[k];
            }
            if (q.cv_pbc[c]) mic(d, q.box);
            for (int k = 0; k < 3; k++) {
                X[a][k] = X[a - 1][k] + d[k];
                prev[k] = raw[k];
            }
        }
    } else {
        for (int a = 0; a < 30; a++)
            for (int k = 0; k < 3; k++) X[a][k] = (double) pos[3 * A[a] + k];
        double dca[3];
        for (int k = 0; k < 3; k++) dca[k] = X[21][k] - X[6][k];
        if (q.cv_pbc[c]) mic(dca, q.box);
        double sh[3];
        for (int k = 0; k < 3; k++) sh[k] = X[6][k] + dca[k] - X[21][k];
        for (int a = 15; a < 30; a++)
            for (int k = 0; k < 3; k++) X[a][k] += sh[k];
        zero = q.ss_cut2[c] > 0.0 && !(dot3(dca, dca) < q.ss_cut2[c]);
    }
    return zero;
}

__device__ void ssZero(const PairParams& q, int g, int t) {
    if (t == 0) q.pair_val[q.seg_part0 + g] = 0.0;
    if (t < 30) {
        const size_t slot = static_cast<size_t>(q.seg_slot0) + 30 * static_cast<size_t>(g) + t;
        for (int k = 0; k < 3; k++) q.pair_grad[3 * slot + k] = 0.0;
    }
}

// 0.8.1: one block per OPTIMAL / SIMPLE segment (a separate kernel so that the DRMSD kernel keeps its registers).
__global__ void ssRmsdKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double X[30][3];
    __shared__ int zero;
    const int g = blockIdx.x, t = threadIdx.x, c = q.seg_cv[g];
    if (q.ss_type[c] == 0) return;
    if (t == 0) zero = ssPrepare(q, c, q.seg_atoms + 30 * g, pos, X) ? 1 : 0;
    __syncthreads();
    if (zero) {
        ssZero(q, g, t);
        return;
    }
    ssRmsdTail(q, g, c, t, X);
}

// One block per ALPHARMSD / ANTIBETARMSD segment, DRMSD (contract §1.3, backends/torch/secondary.py): segment
// preparation (alpha: chaining with minimum-image steps if pbc; antibeta: second strand translated by
// x6 + dca - x21, dca = x21 - x6 minimum-imaged if pbc), D = sqrt(mean_p (r_p - ref_p)^2), RATIONAL switch
// s = (1 - q^nn) / (1 - q^mm), q = (D - d0) / r0 (PLUMED's second-order series for |q - 1| < 1e-6), zero if a
// strands cutoff is set and |dca| >= cutoff. Writes s into pair_val[seg_part0 + g] and ds/dX_k (k = 0..29) into
// gradient slots seg_slot0 + 30 g + k. Raw deltas inside the prepared segment (no per-pair image), as PLUMED.
__global__ void ssKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double X[30][3];
    __shared__ double rr[kMaxSSPairs];
    __shared__ double part[128];
    __shared__ double coef;
    const int g = blockIdx.x, t = threadIdx.x, c = q.seg_cv[g];
    const int* A = q.seg_atoms + 30 * g;
    if (q.ss_type[c] != 0) return;        // OPTIMAL / SIMPLE segments: ssRmsdKernel (0.8.1)
    if (t == 0) coef = ssPrepare(q, c, A, pos, X) ? 1.0 : 0.0;   // flag until the reduction is done
    __syncthreads();
    if (coef != 0.0) {                    // beyond the strands cutoff: value and gradient are exactly 0 (PLUMED skips
        ssZero(q, g, t);                  // these segments too); the whole block leaves together
        return;
    }
    const int np = q.ss_np[c], off = q.ss_poff[c];
    double acc = 0.0;
    for (int p = t; p < np; p += 128) {
        const int i = q.ss_pi[off + p], j = q.ss_pj[off + p];
        double d[3];
        for (int k = 0; k < 3; k++) d[k] = X[i][k] - X[j][k];
        const double r = sqrt(dot3(d, d));
        rr[p] = r;
        const double e = r - q.ss_ref[off + p];
        acc += e * e;
    }
    part[t] = acc;
    __syncthreads();
    for (int h = 64; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    if (t == 0) {
        const bool zero = coef != 0.0;
        const double D = sqrt(part[0] / np);
        double sw, dsdq;
        ssSwitch(q, c, D, sw, dsdq);
        if (zero) sw = dsdq = 0.0;
        q.pair_val[q.seg_part0 + g] = sw;
        coef = D > 0.0 ? dsdq / q.ss_r0[c] / (np * D) : 0.0;   // ds/dD dD/dr_p = coef (r_p - ref_p)
    }
    __syncthreads();
    if (t < 30) {
        const int a0 = q.ap_start[q.ss_apoff[c] + t], a1 = q.ap_start[q.ss_apoff[c] + t + 1];
        double gr[3] = {0.0, 0.0, 0.0};
        for (int e = a0; e < a1; e++) {
            const int p = q.ap_pair[e];
            const double r = rr[p];
            if (!(r > 0.0)) continue;
            const int i = q.ss_pi[off + p], j = q.ss_pj[off + p];
            const double f = q.ap_sign[e] * (r - q.ss_ref[off + p]) / r;
            for (int k = 0; k < 3; k++) gr[k] += f * (X[i][k] - X[j][k]);
        }
        const size_t slot = static_cast<size_t>(q.seg_slot0) + 30 * static_cast<size_t>(g) + t;
        for (int k = 0; k < 3; k++) q.pair_grad[3 * slot + k] = coef * gr[k];
    }
}

const int kJacobiSweeps = 10;         // = backends/torch/rmsd.py JACOBI_SWEEPS (an upper bound here)

// Symmetric 4x4 eigen-decomposition by cyclic Jacobi rotations (Numerical Recipes convention, the rotation of
// backends/torch/rmsd.py jacobi_eigh4 applied to rows / columns p, q only). Returns eigenvalues ascending in w and the
// eigenvectors as the columns of v. Deterministic: fixed pair order; data-dependent early stop (no host sync).
__device__ void jacobi4(double a[4][4], double w[4], double v[4][4]) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) v[i][j] = i == j ? 1.0 : 0.0;
    const int P[6] = {0, 0, 0, 1, 1, 2}, Q[6] = {1, 2, 3, 2, 3, 3};
    for (int sweep = 0; sweep < kJacobiSweeps; sweep++) {
        double off = 0.0;
        for (int r = 0; r < 6; r++) off += fabs(a[P[r]][Q[r]]);
        if (off == 0.0) break;
        for (int r = 0; r < 6; r++) {
            const int p = P[r], q = Q[r];
            const double apq = a[p][q];
            if (apq == 0.0) continue;
            const double g = 100.0 * fabs(apq);
            if (sweep > 3 && fabs(a[p][p]) + g == fabs(a[p][p]) && fabs(a[q][q]) + g == fabs(a[q][q])) {
                a[p][q] = a[q][p] = 0.0;
                continue;
            }
            const double app = a[p][p], aqq = a[q][q];
            const double theta = (aqq - app) / (2.0 * apq);
            const double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
            const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
            for (int k = 0; k < 4; k++) {
                if (k == p || k == q) continue;
                const double akp = a[k][p], akq = a[k][q];
                a[k][p] = a[p][k] = c * akp - s * akq;
                a[k][q] = a[q][k] = s * akp + c * akq;
            }
            a[p][p] = c * c * app - 2.0 * c * s * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * c * s * apq + c * c * aqq;
            a[p][q] = a[q][p] = 0.0;
            for (int k = 0; k < 4; k++) {
                const double vkp = v[k][p], vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    int ord[4] = {0, 1, 2, 3};
    for (int i = 1; i < 4; i++)                       // insertion sort by eigenvalue (stable)
        for (int j = i; j > 0 && a[ord[j]][ord[j]] < a[ord[j - 1]][ord[j - 1]]; j--) {
            const int tmp = ord[j];
            ord[j] = ord[j - 1];
            ord[j - 1] = tmp;
        }
    double vv[4][4];
    for (int i = 0; i < 4; i++) {
        w[i] = a[ord[i]][ord[i]];
        for (int k = 0; k < 4; k++) vv[k][i] = v[k][ord[i]];
    }
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++) v[k][i] = vv[k][i];
}

// PLUMED's rotation (brings the reference onto the positions) from the quaternion q (rmsd.py rotation_from_q), and its
// derivatives dR/dq_k (row-major 3x3 each).
__device__ void rotation_q(const double* q, double* R, double dR[4][9]) {
    const double q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    R[0] = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3; R[1] = 2.0 * (q0 * q3 + q1 * q2);  R[2] = 2.0 * (-q0 * q2 + q1 * q3);
    R[3] = 2.0 * (-q0 * q3 + q1 * q2); R[4] = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;  R[5] = 2.0 * (q0 * q1 + q2 * q3);
    R[6] = 2.0 * (q0 * q2 + q1 * q3);  R[7] = 2.0 * (-q0 * q1 + q2 * q3); R[8] = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
    if (dR == nullptr) return;
    const double d0[9] = {q0, q3, -q2, -q3, q0, q1, q2, -q1, q0};
    const double d1[9] = {q1, q2, q3, q2, -q1, q0, q3, -q0, -q1};
    const double d2[9] = {-q2, q1, -q0, q1, q2, q3, q0, q3, -q2};
    const double d3[9] = {-q3, q0, q1, -q0, -q3, q2, q1, q2, q3};
    for (int i = 0; i < 9; i++) {
        dR[0][i] = 2.0 * d0[i];
        dR[1][i] = 2.0 * d1[i];
        dR[2][i] = 2.0 * d2[i];
        dR[3][i] = 2.0 * d3[i];
    }
}

const int kMsdThreads = 256;
const int kMsdRed = 13;               // reduced quantities per pass (at most): MSD, sum w e (3), sum w e y^T (9)

__device__ inline void block_reduce(double red[][kMsdThreads], int nv, int t) {   // fixed tree, result in red[v][0]
    for (int h = kMsdThreads / 2; h > 0; h >>= 1) {
        if (t < h)
            for (int v = 0; v < nv; v++) red[v][t] += red[v][t + h];
        __syncthreads();
    }
}

// One block per MSD entry (kind 9 RMSD / gyrate CV, or a path frame; contract §1.2; see the 0.4.0 / 0.8.0 headers).
// Writes s into pair_val[msd_part0 + k] (a path frame: pair_val[fent_part0 + k - fent0]) and ds/dx of its atoms into
// gradient slots msd_slot0 + first[k] + i.
__global__ void msdKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double red[kMsdRed][kMsdThreads];
    __shared__ double carry[3], cen[3], R[9], Grr[9], Se[3], dsd;
    const int k = blockIdx.x, t = threadIdx.x;
    const int f_opt = q.msd_flag[4 * k], f_sq = q.msd_flag[4 * k + 1], f_whole = q.msd_flag[4 * k + 2];
    const int f_rot = q.msd_flag[4 * k + 3];
    const int a0 = q.msd_first[k], n = q.msd_first[k + 1] - a0;
    const int* A = q.msd_atoms + a0;
    const double* Y = q.msd_ref + 3 * a0;
    const double* wa = q.msd_wa + a0;
    const double* wd = q.msd_wd + a0;
    double* X = q.msd_X + 3 * static_cast<size_t>(a0);
    // positions, made whole by chaining (PLUMED makeWhole): X_i = X_0 + sum_{j <= i} mic(x_j - x_{j-1}) by a block scan
    if (f_whole == 2) {                               // against the first atom: X_i = x_0 + mic(x_i - x_0) (gyrate)
        for (int i = t; i < n; i += kMsdThreads) {
            double d[3];
            for (int x = 0; x < 3; x++) d[x] = (double) pos[3 * A[i] + x] - (double) pos[3 * A[0] + x];
            if (i > 0) mic(d, q.box);
            for (int x = 0; x < 3; x++) X[3 * i + x] = (double) pos[3 * A[0] + x] + d[x];
        }
        __syncthreads();
    } else if (f_whole) {
        if (t < 3) carry[t] = 0.0;
        __syncthreads();
        for (int base = 0; base < n; base += kMsdThreads) {
            const int i = base + t;
            double d[3] = {0.0, 0.0, 0.0};
            if (i < n) {
                for (int x = 0; x < 3; x++)
                    d[x] = i == 0 ? (double) pos[3 * A[0] + x] : (double) pos[3 * A[i] + x] - (double) pos[3 * A[i - 1] + x];
                if (i > 0) mic(d, q.box);
            }
            for (int x = 0; x < 3; x++) red[x][t] = d[x];
            __syncthreads();
            for (int off = 1; off < kMsdThreads; off <<= 1) {     // Hillis-Steele inclusive scan, fixed order
                double v[3] = {0.0, 0.0, 0.0};
                if (t >= off)
                    for (int x = 0; x < 3; x++) v[x] = red[x][t - off];
                __syncthreads();
                for (int x = 0; x < 3; x++) red[x][t] += v[x];
                __syncthreads();
            }
            if (i < n)
                for (int x = 0; x < 3; x++) X[3 * i + x] = carry[x] + red[x][t];
            __syncthreads();
            if (t < 3) carry[t] += red[t][kMsdThreads - 1];
            __syncthreads();
        }
    } else {
        for (int i = t; i < n; i += kMsdThreads)
            for (int x = 0; x < 3; x++) X[3 * i + x] = (double) pos[3 * A[i] + x];
        __syncthreads();
    }
    // centre with the align weights
    {
        double acc[3] = {0.0, 0.0, 0.0};
        for (int i = t; i < n; i += kMsdThreads)
            for (int x = 0; x < 3; x++) acc[x] += wa[i] * X[3 * i + x];
        for (int x = 0; x < 3; x++) red[x][t] = acc[x];
        __syncthreads();
        block_reduce(red, 3, t);
        if (t < 3) cen[t] = red[t][0];
        __syncthreads();
    }
    // rotation
    double wv[4], V[4][4];                                // thread 0 only (eigenpairs for the rotation term)
    if (f_opt) {
        double acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = t; i < n; i += kMsdThreads)
            for (int a = 0; a < 3; a++) {
                const double xa = wa[i] * (X[3 * i + a] - cen[a]);
                for (int b = 0; b < 3; b++) acc[3 * a + b] += xa * Y[3 * i + b];
            }
        for (int v = 0; v < 9; v++) red[v][t] = acc[v];
        __syncthreads();
        block_reduce(red, 9, t);
        if (t == 0) {
            double r[9], m[4][4];
            for (int v = 0; v < 9; v++) r[v] = red[v][0];
            m[0][0] = 2.0 * (-r[0] - r[4] - r[8]);
            m[1][1] = 2.0 * (-r[0] + r[4] + r[8]);
            m[2][2] = 2.0 * (r[0] - r[4] + r[8]);
            m[3][3] = 2.0 * (r[0] + r[4] - r[8]);
            m[0][1] = m[1][0] = 2.0 * (-r[5] + r[7]);
            m[0][2] = m[2][0] = 2.0 * (r[2] - r[6]);
            m[0][3] = m[3][0] = 2.0 * (-r[1] + r[3]);
            m[1][2] = m[2][1] = 2.0 * (-r[1] - r[3]);
            m[1][3] = m[3][1] = 2.0 * (-r[2] - r[6]);
            m[2][3] = m[3][2] = 2.0 * (-r[5] - r[7]);
            jacobi4(m, wv, V);
            const double q0[4] = {V[0][0], V[1][0], V[2][0], V[3][0]};
            double Rl[9];
            rotation_q(q0, Rl, nullptr);
            for (int v = 0; v < 9; v++) R[v] = Rl[v];
        }
    } else if (t == 0) {
        for (int v = 0; v < 9; v++) R[v] = (v % 4 == 0) ? 1.0 : 0.0;
    }
    __syncthreads();
    // MSD = sum w_i |e_i|^2, e_i = X_i - c - R y_i; also sum w_i e_i and (rotation term) sum w_i e_i y_i^T
    const bool rot = f_rot != 0;
    const int nv = rot ? 13 : 4;
    {
        double acc[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = t; i < n; i += kMsdThreads) {
            double e[3];
            for (int a = 0; a < 3; a++)
                e[a] = X[3 * i + a] - cen[a] - (R[3 * a] * Y[3 * i] + R[3 * a + 1] * Y[3 * i + 1] + R[3 * a + 2] * Y[3 * i + 2]);
            acc[0] += wd[i] * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            for (int a = 0; a < 3; a++) acc[1 + a] += wd[i] * e[a];
            if (rot)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) acc[4 + 3 * a + b] += wd[i] * e[a] * Y[3 * i + b];
        }
        for (int v = 0; v < nv; v++) red[v][t] = acc[v];
        __syncthreads();
        block_reduce(red, nv, t);
    }
    if (t == 0) {
        const double msd = red[0][0];
        double s, ds;
        if (f_sq) {
            s = msd;
            ds = 1.0;
        } else {
            s = msd > 0.0 ? sqrt(msd) : 0.0;
            ds = msd > 0.0 ? 0.5 / s : 0.0;               // singular at d = 0, as PLUMED
        }
        q.pair_val[k < q.fent0 ? q.msd_part0 + k : q.fent_part0 + (k - q.fent0)] = s;
        dsd = ds;
        for (int a = 0; a < 3; a++) Se[a] = red[1 + a][0];
        for (int v = 0; v < 9; v++) Grr[v] = 0.0;
        if (rot) {
            // dMSD/dR = -2 sum w e y^T; -> dMSD/dq; first-order perturbation of q0 (only l = 1..3); -> dMSD/dm -> dMSD/drr01
            double GR[9], dR[4][9], Rq[9], gq[4] = {0, 0, 0, 0};
            for (int v = 0; v < 9; v++) GR[v] = -2.0 * red[4 + v][0];
            const double q0[4] = {V[0][0], V[1][0], V[2][0], V[3][0]};
            rotation_q(q0, Rq, dR);
            for (int j = 0; j < 4; j++)
                for (int v = 0; v < 9; v++) gq[j] += GR[v] * dR[j][v];
            double cl[4] = {0, 0, 0, 0};
            for (int l = 1; l < 4; l++) {
                double d = 0.0;
                for (int i = 0; i < 4; i++) d += gq[i] * V[i][l];
                cl[l] = d / (wv[0] - wv[l]);
            }
            double Am[4][4];                              // dMSD/dm_ij = sum_l c_l v_l[i] q0[j] (m treated entrywise)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) Am[i][j] = (cl[1] * V[i][1] + cl[2] * V[i][2] + cl[3] * V[i][3]) * q0[j];
            const double G00 = Am[0][0], G11 = Am[1][1], G22 = Am[2][2], G33 = Am[3][3];
            const double G01 = Am[0][1] + Am[1][0], G02 = Am[0][2] + Am[2][0], G03 = Am[0][3] + Am[3][0];
            const double G12 = Am[1][2] + Am[2][1], G13 = Am[1][3] + Am[3][1], G23 = Am[2][3] + Am[3][2];
            Grr[0] = 2.0 * (-G00 - G11 + G22 + G33);
            Grr[4] = 2.0 * (-G00 + G11 - G22 + G33);
            Grr[8] = 2.0 * (-G00 + G11 + G22 - G33);
            Grr[1] = 2.0 * (-G03 - G12);
            Grr[3] = 2.0 * (G03 - G12);
            Grr[2] = 2.0 * (G02 - G13);
            Grr[6] = 2.0 * (-G02 - G13);
            Grr[5] = 2.0 * (-G01 - G23);
            Grr[7] = 2.0 * (G01 - G23);
        }
    }
    __syncthreads();
    // ds/dx_i = dsd * (2 w_i e_i - 2 w'_i sum_j w_j e_j + w'_i Grr y_i)   (rr01 has no centre term: y is w'-centred)
    for (int i = t; i < n; i += kMsdThreads) {
        double e[3];
        for (int a = 0; a < 3; a++)
            e[a] = X[3 * i + a] - cen[a] - (R[3 * a] * Y[3 * i] + R[3 * a + 1] * Y[3 * i + 1] + R[3 * a + 2] * Y[3 * i + 2]);
        const size_t slot = static_cast<size_t>(q.msd_slot0) + a0 + i;
        for (int a = 0; a < 3; a++) {
            const double gr = Grr[3 * a] * Y[3 * i] + Grr[3 * a + 1] * Y[3 * i + 1] + Grr[3 * a + 2] * Y[3 * i + 2];
            q.pair_grad[3 * slot + a] = dsd * (2.0 * wd[i] * e[a] - 2.0 * wa[i] * Se[a] + wa[i] * gr);
        }
    }
}

// One block per PATHMSD CV (kind 12, 0.8.0), thread 0, frames in order: d_k = the block's frame MSDs (msdKernel
// partials), s = sum_k k p_k or z = -(1/lam) ln sum_k e^{-lam (d_k - d_min)} + d_min, p_k = e^{-lam (d_k - d_min)} / sum;
// writes the value into pair_s and ds/dd_k into path_coef.
__global__ void pathKernel(const PairParams q) {
    if (threadIdx.x != 0) return;
    const int r = blockIdx.x, nf = q.path_nf[r];
    const double* d = q.pair_val + q.fent_part0 + (q.path_e0[r] - q.fent0);
    double* co = q.path_coef + q.path_coff[r];
    const double lam = q.path_lam[r];
    double dmin = d[0];
    for (int k = 1; k < nf; k++) dmin = fmin(dmin, d[k]);
    double den = 0.0, num = 0.0;
    for (int k = 0; k < nf; k++) {
        const double e = exp(-lam * (d[k] - dmin));
        co[k] = e;
        den += e;
        num += (k + 1) * e;
    }
    double v;
    if (q.path_z[r]) {
        v = -log(den) / lam + dmin;
        for (int k = 0; k < nf; k++) co[k] = co[k] / den;                       // dz/dd_k = p_k
    } else {
        v = num / den;
        for (int k = 0; k < nf; k++) co[k] = -lam * (co[k] / den) * ((k + 1) - v);   // ds/dd_k = -lam p_k (k - s)
    }
    q.pair_s[q.path_cv[r]] = v;
}

// One thread per frame entry j (0.8.0): dE/dd_j = sum over the path CVs r whose block holds j (in order) of
// dE/ds_r ds_r/dd_j, read by pairForceKernel as pair_dEds[n_cv + j].
__global__ void pathGradKernel(const PairParams q) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= q.n_fent) return;
    const int e = q.fent0 + j;
    double acc = 0.0;
    for (int r = 0; r < q.n_path; r++) {
        const int k = e - q.path_e0[r];
        if (k >= 0 && k < q.path_nf[r]) acc += q.pair_dEds[q.path_cv[r]] * q.path_coef[q.path_coff[r] + k];
    }
    q.path_dEdd[j] = acc;
}

// ---------------- Steinhardt q4 / q6 (kind 13, 0.8.2)
const int kStStride = 16;

// The pair-CV switch (contract §1.1, as pairValueKernel with its cutoff) and d sigma / d r^2, r2 < end2.
__device__ inline void stSwitchP(double r02, int m, double start2, double iw2, double r2, double& sig, double& ds) {
    const double x = r2 / r02;
    double xm1 = 1.0;
    for (int a = 1; a < m; a++) xm1 *= x;
    const double xm = xm1 * x, den = 1.0 + xm;
    const double sw = 1.0 / den, dsw = -m * xm1 / r02 / (den * den);
    const double t = r2 <= start2 ? 0.0 : (r2 - start2) * iw2;
    const double om = 1.0 - t;
    const double tp = om * om * om * (1.0 + 3.0 * t + 6.0 * t * t);
    const double dtp = r2 <= start2 ? 0.0 : -30.0 * t * t * om * om * iw2;
    sig = sw * tp;
    ds = dsw * tp + sw * dtp;
}
__device__ inline void stSwitch(const PairParams& q, int k, double r2, double& sig, double& ds) {
    stSwitchP(q.st_r02[k], q.st_half[k], q.st_start2[k], q.st_iw2[k], r2, sig, ds);
}
__device__ inline void stLSwitch(const PairParams& q, int k, double r2, double& sig, double& ds) {   // 0.8.4: LOCAL
    stSwitchP(q.st_lr02[k], q.st_lhalf[k], q.st_lstart2[k], q.st_liw2[k], r2, sig, ds);
}

// Y_lm (m = 0..L) of direction d (PLUMED form, P = N-scaled derivative polynomials). GRAD: also adds
// sum_m c_m (qr_m dRe Y_m / dd + qi_m dIm Y_m / dd) to g (c_0 = 1, c_m = 2). r2 = 0: u = w = 0 and no angular
// gradient (as the TorchForce leg's guarded inputs). L is a template parameter (0.8.3 v5) so that every loop unrolls and
// yr / yi / P stay in registers / the parameter bank (the runtime-l version put them in local memory).
template <int L, bool GRAD>
__device__ inline void stYlmT(const double* d, double r2, const double (*P)[7], double* yr, double* yi,
                              const double* qr, const double* qi, double* g) {
    double u = 0.0, ux = 0.0, uy = 0.0, ir = 0.0;
    if (r2 > 0.0) {
        ir = 1.0 / sqrt(r2);
        u = d[2] * ir;
        ux = d[0] * ir;
        uy = d[1] * ir;
    }
    const double du[3] = {-u * ux * ir, -u * uy * ir, (1.0 - u * u) * ir};
    const double dwr[3] = {(1.0 - ux * ux) * ir, -ux * uy * ir, -ux * u * ir};
    const double dwi[3] = {-uy * ux * ir, (1.0 - uy * uy) * ir, -uy * u * ir};
    double pr = 1.0, pim = 0.0, ppr = 0.0, ppi = 0.0;     // w^m, w^(m-1)
#pragma unroll
    for (int m = 0; m <= L; m++) {
        double p = 0.0, dp = 0.0;
#pragma unroll
        for (int k = L; k >= 0; k--) {                    // Horner for P and P'
            dp = dp * u + p;
            p = p * u + P[m][k];
        }
        yr[m] = p * pr;
        yi[m] = p * pim;
        if (GRAD) {
            const double c = m == 0 ? 1.0 : 2.0;
#pragma unroll
            for (int a = 0; a < 3; a++) {
                const double dWr = m * (ppr * dwr[a] - ppi * dwi[a]), dWi = m * (ppr * dwi[a] + ppi * dwr[a]);
                g[a] += c * (qr[m] * (dp * du[a] * pr + p * dWr) + qi[m] * (dp * du[a] * pim + p * dWi));
            }
        }
        ppr = pr;
        ppi = pim;
        const double nr = pr * ux - pim * uy, ni = pr * uy + pim * ux;
        pr = nr;
        pim = ni;
    }
}

const long long kStMaskWords = 1ll << 26;   // 256 MB of mask words per module at most (create error beyond)
const double kStPreMargin = 1e-3;           // nm: float prefilter margin (float input rounding is ~1e-5 nm, see stNear)

// Float prefilter (performance only): could the pair (i, j) be within CV k's cutoff? The exact double path decides; a
// pair this rejects is beyond cutoff + 1e-3 nm in float, i.e. beyond the cutoff exactly (float coordinates and box
// differ from the double values by ~1e-5 nm here), where sigma and its gradient are exactly 0. The float minimum image
// can pick another image only near |d| ~ L / 2, far beyond any cutoff (< half the box). Same in all-pairs and list mode.
__device__ inline bool stNearR(const float* __restrict__ pos, const PairParams& q, int k, int i, int j, float pre2) {
    float d[3];
    for (int a = 0; a < 3; a++) d[a] = pos[3 * j + a] - pos[3 * i + a];
    if (q.cv_pbc[q.st_cv[k]]) {
        float t = floorf(d[2] * q.finv[2] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[6 + a] * t;
        t = floorf(d[1] * q.finv[1] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[3 + a] * t;
        t = floorf(d[0] * q.finv[0] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[a] * t;
    }
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < pre2;
}
__device__ inline bool stNear(const float* __restrict__ pos, const PairParams& q, int k, int i, int j) {
    return stNearR(pos, q, k, i, j, q.st_pre2[k]);
}

// 0.8.3: the 32-bit mask word holding (centre ci, neighbour row r) of CV k, seen from the centre (rows of 32
// neighbours); all-pairs mode: every bit set. (The transposed neighbour-row mask of 0.8.3 - 0.8.4 went with the
// per-row force kernel in 0.8.5.)
__device__ inline unsigned stWordC(const PairParams& q, int k, int ci, int r) {
    if (q.st_list[k] < 0) return 0xffffffffu;
    const int rl = r - q.st_nfirst[k];
    return q.st_mask[q.st_mbase[k] + static_cast<long long>(ci - q.st_cfirst[k]) * q.st_W[k] + (rl >> 5)];
}

// 0.8.5: the 32-bit LOCAL mask word holding (centre ci, centre cj) of CV k; LOCAL pairs without a list: every bit set.
__device__ inline unsigned stWordL(const PairParams& q, int k, int ci, int cj) {
    if (q.st_llist[k] < 0) return 0xffffffffu;
    return q.st_mask[q.st_lmbase[k] + static_cast<long long>(ci - q.st_cfirst[k]) * q.st_lW[k] + ((cj - q.st_cfirst[k]) >> 5)];
}

// 0.8.3: one thread per pair of Steinhardt CV k's neighbor list: both orientations (p centre / q neighbour and q centre /
// p neighbour) where they exist; atomicOr, so the mask does not depend on the pair order or direction.
__global__ void stMaskKernel(const PairParams q, int k) {
    const int l = q.st_list[k];
    const long long off = q.nb_counts[2 * l], n = q.nb_counts[2 * l + 1];
    const int* cmap = q.st_map + q.st_mapoff[k];
    const int* nmap = cmap + q.n_atoms;
    for (long long t = blockIdx.x * (long long) blockDim.x + threadIdx.x; t < n && off + t < q.nb_capacity;
         t += (long long) blockDim.x * gridDim.x) {
        const int a = q.nb_pairs[2 * (off + t)], b = q.nb_pairs[2 * (off + t) + 1];
        for (int o = 0; o < 2; o++) {
            const int c = cmap[o == 0 ? a : b], r = nmap[o == 0 ? b : a];
            if (c < 0 || r < 0) continue;
            atomicOr(&q.st_mask[q.st_mbase[k] + static_cast<long long>(c) * q.st_W[k] + (r >> 5)], 1u << (r & 31));
        }
    }
}

// 0.8.3 v5: compaction. Both kernels give each warp several centres / force rows, gather the candidate pairs of all of
// them (mask bit + float prefilter) in order into a per-warp ring of kStRing entries, and evaluate them 32 at a time
// with all lanes busy (v4: one warp per centre / row, lane = row, so the few pairs within the cutoff ran with ~1 lane of
// 32). Each lane writes its pair's terms to shared memory; then lane v adds term v of the batch's pairs to its centre's /
// row's accumulator one after the other. So every centre / row is the plain left-to-right sum of its pairs in gather
// order (centre: neighbour rows ascending; force row: entries in order, then rows / centres ascending) whatever the batch
// boundaries; pairs that pass the prefilter but not the exact cutoff test add nothing. The set and order of the pairs
// within the cutoff are the same in all-pairs and list mode, so the two modes still agree bit for bit. No atomics.
const int kStWarps = 4;               // warps per block (both kernels)
#ifndef OST_ST_CPW
#define OST_ST_CPW 1
#endif
const int kStCPW = OST_ST_CPW;        // centres per warp (stCentreKernel)
#ifndef OST_ST_UNROLL
#define OST_ST_UNROLL 1
#endif
const int kStUnroll = OST_ST_UNROLL;  // 32-row chunks whose loads are issued together in the gather loops
const int kStRing = 64;               // ring of gathered pairs per warp (< 32 pending + one 32-row chunk)

// Evaluate the nb (<= 32) gathered pairs at ring[head ..] of stCentreKernel (local centre c, neighbour row r) and add
// them to acc[c][0..14] in ring order. Called by the whole warp.
__device__ void stCentreBatch(const float* __restrict__ pos, const PairParams& q, int ci0, const int2* ring, int head,
                              int nb, double (*val)[15], bool* ok, double (*acc)[15], int lane) {
    if (lane < nb) {
        const int2 it = ring[(head + lane) & (kStRing - 1)];
        const int ci = ci0 + it.x, k = q.st_ck[ci], i = q.st_centres[ci], j = q.st_neigh[it.y];
        double d[3];
        for (int a = 0; a < 3; a++) d[a] = (double) pos[3 * j + a] - (double) pos[3 * i + a];
        if (q.cv_pbc[q.st_cv[k]]) mic(d, q.box);
        const double r2 = dot3(d, d);
        const bool in = r2 < q.st_end2[k];
        ok[lane] = in;
        if (in) {
            double sig, ds, yr[7], yi[7];
            stSwitch(q, k, r2, sig, ds);
            if (q.st_l[k] == 6) {
                stYlmT<6, false>(d, r2, q.st_poly[1], yr, yi, nullptr, nullptr, nullptr);
            } else {
                stYlmT<4, false>(d, r2, q.st_poly[0], yr, yi, nullptr, nullptr, nullptr);
                yr[5] = yr[6] = yi[5] = yi[6] = 0.0;
            }
#pragma unroll
            for (int m = 0; m < 7; m++) {
                val[lane][m] = sig * yr[m];
                val[lane][7 + m] = sig * yi[m];
            }
            val[lane][14] = sig;
        }
    }
    __syncwarp();
    if (lane < 15)
        for (int t = 0; t < nb; t++)
            if (ok[t]) acc[ring[(head + t) & (kStRing - 1)].x][lane] += val[t][lane];
    __syncwarp();
}

// kStCPW consecutive centres per warp: q~_m (m = 0..l), n, |q~| into st_q.
__global__ void __launch_bounds__(32 * kStWarps) stCentreKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ int2 s_ring[kStWarps][kStRing];
    __shared__ double s_val[kStWarps][32][15];
    __shared__ bool s_ok[kStWarps][32];
    __shared__ double s_acc[kStWarps][kStCPW][15];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci0 = (blockIdx.x * kStWarps + w) * kStCPW;
    if (ci0 >= q.st_ctot) return;                         // whole warps leave together
    const int nc = min(kStCPW, q.st_ctot - ci0);
    int2* ring = s_ring[w];
    double (*acc)[15] = s_acc[w];
    for (int v = lane; v < kStCPW * 15; v += 32) acc[v / 15][v % 15] = 0.0;
    __syncwarp();
    int head = 0, cnt = 0;
    for (int c = 0; c < nc; c++) {
        const int ci = ci0 + c, k = q.st_ck[ci], i = q.st_centres[ci], r1 = q.st_nfirst[k + 1];
        for (int b0 = q.st_nfirst[k]; b0 < r1; b0 += 32 * kStUnroll) {
            bool take[kStUnroll];
#pragma unroll
            for (int u = 0; u < kStUnroll; u++) {          // kStUnroll chunks of 32 rows tested at once (independent loads)
                const int base = b0 + 32 * u, r = base + lane;
                // rows base .. base + 31 are one mask word: warp-uniform
                const unsigned wd = base < r1 ? stWordC(q, k, ci, base) : 0u;
                take[u] = r < r1 && ((wd >> lane) & 1u);
                if (take[u]) {
                    const int j = q.st_neigh[r];
                    take[u] = j != i && stNear(pos, q, k, i, j);
                }
            }
#pragma unroll
            for (int u = 0; u < kStUnroll; u++) {          // then appended chunk by chunk, in row order
                const unsigned bal = __ballot_sync(0xffffffffu, take[u]);
                if (bal == 0u) continue;
                if (take[u])
                    ring[(head + cnt + __popc(bal & ((1u << lane) - 1u))) & (kStRing - 1)] = make_int2(c, b0 + 32 * u + lane);
                cnt += __popc(bal);
                __syncwarp();
                if (cnt >= 32) {
                    stCentreBatch(pos, q, ci0, ring, head, 32, s_val[w], s_ok[w], acc, lane);
                    head = (head + 32) & (kStRing - 1);
                    cnt -= 32;
                }
            }
        }
    }
    if (cnt > 0) stCentreBatch(pos, q, ci0, ring, head, cnt, s_val[w], s_ok[w], acc, lane);
    if (lane < nc) {
        const int ci = ci0 + lane, l = q.st_l[q.st_ck[ci]];
        const double* a = acc[lane];
        double* o = q.st_q + kStStride * static_cast<size_t>(ci);
        double n2 = 0.0;
        for (int m = 0; m < 7; m++) {
            o[m] = m <= l ? a[m] : 0.0;
            o[7 + m] = m <= l ? a[7 + m] : 0.0;
            if (m <= l) n2 += (m == 0 ? 1.0 : 2.0) * (a[m] * a[m] + a[7 + m] * a[7 + m]);
        }
        o[14] = a[14];
        o[15] = n2 > 0.0 ? sqrt(n2) : 0.0;
    }
}

// 0.8.4: one warp per centre of a LOCAL_Q CV (other centres: the warp leaves): A_i = sum_j s'_ij q~(j) and
// B_i = sum_j s'_ij |q~(j)| over the CV's other centres j (by atom index), into st_lq. Same gather / compaction as
// stCentreKernel (LOCAL float prefilter, then the exact LOCAL cutoff; left-to-right sums in centre order). 0.8.5: in
// list mode only the partners in the LOCAL mask (pairs within the LOCAL cutoff are always listed: same sums).
__device__ void stLocalBatch(const float* __restrict__ pos, const PairParams& q, int ci, const int* ring, int head,
                             int nb, double (*val)[15], bool* ok, double* acc, int lane) {
    if (lane < nb) {
        const int cj = ring[(head + lane) & (kStRing - 1)], k = q.st_ck[ci];
        const int i = q.st_centres[ci], j = q.st_centres[cj];
        double d[3];
        for (int a = 0; a < 3; a++) d[a] = (double) pos[3 * j + a] - (double) pos[3 * i + a];
        if (q.cv_pbc[q.st_cv[k]]) mic(d, q.box);
        const double r2 = dot3(d, d);
        const bool in = r2 < q.st_lend2[k];
        ok[lane] = in;
        if (in) {
            double sig, ds;
            stLSwitch(q, k, r2, sig, ds);
            const double* qj = q.st_q + kStStride * static_cast<size_t>(cj);
#pragma unroll
            for (int v = 0; v < 14; v++) val[lane][v] = sig * qj[v];
            val[lane][14] = sig * qj[15];
        }
    }
    __syncwarp();
    if (lane < 15)
        for (int t = 0; t < nb; t++)
            if (ok[t]) acc[lane] += val[t][lane];
    __syncwarp();
}

__global__ void __launch_bounds__(32 * kStWarps) stLocalKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ int s_ring[kStWarps][kStRing];
    __shared__ double s_val[kStWarps][32][15];
    __shared__ bool s_ok[kStWarps][32];
    __shared__ double s_acc[kStWarps][15];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci = blockIdx.x * kStWarps + w;
    if (ci >= q.st_ctot) return;                          // whole warps leave together
    const int k = q.st_ck[ci];
    if (!q.st_local[k]) return;
    const int i = q.st_centres[ci], c1 = q.st_cfirst[k + 1];
    const float pre2 = q.st_lpre2[k];
    int* ring = s_ring[w];
    double* acc = s_acc[w];
    if (lane < 15) acc[lane] = 0.0;
    __syncwarp();
    int head = 0, cnt = 0;
    for (int base = q.st_cfirst[k]; base < c1; base += 32) {
        const unsigned wd = stWordL(q, k, ci, base);      // 0.8.5: LOCAL mask word (all bits set without a list)
        if (wd == 0u) continue;
        const int cj = base + lane;
        bool take = cj < c1 && cj != ci && ((wd >> lane) & 1u);
        if (take) take = stNearR(pos, q, k, i, q.st_centres[cj], pre2);
        const unsigned bal = __ballot_sync(0xffffffffu, take);
        if (bal == 0u) continue;
        if (take) ring[(head + cnt + __popc(bal & ((1u << lane) - 1u))) & (kStRing - 1)] = cj;
        cnt += __popc(bal);
        __syncwarp();
        if (cnt >= 32) {
            stLocalBatch(pos, q, ci, ring, head, 32, s_val[w], s_ok[w], acc, lane);
            head = (head + 32) & (kStRing - 1);
            cnt -= 32;
        }
    }
    if (cnt > 0) stLocalBatch(pos, q, ci, ring, head, cnt, s_val[w], s_ok[w], acc, lane);
    if (lane < 15) q.st_lq[kStStride * static_cast<size_t>(ci) + lane] = acc[lane];
}

// One block per Steinhardt CV: sum_i |q~(i)|, sum_i n_i (fixed order), Q into pair_s and st_sum. 0.8.4, LOCAL_Q CVs:
// N = sum_i Re<q~(i), A_i>, D = sum_i |q~(i)| B_i, Q_loc = N / D (0 if D = 0); st_sum = (D, Q_loc).
__global__ void stSumKernel(const PairParams q) {
    __shared__ double sq[256], sn[256];
    const int k = blockIdx.x, t = threadIdx.x;
    double aq = 0.0, an = 0.0;
    for (int ci = q.st_cfirst[k] + t; ci < q.st_cfirst[k + 1]; ci += 256) {
        const double* qc = q.st_q + kStStride * static_cast<size_t>(ci);
        if (q.st_local[k]) {
            const double* lc = q.st_lq + kStStride * static_cast<size_t>(ci);
            double re = 0.0;
            for (int m = 0; m < 7; m++) re += (m == 0 ? 1.0 : 2.0) * (qc[m] * lc[m] + qc[7 + m] * lc[7 + m]);
            aq += re;
            an += qc[15] * lc[14];
        } else {
            aq += qc[15];
            an += qc[14];
        }
    }
    sq[t] = aq;
    sn[t] = an;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) {
            sq[t] += sq[t + h];
            sn[t] += sn[t + h];
        }
        __syncthreads();
    }
    if (t == 0) {
        const double Q = sn[0] > 0.0 ? sq[0] / sn[0] : 0.0;
        q.st_sum[2 * k] = sn[0];
        q.st_sum[2 * k + 1] = Q;
        q.pair_s[q.st_cv[k]] = Q;
    }
}

// dE/dr of pair (centre ci, displacement d = x_j - x_i), r2 < end2: dE/dQ [ (dsig T + sig g) / (S_n |q~_i|) - Q dsig / S_n ],
// T = sum_m c_m (qr_m Re Y_m + qi_m Im Y_m), g its angular gradient, dsig = d sigma / dr.
template <int L>
__device__ inline void stPairGradT(const PairParams& q, int k, int ci, const double* d, double r2, double* G) {
    const double* qc = q.st_q + kStStride * static_cast<size_t>(ci);
    const double Sn = q.st_sum[2 * k], Q = q.st_sum[2 * k + 1], dEdQ = q.pair_dEds[q.st_cv[k]];
    double sig, ds, yr[L + 1], yi[L + 1], qr[L + 1], qi[L + 1], g[3] = {0.0, 0.0, 0.0};
#pragma unroll
    for (int m = 0; m <= L; m++) {
        qr[m] = qc[m];
        qi[m] = qc[7 + m];
    }
    if (q.st_local[k]) {     // 0.8.4: dQ_loc / dq~(i) = 2 (A_i - Q_loc B_i q~(i) / |q~(i)|) / D (subgradient 0 at q~ = 0)
        const double* lc = q.st_lq + kStStride * static_cast<size_t>(ci);
        const double b = qc[15] > 0.0 ? Q * lc[14] / qc[15] : 0.0;
#pragma unroll
        for (int m = 0; m <= L; m++) {
            qr[m] = 2.0 * (lc[m] - b * qr[m]) / Sn;
            qi[m] = 2.0 * (lc[7 + m] - b * qi[m]) / Sn;
        }
    }
    stSwitch(q, k, r2, sig, ds);
    stYlmT<L, true>(d, r2, q.st_poly[L == 6 ? 1 : 0], yr, yi, qr, qi, g);
    double T = 0.0;
#pragma unroll
    for (int m = 0; m <= L; m++) T += (m == 0 ? 1.0 : 2.0) * (qr[m] * yr[m] + qi[m] * yi[m]);
    if (q.st_local[k]) {     // no n_i term; the cotangent already carries 1 / D
#pragma unroll
        for (int a = 0; a < 3; a++) G[a] = dEdQ * (ds * 2.0 * d[a] * T + sig * g[a]);
        return;
    }
    const double a1 = qc[15] > 0.0 ? dEdQ / (Sn * qc[15]) : 0.0, a2 = dEdQ * Q / Sn;
#pragma unroll
    for (int a = 0; a < 3; a++) {
        const double dsig = ds * 2.0 * d[a];
        G[a] = a1 * (dsig * T + sig * g[a]) - a2 * dsig;
    }
}

// 0.8.5: forces pair by pair (each pair's dE/dr evaluated once, v4-v7 evaluated it in the centre's and in the
// neighbour's row), accumulated in 64-bit fixed point (scale 2^32, as OpenMM's force buffers): integer additions do not
// depend on their order, so the result is bit-for-bit reproducible and list == all pairs still holds; resolution 2^-32
// kJ/mol/nm (far below the float32 rounding of the forces buffer), range +-2^31. st_facc (3 per atom) is zeroed at
// allocation and by stApplyKernel after each use.
const double kStFix = 4294967296.0;

__device__ inline long long stFix(double v) { return __double2ll_rn(v * kStFix); }

// Evaluate the nb (<= 32) gathered pairs of centre ci at ring[head ..] (t >= 0: q~ neighbour row t, t < 0: LOCAL partner
// centre -t - 1, only partners after ci, so each LOCAL pair once): - dE/dr to the partner atom (fixed-point atomics),
// + dE/dr into this lane's fixed-point sum for the centre atom.
__device__ void stForceBatch(const float* __restrict__ pos, const PairParams& q, int ci, const int* ring, int head,
                             int nb, long long* cs, int lane) {
    if (lane >= nb) return;
    const int t = ring[(head + lane) & (kStRing - 1)], k = q.st_ck[ci], i = q.st_centres[ci];
    const bool loc = t < 0;
    const int j = loc ? q.st_centres[-t - 1] : q.st_neigh[t];
    double d[3];
    for (int c = 0; c < 3; c++) d[c] = (double) pos[3 * j + c] - (double) pos[3 * i + c];
    if (q.cv_pbc[q.st_cv[k]]) mic(d, q.box);
    const double r2 = dot3(d, d);
    if (!(r2 < (loc ? q.st_lend2[k] : q.st_end2[k]))) return;
    double G[3];
    if (loc) {     // dQ_loc / ds'_ij = 2 (Re<q~(i), q~(j)> - Q_loc |q~(i)| |q~(j)|) / D (both orders of the pair)
        const double* qa = q.st_q + kStStride * static_cast<size_t>(ci);
        const double* qb = q.st_q + kStStride * static_cast<size_t>(-t - 1);
        double re = 0.0;
        for (int m = 0; m < 7; m++) re += (m == 0 ? 1.0 : 2.0) * (qa[m] * qb[m] + qa[7 + m] * qb[7 + m]);
        const double D = q.st_sum[2 * k], Q = q.st_sum[2 * k + 1], dEdQ = q.pair_dEds[q.st_cv[k]];
        const double coef = dEdQ * 2.0 * (re - Q * qa[15] * qb[15]) / D;
        double sig, ds;
        stLSwitch(q, k, r2, sig, ds);
        for (int c = 0; c < 3; c++) G[c] = coef * ds * 2.0 * d[c];
    } else if (q.st_l[k] == 6) {
        stPairGradT<6>(q, k, ci, d, r2, G);
    } else {
        stPairGradT<4>(q, k, ci, d, r2, G);
    }
    for (int c = 0; c < 3; c++) {
        const long long g = stFix(G[c]);
        cs[c] += g;                                                   // centre: + dE/dr (r = x_j - x_i)
        atomicAdd(reinterpret_cast<unsigned long long*>(&q.st_facc[3 * j + c]), static_cast<unsigned long long>(-g));
    }
}

// One warp per centre (v6 gather / compaction): its q~ pairs and, for LOCAL_Q CVs, its LOCAL pairs with later centres.
__global__ void __launch_bounds__(32 * kStWarps) stForceKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ int s_ring[kStWarps][kStRing];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci = blockIdx.x * kStWarps + w;
    if (ci >= q.st_ctot) return;                          // whole warps leave together
    const int k = q.st_ck[ci];
    if (!(q.st_sum[2 * k] > 0.0)) return;                 // every centre of this CV isolated (LOCAL: D = 0): no force
    const int i = q.st_centres[ci];
    int* ring = s_ring[w];
    long long cs[3] = {0, 0, 0};
    int head = 0, cnt = 0;
    for (int pass = 0; pass < (q.st_local[k] ? 2 : 1); pass++) {
        const bool loc = pass == 1;
        const int a = loc ? q.st_cfirst[k] : q.st_nfirst[k], b = loc ? q.st_cfirst[k + 1] : q.st_nfirst[k + 1];
        const float pre2 = loc ? q.st_lpre2[k] : q.st_pre2[k];
        for (int base = loc ? a + (((ci + 1) - a) & ~31) : a; base < b; base += 32) {   // LOCAL: from ci's word on
            const unsigned wd = loc ? stWordL(q, k, ci, base) : stWordC(q, k, ci, base);  // one mask word: warp-uniform
            if (wd == 0u) continue;
            const int t = base + lane;
            bool take = t < b && ((wd >> lane) & 1u) && (!loc || t > ci);
            if (take) {
                const int j = loc ? q.st_centres[t] : q.st_neigh[t];
                take = j != i && stNearR(pos, q, k, i, j, pre2);
            }
            const unsigned bal = __ballot_sync(0xffffffffu, take);
            if (bal == 0u) continue;
            if (take) ring[(head + cnt + __popc(bal & ((1u << lane) - 1u))) & (kStRing - 1)] = loc ? -t - 1 : t;
            cnt += __popc(bal);
            __syncwarp();
            if (cnt >= 32) {
                stForceBatch(pos, q, ci, ring, head, 32, cs, lane);
                __syncwarp();
                head = (head + 32) & (kStRing - 1);
                cnt -= 32;
            }
        }
    }
    if (cnt > 0) stForceBatch(pos, q, ci, ring, head, cnt, cs, lane);
    for (int h = 16; h > 0; h >>= 1)                      // integer sums: exact, order-free
        for (int c = 0; c < 3; c++) cs[c] += __shfl_down_sync(0xffffffffu, cs[c], h);
    if (lane == 0)
        for (int c = 0; c < 3; c++)
            atomicAdd(reinterpret_cast<unsigned long long*>(&q.st_facc[3 * i + c]), static_cast<unsigned long long>(cs[c]));
}

// One thread per atom that is a centre or a neighbour of any Steinhardt CV: fixed-point sum -> forces, slot zeroed.
__global__ void stApplyKernel(const PairParams q, float* __restrict__ forces) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= q.st_nrows) return;
    const int x = q.st_row_atom[row];
    for (int c = 0; c < 3; c++) {
        forces[3 * x + c] += static_cast<float>(static_cast<double>(q.st_facc[3 * x + c]) / kStFix);
        q.st_facc[3 * x + c] = 0;
    }
}

// 0.8.5: one thread per pair of Steinhardt CV k's LOCAL neighbor list (centres only): both orientations.
__global__ void stLMaskKernel(const PairParams q, int k) {
    const int l = q.st_llist[k];
    const long long off = q.nb_counts[2 * l], n = q.nb_counts[2 * l + 1];
    const int* cmap = q.st_map + q.st_mapoff[k];
    for (long long t = blockIdx.x * (long long) blockDim.x + threadIdx.x; t < n && off + t < q.nb_capacity;
         t += (long long) blockDim.x * gridDim.x) {
        const int ca = cmap[q.nb_pairs[2 * (off + t)]], cb = cmap[q.nb_pairs[2 * (off + t) + 1]];
        if (ca < 0 || cb < 0 || ca == cb) continue;
        atomicOr(&q.st_mask[q.st_lmbase[k] + static_cast<long long>(ca) * q.st_lW[k] + (cb >> 5)], 1u << (cb & 31));
        atomicOr(&q.st_mask[q.st_lmbase[k] + static_cast<long long>(cb) * q.st_lW[k] + (ca >> 5)], 1u << (ca & 31));
    }
}

const int kHydWarps = 4;              // warps per block
const int kHydPerWarp = 8;            // consecutive solvent atoms per warp
const int kHydPerBlock = kHydWarps * kHydPerWarp;
const int kHydMaxTiles = 8;           // solute atoms per hydration CV <= 32 * kHydMaxTiles
const unsigned kFull = 0xffffffffu;

// Minimum image with the reciprocal box lengths (0.6.1, hydration only): floor(d inv + 0.5) instead of floor(d / L + 0.5).
// The two can differ only where d / L + 0.5 is within an ulp of an integer, i.e. |d| ~ L / 2, far beyond any r_off
// (q = 1 for either image), so the hydration value and gradient do not change.
__device__ inline void mic_inv(double* d, const double* box, const double* inv) {
    double k = floor(d[2] * inv[2] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[6 + i] * k;
    k = floor(d[1] * inv[1] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[3 + i] * k;
    k = floor(d[0] * inv[0] + 0.5);
    for (int i = 0; i < 3; i++) d[i] -= box[i] * k;
}

// q = 1 - S(r) = t^3 (10 - 15 t + 6 t^2), t = clamp((r^2 - on2) iw, 0, 1); *dq = dq / dr^2 (0 outside the window);
// d = x_j - x_i, minimum-imaged if pbc (contract §1.4, backends/torch/hydration.py)
__device__ inline double hyd_q(const float* __restrict__ pos, const double* xi, int ja, bool pbc, const double* box,
                               const double* inv, double on2, double iw, double* d, double* dq) {
    for (int x = 0; x < 3; x++) d[x] = (double) pos[3 * ja + x] - xi[x];
    if (pbc) mic_inv(d, box, inv);
    const double t = (dot3(d, d) - on2) * iw;
    if (t <= 0.0) {
        *dq = 0.0;
        return 0.0;
    }
    if (t >= 1.0) {
        *dq = 0.0;
        return 1.0;
    }
    const double om = 1.0 - t;
    *dq = 30.0 * t * t * om * om * iw;
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
}

__device__ inline double warp_prod(double v) {        // fixed tree; lane 0's product, broadcast to the warp
    for (int h = 16; h > 0; h >>= 1) v *= __shfl_down_sync(kFull, v, h);
    return __shfl_sync(kFull, v, 0);
}

// Hydration (kind 10, 0.5.0; see the header). Block b belongs to hydration CV k = hyd_blk_k[b] and covers its solvent
// atoms [bl * kHydPerBlock, (bl + 1) * kHydPerBlock), bl = b - hyd_bfirst[k].
__global__ void hydKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double gacc[kHydWarps][32 * kHydMaxTiles][3];   // per warp: d(sum over its solvent atoms)/dx_j
    __shared__ double tprod[kHydWarps][kHydMaxTiles];
    __shared__ double vacc[kHydWarps];
    const int b = blockIdx.x, k = q.hyd_blk_k[b], c = q.hyd_cv[k];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w0 = q.hyd_wfirst[k], nw = q.hyd_wfirst[k + 1] - w0;
    const int l0 = q.hyd_lfirst[k], nl = q.hyd_lfirst[k + 1] - l0, nt = (nl + 31) >> 5;
    const int bl = b - q.hyd_bfirst[k];
    const bool pbc = q.cv_pbc[c] != 0;
    const double on2 = q.hyd_on2[k], iw = q.hyd_iw[k];
    const int* L = q.hyd_solute + l0;
    const bool listm = q.hyd_list[k] >= 0;
    for (int t = 0; t < nt; t++)
        for (int x = 0; x < 3; x++) gacc[wp][32 * t + lane][x] = 0.0;
    double vsum = 0.0;                                // lane 0: sum of (1 - prod) over this warp's solvent atoms
    for (int r = 0; r < kHydPerWarp; r++) {
        const int i = bl * kHydPerBlock + wp * kHydPerWarp + r;   // uniform across the warp
        if (i >= nw) break;
        const int ia = q.hyd_solvent[w0 + i];
        unsigned m[kHydMaxTiles];                     // 0.7.0 list mode: solute j is listed with this solvent atom
        for (int t = 0; t < kHydMaxTiles; t++) m[t] = 0xffffffffu;
        if (listm) {
            unsigned any = 0;
            for (int t = 0; t < nt; t++) {
                m[t] = q.hyd_mask[static_cast<size_t>(w0 + i) * kHydMaxTiles + t];
                any |= m[t];
            }
            if (any == 0) {                           // no listed pair: every q = 1, value 0, gradient exactly 0
                if (lane == 0) {
                    const size_t slot = static_cast<size_t>(q.hyd_slot0) + w0 + i;
                    for (int x = 0; x < 3; x++) q.pair_grad[3 * slot + x] = 0.0;
                }
                continue;
            }
        }
        double xi[3];
        for (int x = 0; x < 3; x++) xi[x] = (double) pos[3 * ia + x];
        double total = 1.0;                           // prod_j q_ij, tile products in tile order
        bool window = false;                          // some pair of this lane inside (r_on, r_off): dq != 0
        for (int t = 0; t < nt; t++) {
            const int j = 32 * t + lane;
            double d[3], dq = 0.0, qv = 1.0;
            if (j < nl && ((m[t] >> lane) & 1u)) qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
            window = window || dq != 0.0;
            const double tp = warp_prod(qv);
            if (lane == 0) tprod[wp][t] = tp;
            total *= tp;
        }
        __syncwarp();
        if (!__any_sync(kFull, window)) {             // 0.6.1: every dq = 0 -> the gradient is exactly 0, skip pass 2
            if (lane == 0) {
                const size_t slot = static_cast<size_t>(q.hyd_slot0) + w0 + i;
                for (int x = 0; x < 3; x++) q.pair_grad[3 * slot + x] = 0.0;
                vsum += 1.0 - total;
            }
            continue;
        }
        double gi[3] = {0.0, 0.0, 0.0};
        for (int t = 0; t < nt; t++) {
            const int j = 32 * t + lane;
            double d[3] = {0.0, 0.0, 0.0}, dq = 0.0, qv = 1.0;
            if (j < nl && ((m[t] >> lane) & 1u)) qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
            double other = 1.0;                       // the other tiles' products, tile order
            for (int u = 0; u < nt; u++)
                if (u != t) other *= tprod[wp][u];
            double pre = qv, suf = qv;                // inclusive prefix / suffix products over the lanes
            for (int o = 1; o < 32; o <<= 1) {
                const double a = __shfl_up_sync(kFull, pre, o), s = __shfl_down_sync(kFull, suf, o);
                if (lane >= o) pre *= a;
                if (lane + o < 32) suf *= s;
            }
            double ex_pre = __shfl_up_sync(kFull, pre, 1), ex_suf = __shfl_down_sync(kFull, suf, 1);
            if (lane == 0) ex_pre = 1.0;
            if (lane == 31) ex_suf = 1.0;
            const double g = -(ex_pre * ex_suf * other) * dq;    // dN / dr^2_ij
            if (j < nl)
                for (int x = 0; x < 3; x++) {
                    const double gx = 2.0 * g * d[x];            // d r^2 / d x_j = 2 d, d r^2 / d x_i = -2 d
                    gacc[wp][j][x] += gx;
                    gi[x] -= gx;
                }
        }
        __syncwarp();                                 // tprod is rewritten for the next solvent atom
        for (int h = 16; h > 0; h >>= 1)
            for (int x = 0; x < 3; x++) gi[x] += __shfl_down_sync(kFull, gi[x], h);
        if (lane == 0) {
            const size_t slot = static_cast<size_t>(q.hyd_slot0) + w0 + i;
            for (int x = 0; x < 3; x++) q.pair_grad[3 * slot + x] = gi[x];
            vsum += 1.0 - total;
        }
    }
    if (lane == 0) vacc[wp] = vsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double v = 0.0;
        for (int w = 0; w < kHydWarps; w++) v += vacc[w];
        q.pair_val[q.hyd_part0 + b] = v;
    }
    double* G = q.hyd_gpart + 3 * (static_cast<size_t>(q.hyd_gbase[k]) + static_cast<size_t>(bl) * nl);
    for (int j = threadIdx.x; j < nl; j += 32 * kHydWarps)
        for (int x = 0; x < 3; x++) {
            double s = 0.0;
            for (int w = 0; w < kHydWarps; w++) s += gacc[w][j][x];
            G[3 * j + x] = s;
        }
}

// 0.7.0: one thread per pair of hydration CV k's neighbor list: bit (solvent i, solute j) of i's mask (atomicOr: the
// result does not depend on the order). Pairs of atoms outside the CV's groups cannot occur (the list is per group pair).
__global__ void hydMaskKernel(const PairParams q, int k) {
    const int l = q.hyd_list[k];
    const long long off = q.nb_counts[2 * l], n = q.nb_counts[2 * l + 1];
    const int* amap = q.hyd_amap + q.hyd_amap_off[k];
    for (long long p = blockIdx.x * (long long) blockDim.x + threadIdx.x; p < n && off + p < q.nb_capacity;
         p += (long long) blockDim.x * gridDim.x) {
        const int a = amap[q.nb_pairs[2 * (off + p)]], b = amap[q.n_atoms + q.nb_pairs[2 * (off + p) + 1]];
        if (a < 0 || b < 0) continue;
        atomicOr(&q.hyd_mask[static_cast<size_t>(q.hyd_wfirst[k] + a) * kHydMaxTiles + (b >> 5)], 1u << (b & 31));
    }
}

// One warp per solute atom r of the hydration CVs: its block partials summed (lanes strided, fixed shuffle tree) into
// gradient slot hyd_slot0 + hyd_wtot + r.
__global__ void hydSoluteKernel(const PairParams q) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= q.hyd_ltot) return;                      // whole warps leave together
    const int k = q.hyd_row_k[r], j = r - q.hyd_lfirst[k], nl = q.hyd_lfirst[k + 1] - q.hyd_lfirst[k];
    const int nb = q.hyd_bfirst[k + 1] - q.hyd_bfirst[k];
    double acc[3] = {0.0, 0.0, 0.0};
    for (int bl = lane; bl < nb; bl += 32) {
        const double* G = q.hyd_gpart + 3 * (static_cast<size_t>(q.hyd_gbase[k]) + static_cast<size_t>(bl) * nl + j);
        for (int x = 0; x < 3; x++) acc[x] += G[x];
    }
    for (int h = 16; h > 0; h >>= 1)
        for (int x = 0; x < 3; x++) acc[x] += __shfl_down_sync(kFull, acc[x], h);
    if (lane == 0) {
        const size_t slot = static_cast<size_t>(q.hyd_slot0) + q.hyd_wtot + r;
        for (int x = 0; x < 3; x++) q.pair_grad[3 * slot + x] = acc[x];
    }
}

// One block per group point (0.6.0): centre sum_i w~_i X_i; fixed tree. 0.8.6 (user 2026-11-15 "A"): if whole, X is
// made whole by PLUMED's chaining in the given order, X_i = x_0 + sum_{j <= i} mic(x_j - x_{j-1}) (block scan in fixed
// order, as msdKernel's msd_whole 1); up to 0.8.5 X_i = x_0 + mic(x_i - x_0), which breaks a whole molecule whose atoms
// lie more than half a box from the first atom (experiments/2026-11-14_molink_group_timing/RESULTS.md).
__global__ void groupKernel(const float* __restrict__ pos, const GroupParams g) {
    __shared__ double red[3][kReduceThreads], scan[3][kReduceThreads], carry[3];
    const int k = blockIdx.x, t = threadIdx.x;
    const int a0 = g.first[k], n = g.first[k + 1] - a0;
    const int* A = g.atoms + a0;
    const double* W = g.w + a0;
    double acc[3] = {0.0, 0.0, 0.0};
    if (!g.whole[k]) {
        for (int i = t; i < n; i += kReduceThreads)
            for (int x = 0; x < 3; x++) acc[x] += W[i] * (double) pos[3 * A[i] + x];
    } else {                                          // uniform branch: every thread of the block takes it
        if (t < 3) carry[t] = 0.0;
        __syncthreads();
        for (int base = 0; base < n; base += kReduceThreads) {
            const int i = base + t;
            double d[3] = {0.0, 0.0, 0.0};
            if (i < n) {
                for (int x = 0; x < 3; x++)
                    d[x] = i == 0 ? (double) pos[3 * A[0] + x] : (double) pos[3 * A[i] + x] - (double) pos[3 * A[i - 1] + x];
                if (i > 0) mic(d, g.box);
            }
            for (int x = 0; x < 3; x++) scan[x][t] = d[x];
            __syncthreads();
            for (int off = 1; off < kReduceThreads; off <<= 1) {   // Hillis-Steele inclusive scan, fixed order
                double v[3] = {0.0, 0.0, 0.0};
                if (t >= off)
                    for (int x = 0; x < 3; x++) v[x] = scan[x][t - off];
                __syncthreads();
                for (int x = 0; x < 3; x++) scan[x][t] += v[x];
                __syncthreads();
            }
            if (i < n)
                for (int x = 0; x < 3; x++) acc[x] += W[i] * (carry[x] + scan[x][t]);
            __syncthreads();
            if (t < 3) carry[t] += scan[t][kReduceThreads - 1];
            __syncthreads();
        }
    }
    for (int x = 0; x < 3; x++) red[x][t] = acc[x];
    __syncthreads();
    for (int h = kReduceThreads / 2; h > 0; h >>= 1) {
        if (t < h)
            for (int x = 0; x < 3; x++) red[x][t] += red[x][t + h];
        __syncthreads();
    }
    if (t < 3) g.x[3 * k + t] = red[t][0];
}

// One warp per atom of any group (0.6.0): sum over its groups (group order) of w~ F_group, fixed shuffle tree.
__global__ void groupForceKernel(const GroupParams g, float* __restrict__ forces) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= g.n_rows) return;                        // whole warps leave together
    double acc[3] = {0.0, 0.0, 0.0};
    for (int e = g.row_start[r] + lane; e < g.row_start[r + 1]; e += 32)
        for (int x = 0; x < 3; x++) acc[x] += g.ent_w[e] * g.f[3 * g.ent_g[e] + x];
    for (int h = 16; h > 0; h >>= 1)
        for (int x = 0; x < 3; x++) acc[x] += __shfl_down_sync(kFull, acc[x], h);
    if (lane == 0) {
        const int a = g.row_atom[r];
        for (int x = 0; x < 3; x++) forces[3 * a + x] += (float) acc[x];
    }
}

__global__ void pairForceKernel(const PairParams q, float* __restrict__ forces) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;   // one warp per row
    if (r >= q.n_rows) return;                        // whole warps leave together (blockDim is a multiple of 32)
    double acc[3] = {0.0, 0.0, 0.0};
    for (int e = q.row_start[r] + lane; e < q.row_start[r + 1]; e += 32) {
        const int p = q.ent_pair[e];
        const double d = q.pair_dEds[q.ent_cv[e]] * q.ent_sign[e];
        for (int k = 0; k < 3; k++) acc[k] -= d * q.pair_grad[3 * p + k];
    }
    for (int h = 16; h > 0; h >>= 1)                  // fixed tree: deterministic
        for (int k = 0; k < 3; k++) acc[k] += __shfl_down_sync(0xffffffffu, acc[k], h);
    if (lane == 0) {
        const int a = q.row_atom[r];
        for (int k = 0; k < 3; k++) forces[3 * a + k] += (float) acc[k];
    }
}

__global__ void geomBiasKernel(const float* __restrict__ pos, const GeomParams p, float* __restrict__ forces,
                               double* __restrict__ energy, double* __restrict__ cv_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // shared, not local: a 19.6 KB per-thread stack made CUDA reserve stack x max resident threads of local memory
    // per Context (1.37 GB on a 2080 Ti); one thread runs this kernel, so shared memory is enough (0.3.0)
    // atoms at 0 .. n_unique - 1, group points (0.6.0) at kMaxUnique + g
    __shared__ double x[kMaxUnique + kMaxGroups][3], f[kMaxUnique + kMaxGroups][3];
    for (int u = 0; u < p.n_unique; u++)
        for (int i = 0; i < 3; i++) {
            x[u][i] = (double) pos[3 * p.unique[u] + i];
            f[u][i] = 0.0;
        }
    for (int g = 0; g < p.n_grp; g++)
        for (int i = 0; i < 3; i++) {
            x[kMaxUnique + g][i] = p.grp_x[3 * g + i];
            f[kMaxUnique + g][i] = 0.0;
        }
    __shared__ double s[kMaxCV], g[kMaxCV][4][3];
    for (int c = 0; c < p.n_cv; c++) {
        const int* U = p.cv_u[c];
        const bool pbc = p.cv_pbc[c] != 0;
        for (int a = 0; a < 4; a++)
            for (int i = 0; i < 3; i++) g[c][a][i] = 0.0;
        const int k = p.cv_kind[c];
        if (k == 0) {                                     // distance
            double d[3];
            vec(x, U[0], U[1], pbc, p.box, d);
            const double r = sqrt(dot3(d, d));
            s[c] = r;
            for (int i = 0; i < 3; i++) {
                g[c][1][i] = d[i] / r;
                g[c][0][i] = -d[i] / r;
            }
        } else if (k == 1) {                              // angle at P1
            double r1[3], r2[3], cr[3];
            vec(x, U[1], U[0], pbc, p.box, r1);
            vec(x, U[1], U[2], pbc, p.box, r2);
            cross3(r1, r2, cr);
            const double cn = sqrt(dot3(cr, cr)), cs = dot3(r1, r2);
            const double n1 = dot3(r1, r1), n2 = dot3(r2, r2);
            s[c] = atan2(cn, cs);
            for (int i = 0; i < 3; i++) {                 // dtheta/dr1 = -(r2 - cs r1 / |r1|^2) / |r1 x r2|
                const double d1 = -(r2[i] - cs * r1[i] / n1) / cn;
                const double d2 = -(r1[i] - cs * r2[i] / n2) / cn;
                g[c][0][i] = d1;
                g[c][2][i] = d2;
                g[c][1][i] = -d1 - d2;
            }
        } else if (k == 2) {                              // torsion
            double F[3], G[3], H[3], A[3], B[3], b0[3], b1[3], b2[3], n1[3], n2[3];
            vec(x, U[1], U[0], pbc, p.box, F);            // F = P0 - P1
            vec(x, U[2], U[1], pbc, p.box, G);            // G = P1 - P2
            vec(x, U[2], U[3], pbc, p.box, H);            // H = P3 - P2
            for (int i = 0; i < 3; i++) {
                b0[i] = -F[i];
                b1[i] = -G[i];
                b2[i] = H[i];
            }
            cross3(b0, b1, n1);
            cross3(b1, b2, n2);
            s[c] = atan2(sqrt(dot3(b1, b1)) * dot3(b0, n2), dot3(n1, n2));
            cross3(F, G, A);
            cross3(H, G, B);
            const double A2 = dot3(A, A), B2 = dot3(B, B), Gn = sqrt(dot3(G, G));
            const double fg = dot3(F, G), hg = dot3(H, G);
            for (int i = 0; i < 3; i++) {
                g[c][0][i] = -Gn / A2 * A[i];
                g[c][3][i] = Gn / B2 * B[i];
                g[c][1][i] = Gn / A2 * A[i] + fg / (A2 * Gn) * A[i] - hg / (B2 * Gn) * B[i];
                g[c][2][i] = -Gn / B2 * B[i] - fg / (A2 * Gn) * A[i] + hg / (B2 * Gn) * B[i];
            }
        } else if ((k >= 7 && k <= 10) || k == 12 || k == 13) {   // sum / path / Steinhardt CVs: s precomputed
            s[c] = p.pair_s[c];
        } else if (k == 11) {                             // COMBINE: after every other CV (below)
            s[c] = 0.0;
            continue;
        } else if (k == 6) {                              // xdiff: x(P1) - x(P0), no PBC
            s[c] = x[U[1]][0] - x[U[0]][0];
            g[c][1][0] = 1.0;
            g[c][0][0] = -1.0;
        } else {                                          // position component k - 3
            double q[3] = {x[U[0]][0], x[U[0]][1], x[U[0]][2]};
            if (pbc) mic(q, p.box);
            s[c] = q[k - 3];
            g[c][0][k - 3] = 1.0;
        }
        if (cv_out != nullptr) cv_out[c] = s[c];
    }
    __shared__ double cd[kMaxTerms];                      // COMBINE rows: wrapped argument
    for (int r = 0; r < p.n_comb; r++) {
        double d = s[p.comb_arg[r]] - p.comb_off[r];
        const double per = p.comb_period[r];
        if (per > 0) {
            const double y = d + 0.5 * per;
            d = y - floor(y / per) * per - 0.5 * per;
        }
        cd[r] = d;
        s[p.comb_cv[r]] += p.comb_coef[r] * pow(d, p.comb_pow[r]);
    }
    if (cv_out != nullptr)
        for (int c = 0; c < p.n_cv; c++)
            if (p.cv_kind[c] == 11) cv_out[c] = s[c];
    __shared__ double dEds[kMaxCV];
    for (int c = 0; c < p.n_cv; c++) dEds[c] = 0.0;
    double e = 0.0;
    for (int t = 0; t < p.n_terms; t++) {
        const int c = p.term_cv[t];
        double d = s[c] - p.term_at[t];
        const double per = p.term_period[t];
        if (per > 0) {
            const double y = d + 0.5 * per;
            d = y - floor(y / per) * per - 0.5 * per;
        }
        const double kap = p.term_kappa[t];
        if (p.term_kind[t] == 0) {
            e += 0.5 * kap * d * d;
            dEds[c] += kap * d;
        } else if (p.term_kind[t] == 1) {
            const double v = (d + p.term_offset[t]) / p.term_eps[t];
            if (v > 0) {
                e += kap * pow(v, p.term_exp[t]);
                dEds[c] += kap * p.term_exp[t] * pow(v, p.term_exp[t] - 1.0) / p.term_eps[t];
            }
        } else {
            const double l = (d - p.term_offset[t]) / p.term_eps[t];
            if (l < 0) {
                e += kap * pow(-l, p.term_exp[t]);
                dEds[c] += -kap * p.term_exp[t] * pow(-l, p.term_exp[t] - 1.0) / p.term_eps[t];
            }
        }
    }
    for (int q = 0; q < p.n_springs; q++) {
        double d = s[p.spring_a[q]] - s[p.spring_b[q]];
        const double per = p.spring_period[q];
        if (per > 0) {
            const double y = d + 0.5 * per;
            d = y - floor(y / per) * per - 0.5 * per;
        }
        e += 0.5 * p.spring_kappa[q] * d * d;
        dEds[p.spring_a[q]] += p.spring_kappa[q] * d;
        dEds[p.spring_b[q]] -= p.spring_kappa[q] * d;
    }
    if (p.table_dim > 0) {
        double loc[3] = {0, 0, 0}, h[3] = {1, 1, 1}, dtds[3] = {1, 1, 1};
        int cell[3] = {0, 0, 0};
        for (int a = 0; a < p.table_dim; a++) {
            const double mn = p.table_min[a], mx = p.table_max[a], sv = s[p.table_cv[a]];
            double t;
            if (p.table_periodic) {
                const double P = mx - mn;
                t = mn + ((sv - mn) - floor((sv - mn) / P) * P);
            } else {
                t = sv < p.table_lo[a] ? p.table_lo[a] : (sv > p.table_hi[a] ? p.table_hi[a] : sv);
                dtds[a] = (sv > p.table_lo[a] && sv < p.table_hi[a]) ? 1.0 : 0.0;
            }
            h[a] = (mx - mn) / (p.table_n[a] - 1);
            int i = (int) floor((t - mn) / h[a]);
            i = i < 0 ? 0 : (i > p.table_n[a] - 2 ? p.table_n[a] - 2 : i);
            cell[a] = i;
            loc[a] = (t - (mn + i * h[a])) / h[a];
        }
        double f = 0.0, df[3] = {0, 0, 0};
        if (p.table_dim == 1) {
            const int n = p.table_n[0], i = cell[0];
            const double* y = p.table;
            const double* y2 = p.table + n;
            const double b = loc[0], a = 1.0 - b, hh = h[0];
            f = a * y[i] + b * y[i + 1] + ((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * hh * hh / 6.0;
            df[0] = (y[i + 1] - y[i]) / hh + (-(3 * a * a - 1) * y2[i] + (3 * b * b - 1) * y2[i + 1]) * hh / 6.0;
        } else if (p.table_dim == 2) {
            const double* c = p.table + 16 * (cell[0] + (p.table_n[0] - 1) * cell[1]);
            const double t = loc[0], u = loc[1];
            double tp[4] = {1, t, t * t, t * t * t}, up[4] = {1, u, u * u, u * u * u};
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) {
                    const double cc = c[4 * a + b];
                    f += cc * tp[a] * up[b];
                    if (a > 0) df[0] += cc * a * tp[a - 1] * up[b];
                    if (b > 0) df[1] += cc * b * tp[a] * up[b - 1];
                }
            df[0] /= h[0];
            df[1] /= h[1];
        } else {
            const double* c = p.table + 64 * (cell[0] + (p.table_n[0] - 1) * (cell[1] + (p.table_n[1] - 1) * cell[2]));
            const double t = loc[0], u = loc[1], w = loc[2];
            double tp[4] = {1, t, t * t, t * t * t}, up[4] = {1, u, u * u, u * u * u}, wp[4] = {1, w, w * w, w * w * w};
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                    for (int k = 0; k < 4; k++) {
                        const double cc = c[a + 4 * b + 16 * k];
                        f += cc * tp[a] * up[b] * wp[k];
                        if (a > 0) df[0] += cc * a * tp[a - 1] * up[b] * wp[k];
                        if (b > 0) df[1] += cc * b * tp[a] * up[b - 1] * wp[k];
                        if (k > 0) df[2] += cc * k * tp[a] * up[b] * wp[k - 1];
                    }
            for (int a = 0; a < 3; a++) df[a] /= h[a];
        }
        e += f;
        for (int a = 0; a < p.table_dim; a++) dEds[p.table_cv[a]] += df[a] * dtds[a];
    }
    if (p.n_pb > 0) {                                     // 0.8.7: PBMetaD combiner (docs/design_pbmetad_molink.md §1)
        double v[kMaxCV], dv[kMaxCV];
        for (int q = 0; q < p.n_pb; q++) {
            const double mn = p.pb_min[q], mx = p.pb_max[q], sv = s[p.pb_cv[q]];
            double t, dtds = 1.0;
            if (p.pb_periodic[q]) {
                const double P = mx - mn;
                t = mn + ((sv - mn) - floor((sv - mn) / P) * P);
            } else {
                t = sv < p.pb_lo[q] ? p.pb_lo[q] : (sv > p.pb_hi[q] ? p.pb_hi[q] : sv);
                dtds = (sv > p.pb_lo[q] && sv < p.pb_hi[q]) ? 1.0 : 0.0;
            }
            const int n = p.pb_n[q];
            const double hh = (mx - mn) / (n - 1);
            int i = (int) floor((t - mn) / hh);
            i = i < 0 ? 0 : (i > n - 2 ? n - 2 : i);
            const double b = (t - (mn + i * hh)) / hh, a = 1.0 - b;
            const double* y = p.table + p.pb_off[q];
            const double* y2 = y + n;
            v[q] = a * y[i] + b * y[i + 1] + ((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * hh * hh / 6.0;
            dv[q] = ((y[i + 1] - y[i]) / hh + (-(3 * a * a - 1) * y2[i] + (3 * b * b - 1) * y2[i + 1]) * hh / 6.0) * dtds;
        }
        double B = v[0];
        for (int q = 1; q < p.n_pb; q++) B = v[q] < B ? v[q] : B;
        double E = 0.0;
        for (int q = 0; q < p.n_pb; q++) {
            v[q] = exp((B - v[q]) / p.pb_kbt);           // v now holds the unnormalised weights
            E += v[q];
        }
        e += B - p.pb_kbt * log(E / p.n_pb);
        for (int q = 0; q < p.n_pb; q++) dEds[p.pb_cv[q]] += v[q] / E * dv[q];
    }
    for (int r = 0; r < p.n_comb; r++)                    // COMBINE: chain rule to the arguments
        dEds[p.comb_arg[r]] += dEds[p.comb_cv[r]] * p.comb_coef[r] * p.comb_pow[r] * pow(cd[r], p.comb_pow[r] - 1.0);
    if (p.pair_dEds != nullptr)
        for (int c = 0; c < p.n_cv; c++)
            if ((p.cv_kind[c] >= 7 && p.cv_kind[c] <= 10) || p.cv_kind[c] == 12 || p.cv_kind[c] == 13)
                p.pair_dEds[c] = dEds[c];
    for (int c = 0; c < p.n_cv; c++)
        for (int a = 0; a < 4; a++) {
            const int u = p.cv_u[c][a];
            if (u < 0) continue;
            for (int i = 0; i < 3; i++) f[u][i] -= dEds[c] * g[c][a][i];
        }
    for (int u = 0; u < p.n_unique; u++)
        for (int i = 0; i < 3; i++) forces[3 * p.unique[u] + i] = (float) f[u][i];
    for (int g = 0; g < p.n_grp; g++)                      // forces on group points, spread by groupForceKernel
        for (int i = 0; i < 3; i++) p.grp_f[3 * g + i] = f[kMaxUnique + g][i];
    *energy = e;
}

thread_local std::string g_create_error;

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
};

struct GeomModule {
    std::mutex mu;
    int n_atoms = 0;
    GeomParams p;                         // static part filled at create; kappa / at filled at enqueue
    std::vector<int> term_kappa_slot, term_at_slot, spring_kappa_slot;
    size_t table_len = 0;                 // doubles expected in `tables` (0: no table)
    std::vector<std::string> global_names;
    bool any_pbc = false;
    std::string describe_json, last_error;
    bool bound = false;
    Slot pos, forces, energy, globals, box, cv, tables, nb_pairs, nb_counts;
    // 0.7.0: the runtime's neighbor lists (create JSON "neighbor_lists", in order) and which hydration CVs use one
    std::vector<std::string> nl_name;
    std::vector<double> nl_dmax;
    std::vector<int> nl_na, nl_nb;
    int n_list_cv = 0;                    // hydration CVs in list mode
    void* d_hmask = nullptr;
    // pair CVs (kind 7): host arrays built at create, copied to the device once at the first enqueue
    PairParams q;                         // static part; device pointers set by ensure_device
    std::vector<int> h_int;               // pair_i, pair_j, pair_cv, row_atom, row_start, ent_pair, ent_sign, pcv_first, pcv_index
    std::vector<double> h_pair_w;
    std::vector<double> h_ss_ref;
    std::vector<double> h_msd;            // RMSD CVs: centred reference (3 per atom), align weights, displace weights
    int n_msd_atoms = 0;
    size_t hyd_gpart_len = 0;             // doubles of PairParams::hyd_gpart (0.5.0)
    size_t off_int[34] = {0};
    int n_st_list = 0;                    // Steinhardt CVs in list mode (0.8.3)
    long long st_mask_words = 0;
    void* d_smask = nullptr;
    void* d_sfacc = nullptr;                // 0.8.5: Steinhardt fixed-point forces
    size_t st_len = 0;                    // doubles of PairParams::st_q + st_sum (0.8.2)
    size_t path_coef_len = 0;             // doubles of PairParams::path_coef (0.8.0)
    void* d_int = nullptr;
    void* d_dbl = nullptr;                // pair_w, pair_val, pair_grad, pair_s, pair_dEds
    // group points (0.6.0): host arrays built at create, copied once at the first enqueue
    GroupParams gq;
    std::vector<int> g_first, g_atoms, g_row_atom, g_row_start, g_ent_g;
    std::vector<double> g_w, g_ent_w;
    void* d_gint = nullptr;
    void* d_gdbl = nullptr;               // w, ent_w, x (3 per group), f (3 per group)
    ~GeomModule() {                       // module lifetime = the Context's; errors here have nowhere to go
        if (d_int) cudaFree(d_int);
        if (d_dbl) cudaFree(d_dbl);
        if (d_gint) cudaFree(d_gint);
        if (d_gdbl) cudaFree(d_gdbl);
        if (d_hmask) cudaFree(d_hmask);
        if (d_smask) cudaFree(d_smask);
        if (d_sfacc) cudaFree(d_sfacc);
    }
};

GeomModule* as_state(const molink_module* m) { return reinterpret_cast<GeomModule*>(const_cast<molink_module*>(m)); }

size_t skip_space(const std::string& s, size_t p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return p;
}

size_t find_key(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    for (size_t p = s.find(k); p != std::string::npos; p = s.find(k, p + 1)) {
        const size_t q = skip_space(s, p + k.size());
        if (q < s.size() && s[q] == ':') return q + 1;
    }
    return std::string::npos;
}

std::string enclosed(const std::string& s, size_t p, char open, char close) {
    p = skip_space(s, p);
    if (p >= s.size() || s[p] != open) return "";
    int depth = 0;
    bool in_string = false;
    for (size_t q = p; q < s.size(); ++q) {
        const char c = s[q];
        if (in_string) {
            if (c == '\\') ++q;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == open) {
            ++depth;
        } else if (c == close && --depth == 0) {
            return s.substr(p, q - p + 1);
        }
    }
    return "";
}

bool integer_member(const std::string& s, const char* key, long& v) {
    const size_t p = find_key(s, key);
    if (p == std::string::npos) return false;
    const size_t q = skip_space(s, p);
    char* end = nullptr;
    v = std::strtol(s.c_str() + q, &end, 10);
    return end != s.c_str() + q;
}

// A flat numeric list "key": [n, n, ...]; returns "" or the reason.
std::string number_list(const std::string& s, const char* key, std::vector<double>& out) {
    const size_t p = find_key(s, key);
    if (p == std::string::npos) return std::string("config has no \"") + key + "\"";
    const std::string l = enclosed(s, p, '[', ']');
    if (l.size() < 2) return std::string("config \"") + key + "\" is not a list";
    const char* c = l.c_str() + 1;
    const char* end = l.c_str() + l.size() - 1;
    while (c < end) {
        while (c < end && (std::isspace(static_cast<unsigned char>(*c)) || *c == ',')) ++c;
        if (c >= end) break;
        char* e = nullptr;
        const double v = std::strtod(c, &e);
        if (e == c) return std::string("config \"") + key + "\" must hold numbers only";
        out.push_back(v);
        c = e;
    }
    return "";
}

// As number_list, but a missing key gives an empty list.
std::string optional_list(const std::string& s, const char* key, std::vector<double>& out) {
    if (find_key(s, key) == std::string::npos) return "";
    return number_list(s, key, out);
}

std::string string_list(const std::string& list, std::vector<std::string>& names) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] != '"') continue;
        const size_t e = list.find('"', i + 1);
        if (e == std::string::npos) return "unterminated name";
        names.push_back(list.substr(i + 1, e - i - 1));
        i = e;
    }
    return "";
}

// Sum CVs (0.3.0): kind 7 pair sums and kind 8 secondary structure (DRMSD). Validate; pairs: canonicalise (i < j),
// sort by CV, pad per CV to a multiple of kReduceThreads; segments: sort by CV; build the per-atom force rows.
std::string parse_pairs(const std::string& config, GeomModule* s) {
    GeomParams& P = s->p;
    PairParams& Q = s->q;
    std::memset(&Q, 0, sizeof(Q));
    std::vector<double> pi, pj, pc, pw, qcv, qr0, qnn, qcs, qce;
    std::vector<double> scv, salpha, sr0, sd0, snn, smm, sbond, scut, sref, sgcv, sgat, stype;
    std::vector<double> mcv, mopt, msq, mwhole, mn, mat, mref, mal, mdi;
    std::vector<double> hcv, hon, hoff, hnw, hnl, hsolv, hsolu, hlist;
    std::vector<double> tcv, tblk, tlam, tz, bn, bnf, bwhole, bat, bref, bal, bdi;
    std::vector<double> qcv_, ql, qr0_, qnn_, qst, qen, qna, qnb, qcen, qnei, qlist;
    std::vector<double> qloc, qlr0, qlnn, qlst, qlen;   // 0.8.4: LOCAL_Q (optional; absent = no LOCAL CV)
    const char* keys[] = {"pair_i", "pair_j", "pair_cv", "pair_w", "pcv_cv", "pcv_r0", "pcv_nn", "pcv_cut_start",
                          "pcv_cut_end", "ss_cv", "ss_alpha", "ss_r0", "ss_d0", "ss_nn", "ss_mm", "ss_bond", "ss_cut",
                          "ss_ref", "ss_seg_cv", "ss_seg_atoms", "msd_cv", "msd_optimal", "msd_squared", "msd_whole",
                          "msd_n", "msd_atoms", "msd_ref", "msd_align", "msd_displace", "hyd_cv", "hyd_r_on",
                          "hyd_r_off", "hyd_nw", "hyd_nl", "hyd_solvent", "hyd_solute", "hyd_list", "path_cv", "path_blk",
                          "path_lambda", "path_z", "pblk_n", "pblk_nf", "pblk_whole", "pblk_atoms", "pblk_ref",
                          "pblk_align", "pblk_displace", "ss_type", "st_cv", "st_l", "st_r0", "st_nn", "st_start",
                          "st_end", "st_na", "st_nb", "st_centres", "st_neigh", "st_list", "st_local", "st_lr0",
                          "st_lnn", "st_lstart", "st_lend"};
    std::vector<double>* lists[] = {&pi, &pj, &pc, &pw, &qcv, &qr0, &qnn, &qcs, &qce, &scv, &salpha, &sr0, &sd0,
                                    &snn, &smm, &sbond, &scut, &sref, &sgcv, &sgat, &mcv, &mopt, &msq, &mwhole, &mn,
                                    &mat, &mref, &mal, &mdi, &hcv, &hon, &hoff, &hnw, &hnl, &hsolv, &hsolu, &hlist,
                                    &tcv, &tblk, &tlam, &tz, &bn, &bnf, &bwhole, &bat, &bref, &bal, &bdi, &stype,
                                    &qcv_, &ql, &qr0_, &qnn_, &qst, &qen, &qna, &qnb, &qcen, &qnei, &qlist,
                                    &qloc, &qlr0, &qlnn, &qlst, &qlen};
    static_assert(sizeof(keys) / sizeof(keys[0]) == sizeof(lists) / sizeof(lists[0]), "keys / lists");
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const std::string pr = optional_list(config, keys[i], *lists[i]);
        if (!pr.empty()) return pr;
    }
    for (auto* l : {&pj, &pc, &pw})
        if (l->size() != pi.size()) return "every pair_* list must hold one entry per pair";
    for (auto* l : {&qr0, &qnn, &qcs, &qce})
        if (l->size() != qcv.size()) return "every pcv_* list must hold one entry per pair CV";
    for (auto* l : {&salpha, &sr0, &sd0, &snn, &smm, &sbond, &scut})
        if (l->size() != scv.size()) return "every ss_* list (except ss_ref, ss_seg_*) must hold one entry per SS CV";
    if (sref.size() != 90 * scv.size()) return "ss_ref must hold 90 numbers (30 atoms x 3, nm) per SS CV";
    if (stype.empty()) stype.assign(scv.size(), 0.0);           // 0.8.1: absent = all drmsd
    if (stype.size() != scv.size()) return "ss_type must hold one entry per SS CV (0 drmsd, 1 optimal, 2 simple)";
    if (sgat.size() != 30 * sgcv.size()) return "ss_seg_atoms must hold 30 atoms per segment";
    for (auto* l : {&mopt, &msq, &mwhole, &mn})
        if (l->size() != mcv.size()) return "every msd_* list (except msd_atoms / msd_ref / msd_align / msd_displace) "
                                            "must hold one entry per RMSD CV";
    const int n_cv = P.n_cv, n_pcv = static_cast<int>(qcv.size()), n_ss = static_cast<int>(scv.size());
    const int n_msd = static_cast<int>(mcv.size());
    std::vector<int> pcv_of(n_cv, -1), ss_of(n_cv, -1), msd_of(n_cv, -1);
    for (int k = 0; k < n_pcv; k++) {
        const int c = static_cast<int>(qcv[k]);
        const std::string where = "pair CV " + std::to_string(k) + ": ";
        if (qcv[k] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 7) return where + "pcv_cv must index a CV of kind 7";
        if (pcv_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in pcv_cv";
        pcv_of[c] = k;
        if (!(std::isfinite(qr0[k]) && qr0[k] > 0)) return where + "r0 must be finite and > 0";
        const int nn = static_cast<int>(qnn[k]);
        if (qnn[k] != nn || nn < 2 || nn % 2) return where + "nn must be an even integer >= 2";
        const double cs = qcs[k], ce = qce[k];
        if (ce == 0) {
            if (cs != 0) return where + "pcv_cut_start must be 0 when pcv_cut_end is 0 (no cutoff)";
        } else if (!(std::isfinite(cs) && std::isfinite(ce) && cs >= 0 && ce > cs)) {
            return where + "need 0 <= pcv_cut_start < pcv_cut_end";
        }
        Q.cv_r02[c] = qr0[k] * qr0[k];
        Q.cv_m[c] = nn / 2;
        Q.cv_cut[c] = ce > 0 ? 1 : 0;
        Q.cv_start2[c] = cs * cs;
        Q.cv_end2[c] = ce * ce;
        Q.cv_pbc[c] = P.cv_pbc[c];
    }
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 7 && pcv_of[c] < 0) return "CV " + std::to_string(c) + " (kind 7) has no pcv_* entry";
    // secondary-structure CVs: drmsd pairs (reference distance > bond length) and each local atom's pair list
    std::vector<int> ss_pi, ss_pj, ap_start, ap_pair, ap_sign;
    std::vector<double> ss_ref, ss_xref;                    // drmsd reference distances; centred references (0.8.1)
    for (int k = 0; k < n_ss; k++) {
        const int c = static_cast<int>(scv[k]);
        const std::string where = "SS CV " + std::to_string(k) + ": ";
        if (scv[k] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 8) return where + "ss_cv must index a CV of kind 8";
        if (ss_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in ss_cv";
        ss_of[c] = k;
        const int nn = static_cast<int>(snn[k]), mm = static_cast<int>(smm[k]);
        if (snn[k] != nn || smm[k] != mm || nn < 1 || mm <= nn) return where + "need integers 1 <= nn < mm";
        if (!(std::isfinite(sr0[k]) && sr0[k] > 0)) return where + "r0 must be finite and > 0";
        if (!std::isfinite(sd0[k])) return where + "d0 must be finite";
        if (!(std::isfinite(sbond[k]) && sbond[k] >= 0)) return where + "bond length must be finite and >= 0";
        if (!(std::isfinite(scut[k]) && scut[k] >= 0)) return where + "strands cutoff must be finite and >= 0 (0 = off)";
        if (salpha[k] != 0 && salpha[k] != 1) return where + "ss_alpha must be 0 (antibeta) or 1 (alpha)";
        if (stype[k] != 0 && stype[k] != 1 && stype[k] != 2) return where + "ss_type must be 0 (drmsd), 1 (optimal) or 2 (simple)";
        const double* R = sref.data() + 90 * k;
        for (int a = 0; a < 90; a++)
            if (!std::isfinite(R[a])) return where + "ss_ref must be finite";
        Q.ss_alpha[c] = salpha[k] != 0 ? 1 : 0;
        Q.ss_type[c] = static_cast<int>(stype[k]);
        if (Q.ss_type[c] == 0) Q.ss_any_drmsd = 1; else Q.ss_any_rmsd = 1;
        {                                                   // reference centred with the mean (rmsd.segment_msd)
            double cen[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < 30; i++)
                for (int x = 0; x < 3; x++) cen[x] += R[3 * i + x];
            for (int x = 0; x < 3; x++) cen[x] /= 30.0;
            Q.ss_xoff[c] = static_cast<int>(ss_xref.size());    // relative; made absolute after the loop
            for (int i = 0; i < 30; i++)
                for (int x = 0; x < 3; x++) ss_xref.push_back(R[3 * i + x] - cen[x]);
        }
        Q.ss_nn[c] = nn;
        Q.ss_mm[c] = mm;
        Q.ss_r0[c] = sr0[k];
        Q.ss_d0[c] = sd0[k];
        Q.ss_cut2[c] = scut[k] * scut[k];
        Q.cv_pbc[c] = P.cv_pbc[c];
        Q.ss_poff[c] = static_cast<int>(ss_pi.size());
        for (int i = 0; i < 30; i++)
            for (int j = i + 1; j < 30; j++) {
                double d2 = 0;
                for (int x = 0; x < 3; x++) d2 += (R[3 * i + x] - R[3 * j + x]) * (R[3 * i + x] - R[3 * j + x]);
                const double d = std::sqrt(d2);
                if (d > sbond[k]) {
                    ss_pi.push_back(i);
                    ss_pj.push_back(j);
                    ss_ref.push_back(d);
                }
            }
        Q.ss_np[c] = static_cast<int>(ss_pi.size()) - Q.ss_poff[c];
        if (Q.ss_np[c] < 1) return where + "no drmsd pair is farther than the bond length";
        Q.ss_apoff[c] = static_cast<int>(ap_start.size());
        for (int a = 0; a < 30; a++) {
            ap_start.push_back(static_cast<int>(ap_pair.size()));
            for (int p = 0; p < Q.ss_np[c]; p++) {
                if (ss_pi[Q.ss_poff[c] + p] == a) { ap_pair.push_back(p); ap_sign.push_back(+1); }
                if (ss_pj[Q.ss_poff[c] + p] == a) { ap_pair.push_back(p); ap_sign.push_back(-1); }
            }
        }
        ap_start.push_back(static_cast<int>(ap_pair.size()));
    }
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 8 && ss_of[c] < 0) return "CV " + std::to_string(c) + " (kind 8) has no ss_* entry";
    for (int k = 0; k < n_ss; k++) Q.ss_xoff[static_cast<int>(scv[k])] += static_cast<int>(ss_ref.size());
    ss_ref.insert(ss_ref.end(), ss_xref.begin(), ss_xref.end());
    // RMSD CVs (kind 9, 0.4.0): weights normalised (PLUMED setAlign / setDisplace), reference centred with the align
    // weights, atoms checked
    std::vector<int> m_first(1, 0), m_atoms, m_cv, m_flag;
    std::vector<double> m_ref, m_wa, m_wd;
    {
        size_t tot = 0;
        for (int k = 0; k < n_msd; k++) {
            const long nk = static_cast<long>(mn[k]);
            if (mn[k] != nk || nk < 1) return "RMSD CV " + std::to_string(k) + ": msd_n must be an integer >= 1";
            tot += static_cast<size_t>(nk);
        }
        if (mat.size() != tot || mal.size() != tot || mdi.size() != tot)
            return "msd_atoms, msd_align and msd_displace must hold one entry per atom (sum of msd_n = " +
                   std::to_string(tot) + ")";
        if (mref.size() != 3 * tot) return "msd_ref must hold 3 numbers per atom (nm)";
    }
    for (int k = 0; k < n_msd; k++) {
        const int c = static_cast<int>(mcv[k]);
        const std::string where = "RMSD CV " + std::to_string(k) + ": ";
        if (mcv[k] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 9) return where + "msd_cv must index a CV of kind 9";
        if (msd_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in msd_cv";
        msd_of[c] = k;
        for (double f : {mopt[k], msq[k]})
            if (f != 0 && f != 1) return where + "msd_optimal / msd_squared must be 0 or 1";
        if (mwhole[k] != 0 && mwhole[k] != 1 && mwhole[k] != 2)
            return where + "msd_whole must be 0 (none), 1 (chaining) or 2 (against the first atom)";
        if (mwhole[k] != 0 && !P.cv_pbc[c]) return where + "msd_whole needs cv_pbc 1 (the box)";
        const int a0 = m_first.back(), nk = static_cast<int>(mn[k]);
        std::vector<double> wa(mal.begin() + a0, mal.begin() + a0 + nk), wd(mdi.begin() + a0, mdi.begin() + a0 + nk);
        for (int i = 0; i < nk; i++) {
            const double v = mat[a0 + i];
            const long at = static_cast<long>(v);
            if (v != at || at < 0 || at >= s->n_atoms)
                return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
            if (!std::isfinite(wa[i]) || !std::isfinite(wd[i])) return where + "weights must be finite";
            for (int x = 0; x < 3; x++)
                if (!std::isfinite(mref[3 * (a0 + i) + x])) return where + "msd_ref must be finite";
            m_atoms.push_back(static_cast<int>(at));
        }
        for (auto* w : {&wa, &wd}) {
            double sum = 0.0;
            for (double x : *w) sum += x;
            for (double& x : *w) x = sum > std::numeric_limits<double>::epsilon() ? x / sum : 1.0 / nk;
        }
        double cen[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < nk; i++)
            for (int x = 0; x < 3; x++) cen[x] += wa[i] * mref[3 * (a0 + i) + x];
        for (int i = 0; i < nk; i++)
            for (int x = 0; x < 3; x++) m_ref.push_back(mref[3 * (a0 + i) + x] - cen[x]);
        m_wa.insert(m_wa.end(), wa.begin(), wa.end());
        m_wd.insert(m_wd.end(), wd.begin(), wd.end());
        m_first.push_back(a0 + nk);
        m_cv.push_back(c);
        const int opt = mopt[k] != 0 ? 1 : 0;
        m_flag.insert(m_flag.end(), {opt, msq[k] != 0 ? 1 : 0, static_cast<int>(mwhole[k]), (opt && wa != wd) ? 1 : 0});
        Q.cv_pbc[c] = P.cv_pbc[c];
    }
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 9 && msd_of[c] < 0) return "CV " + std::to_string(c) + " (kind 9) has no msd_* entry";
    // PATHMSD (kind 12, 0.8.0): each block's frames become MSD entries after the RMSD entries (OPTIMAL, squared, the
    // block's chaining flag, weights normalised and reference centred as for RMSD); path CVs point at their block
    const int n_path = static_cast<int>(tcv.size()), n_blk = static_cast<int>(bn.size());
    for (auto* l : {&tblk, &tlam, &tz})
        if (l->size() != tcv.size()) return "every path_* list must hold one entry per path CV";
    for (auto* l : {&bnf, &bwhole})
        if (l->size() != bn.size()) return "pblk_n, pblk_nf and pblk_whole must hold one entry per path block";
    std::vector<int> blk_e0(n_blk, 0), blk_nf(n_blk, 0), blk_used(n_blk, 0), path_of(n_cv, -1);
    {
        size_t at_tot = 0, fr_tot = 0;
        for (int b = 0; b < n_blk; b++) {
            const long nb = static_cast<long>(bn[b]), fb = static_cast<long>(bnf[b]);
            const std::string where = "path block " + std::to_string(b) + ": ";
            if (bn[b] != nb || nb < 1) return where + "pblk_n must be an integer >= 1";
            if (bnf[b] != fb || fb < 1) return where + "pblk_nf must be an integer >= 1";
            if (bwhole[b] != 0 && bwhole[b] != 1) return where + "pblk_whole must be 0 or 1";
            at_tot += static_cast<size_t>(nb);
            fr_tot += static_cast<size_t>(nb * fb);
        }
        if (bat.size() != at_tot) return "pblk_atoms must hold pblk_n atoms per block (sum " + std::to_string(at_tot) + ")";
        if (bal.size() != fr_tot || bdi.size() != fr_tot)
            return "pblk_align and pblk_displace must hold pblk_nf x pblk_n weights per block (sum " +
                   std::to_string(fr_tot) + ")";
        if (bref.size() != 3 * fr_tot) return "pblk_ref must hold pblk_nf x pblk_n x 3 numbers per block (nm)";
    }
    {
        size_t a_off = 0, f_off = 0;
        for (int b = 0; b < n_blk; b++) {
            const int nb = static_cast<int>(bn[b]), fb = static_cast<int>(bnf[b]);
            const std::string where = "path block " + std::to_string(b) + ": ";
            std::vector<int> at(nb);
            for (int i = 0; i < nb; i++) {
                const double v = bat[a_off + i];
                const long a = static_cast<long>(v);
                if (v != a || a < 0 || a >= s->n_atoms)
                    return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
                at[i] = static_cast<int>(a);
            }
            blk_e0[b] = static_cast<int>(m_cv.size());
            blk_nf[b] = fb;
            for (int f = 0; f < fb; f++) {
                const size_t o = f_off + static_cast<size_t>(f) * nb;
                std::vector<double> wa(bal.begin() + o, bal.begin() + o + nb), wd(bdi.begin() + o, bdi.begin() + o + nb);
                for (int i = 0; i < nb; i++) {
                    if (!std::isfinite(wa[i]) || !std::isfinite(wd[i])) return where + "weights must be finite";
                    for (int x = 0; x < 3; x++)
                        if (!std::isfinite(bref[3 * (o + i) + x])) return where + "pblk_ref must be finite";
                }
                for (auto* w : {&wa, &wd}) {
                    double sum = 0.0;
                    for (double x : *w) sum += x;
                    for (double& x : *w) x = sum > std::numeric_limits<double>::epsilon() ? x / sum : 1.0 / nb;
                }
                double cen[3] = {0.0, 0.0, 0.0};
                for (int i = 0; i < nb; i++)
                    for (int x = 0; x < 3; x++) cen[x] += wa[i] * bref[3 * (o + i) + x];
                for (int i = 0; i < nb; i++)
                    for (int x = 0; x < 3; x++) m_ref.push_back(bref[3 * (o + i) + x] - cen[x]);
                m_wa.insert(m_wa.end(), wa.begin(), wa.end());
                m_wd.insert(m_wd.end(), wd.begin(), wd.end());
                m_atoms.insert(m_atoms.end(), at.begin(), at.end());
                m_first.push_back(m_first.back() + nb);
                m_cv.push_back(-1);
                m_flag.insert(m_flag.end(), {1, 1, static_cast<int>(bwhole[b]), wa != wd ? 1 : 0});
            }
            a_off += static_cast<size_t>(nb);
            f_off += static_cast<size_t>(nb) * fb;
        }
    }
    int coff = 0;
    for (int r = 0; r < n_path; r++) {
        const int c = static_cast<int>(tcv[r]), b = static_cast<int>(tblk[r]);
        const std::string where = "path CV " + std::to_string(r) + ": ";
        if (tcv[r] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 12) return where + "path_cv must index a CV of kind 12";
        if (path_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in path_cv";
        path_of[c] = r;
        if (tblk[r] != b || b < 0 || b >= n_blk) return where + "path_blk must index a path block";
        if (!(std::isfinite(tlam[r]) && tlam[r] > 0)) return where + "path_lambda must be finite and > 0 (1/nm^2)";
        if (tz[r] != 0 && tz[r] != 1) return where + "path_z must be 0 (s) or 1 (z)";
        if (bwhole[b] != 0 && !P.cv_pbc[c]) return where + "its block has pblk_whole 1, which needs cv_pbc 1 (the box)";
        blk_used[b] = 1;
        Q.path_cv[r] = c;
        Q.path_e0[r] = blk_e0[b];
        Q.path_nf[r] = blk_nf[b];
        Q.path_z[r] = tz[r] != 0 ? 1 : 0;
        Q.path_lam[r] = tlam[r];
        Q.path_coff[r] = coff;
        coff += blk_nf[b];
        Q.cv_pbc[c] = P.cv_pbc[c];
    }
    for (int b = 0; b < n_blk; b++)
        if (!blk_used[b]) return "path block " + std::to_string(b) + " is not used by any path CV";
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 12 && path_of[c] < 0) return "CV " + std::to_string(c) + " (kind 12) has no path_* entry";
    // Steinhardt q4 / q6 (kind 13, 0.8.2): per-CV switch and groups; N-scaled derivative polynomials on the host
    const int n_st = static_cast<int>(qcv_.size());
    std::vector<int> st_of(n_cv, -1), st_cen, st_nei, st_ck, st_nk, st_map;
    if (qlist.empty()) qlist.assign(qcv_.size(), 0.0);            // 0.8.3: absent = all pairs
    if (qlist.size() != qcv_.size()) return "st_list must hold one entry per Steinhardt CV (0 all pairs, 1 neighbor list)";
    if (qloc.empty())                                             // 0.8.4: absent = no LOCAL_Q CV
        for (auto* l : {&qloc, &qlr0, &qlnn, &qlst, &qlen}) l->assign(qcv_.size(), 0.0);
    for (auto* l : {&ql, &qr0_, &qnn_, &qst, &qen, &qna, &qnb, &qloc, &qlr0, &qlnn, &qlst, &qlen})
        if (l->size() != qcv_.size()) return "every st_* list (except st_centres / st_neigh) must hold one entry per Steinhardt CV";
    {
        size_t ca = 0, cb = 0;
        for (int k = 0; k < n_st; k++) {
            const long na = static_cast<long>(qna[k]), nb = static_cast<long>(qnb[k]);
            if (qna[k] != na || qnb[k] != nb || na < 1 || nb < 1)
                return "Steinhardt CV " + std::to_string(k) + ": st_na / st_nb must be integers >= 1";
            ca += static_cast<size_t>(na);
            cb += static_cast<size_t>(nb);
        }
        if (qcen.size() != ca || qnei.size() != cb)
            return "st_centres / st_neigh must hold st_na / st_nb atoms per Steinhardt CV (sums " + std::to_string(ca) +
                   " / " + std::to_string(cb) + ")";
    }
    Q.st_cfirst[0] = Q.st_nfirst[0] = 0;
    for (int k = 0; k < n_st; k++) {
        const int c = static_cast<int>(qcv_[k]);
        const std::string where = "Steinhardt CV " + std::to_string(k) + ": ";
        if (qcv_[k] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 13) return where + "st_cv must index a CV of kind 13";
        if (st_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in st_cv";
        st_of[c] = k;
        if (ql[k] != 4 && ql[k] != 6) return where + "st_l must be 4 or 6";
        const int nn = static_cast<int>(qnn_[k]);
        if (qnn_[k] != nn || nn < 2 || nn % 2) return where + "st_nn must be an even integer >= 2";
        if (!(std::isfinite(qr0_[k]) && qr0_[k] > 0)) return where + "st_r0 must be finite and > 0";
        if (!(std::isfinite(qst[k]) && std::isfinite(qen[k]) && 0 <= qst[k] && qst[k] < qen[k]))
            return where + "need finite 0 <= st_start < st_end (nm)";
        const int na = static_cast<int>(qna[k]), nb = static_cast<int>(qnb[k]);
        std::vector<int> ga, gb;
        for (int g = 0; g < 2; g++) {
            const std::vector<double>& src = g == 0 ? qcen : qnei;
            const int off = g == 0 ? Q.st_cfirst[k] : Q.st_nfirst[k], cnt = g == 0 ? na : nb;
            std::vector<int>& dst = g == 0 ? ga : gb;
            for (int a = 0; a < cnt; a++) {
                const double v = src[off + a];
                const long at = static_cast<long>(v);
                if (v != at || at < 0 || at >= s->n_atoms)
                    return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
                dst.push_back(static_cast<int>(at));
            }
            std::vector<int> sorted = dst;
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return where + "duplicate atoms in a group";
        }
        bool any = false;
        for (int a : ga) {
            for (int b : gb)
                if (a != b) { any = true; break; }
            if (any) break;
        }
        if (!any) return where + "no non-self pairs";
        for (int a : ga) { st_cen.push_back(a); st_ck.push_back(k); }
        for (int b : gb) { st_nei.push_back(b); st_nk.push_back(k); }
        Q.st_cfirst[k + 1] = Q.st_cfirst[k] + na;
        Q.st_nfirst[k + 1] = Q.st_nfirst[k] + nb;
        Q.st_cv[k] = c;
        Q.st_l[k] = static_cast<int>(ql[k]);
        Q.st_half[k] = nn / 2;
        Q.st_r02[k] = qr0_[k] * qr0_[k];
        Q.st_start2[k] = qst[k] * qst[k];
        Q.st_end2[k] = qen[k] * qen[k];
        Q.st_iw2[k] = 1.0 / (qen[k] * qen[k] - qst[k] * qst[k]);
        Q.st_pre2[k] = static_cast<float>((qen[k] + kStPreMargin) * (qen[k] + kStPreMargin));
        Q.cv_pbc[c] = P.cv_pbc[c];
        if (qloc[k] != 0 && qloc[k] != 1) return where + "st_local must be 0 (q4 / q6) or 1 (local_q4 / local_q6)";
        Q.st_local[k] = static_cast<int>(qloc[k]);
        if (Q.st_local[k]) {                              // 0.8.4: the LOCAL switch, LOCAL pairs among the centres
            const int lnn = static_cast<int>(qlnn[k]);
            if (qlnn[k] != lnn || lnn < 2 || lnn % 2) return where + "st_lnn must be an even integer >= 2";
            if (!(std::isfinite(qlr0[k]) && qlr0[k] > 0)) return where + "st_lr0 must be finite and > 0";
            if (!(std::isfinite(qlst[k]) && std::isfinite(qlen[k]) && 0 <= qlst[k] && qlst[k] < qlen[k]))
                return where + "need finite 0 <= st_lstart < st_lend (nm)";
            if (na < 2) return where + "a LOCAL_Q CV needs at least two centres";
            Q.st_lhalf[k] = lnn / 2;
            Q.st_lr02[k] = qlr0[k] * qlr0[k];
            Q.st_lstart2[k] = qlst[k] * qlst[k];
            Q.st_lend2[k] = qlen[k] * qlen[k];
            Q.st_liw2[k] = 1.0 / (qlen[k] * qlen[k] - qlst[k] * qlst[k]);
            Q.st_lpre2[k] = static_cast<float>((qlen[k] + kStPreMargin) * (qlen[k] + kStPreMargin));
            Q.n_st_local++;
        }
        Q.st_list[k] = -1;
        Q.st_llist[k] = -1;
        if (qlist[k] != 0 && qlist[k] != 1) return where + "st_list must be 0 (all pairs) or 1 (neighbor list)";
        if (qlist[k] == 1) {                              // 0.8.3: the runtime's list "st<c>"
            const std::string want = "st" + std::to_string(c);
            int l = -1;
            for (size_t i = 0; i < s->nl_name.size(); i++)
                if (s->nl_name[i] == want) l = static_cast<int>(i);
            if (l < 0) return where + "st_list 1 needs a neighbor list named \"" + want + "\" (MOLINKForce.addNeighborList)";
            std::vector<int> uni(ga);
            for (int b : gb)
                if (std::find(ga.begin(), ga.end(), b) == ga.end()) uni.push_back(b);
            const bool disjoint = uni.size() == ga.size() + gb.size();
            const int want_a = disjoint ? na : static_cast<int>(uni.size()), want_b = disjoint ? nb : 0;
            if (s->nl_na[l] != want_a || s->nl_nb[l] != want_b)
                return where + "neighbor list \"" + want + "\" must have " +
                       (disjoint ? "groupA = the centres and groupB = the neighbours"
                                 : "groupA = centres + neighbours (union) and groupB empty");
            if (!(s->nl_dmax[l] >= qen[k])) return where + "neighbor list \"" + want + "\" needs d_max >= cutoff";
            Q.st_list[k] = l;
            Q.st_W[k] = (nb + 31) / 32;
            Q.st_mbase[k] = s->st_mask_words;
            s->st_mask_words += static_cast<long long>(na) * Q.st_W[k];
            if (s->st_mask_words > kStMaskWords)
                return where + "list mode needs " + std::to_string(s->st_mask_words) + " mask words, more than " +
                       std::to_string(kStMaskWords) + " (centres x ceil(neighbours / 32))";
            Q.st_mapoff[k] = static_cast<int>(st_map.size());
            std::vector<int> mp(2 * static_cast<size_t>(s->n_atoms), -1);
            for (int a = 0; a < na; a++) mp[ga[a]] = a;
            for (int b = 0; b < nb; b++) mp[s->n_atoms + gb[b]] = b;
            st_map.insert(st_map.end(), mp.begin(), mp.end());
            s->n_st_list++;
            if (Q.st_local[k]) {                          // 0.8.5: LOCAL pairs from the list "stl<c>" (the centres)
                const std::string wl = "stl" + std::to_string(c);
                int ll = -1;
                for (size_t i = 0; i < s->nl_name.size(); i++)
                    if (s->nl_name[i] == wl) ll = static_cast<int>(i);
                if (ll < 0) return where + "st_list 1 on a LOCAL_Q CV also needs a neighbor list named \"" + wl + "\"";
                if (s->nl_na[ll] != na || s->nl_nb[ll] != 0)
                    return where + "neighbor list \"" + wl + "\" must have groupA = the centres and groupB empty";
                if (!(s->nl_dmax[ll] >= qlen[k])) return where + "neighbor list \"" + wl + "\" needs d_max >= st_lend";
                Q.st_llist[k] = ll;
                Q.st_lW[k] = (na + 31) / 32;
                Q.st_lmbase[k] = s->st_mask_words;
                s->st_mask_words += static_cast<long long>(na) * Q.st_lW[k];
                if (s->st_mask_words > kStMaskWords)
                    return where + "list mode needs " + std::to_string(s->st_mask_words) + " mask words, more than " +
                           std::to_string(kStMaskWords) + " (with the LOCAL mask: centres x ceil(centres / 32))";
            }
        }
    }
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 13 && st_of[c] < 0) return "CV " + std::to_string(c) + " (kind 13) has no st_* entry";
    for (int t = 0; t < 2; t++) {                         // Legendre P_l in the power basis, d^m / du^m, N_lm
        const int l = t == 0 ? 4 : 6;
        std::vector<std::vector<double>> leg(l + 1, std::vector<double>(l + 1, 0.0));
        leg[0][0] = 1.0;
        leg[1][1] = 1.0;
        for (int n = 1; n < l; n++)                       // (n+1) P_{n+1} = (2n+1) u P_n - n P_{n-1}
            for (int k = 0; k <= l; k++)
                leg[n + 1][k] = ((2 * n + 1) * (k > 0 ? leg[n][k - 1] : 0.0) - n * leg[n - 1][k]) / (n + 1);
        for (int m = 0; m <= 6; m++)
            for (int k = 0; k <= 6; k++) Q.st_poly[t][m][k] = 0.0;
        for (int m = 0; m <= l; m++) {
            double fac_lm = 1.0, fac_lpm = 1.0;
            for (int a = 2; a <= l - m; a++) fac_lm *= a;
            for (int a = 2; a <= l + m; a++) fac_lpm *= a;
            const double Nlm = (m % 2 ? -1.0 : 1.0) * std::sqrt((2 * l + 1) * fac_lm / (4.0 * M_PI * fac_lpm));
            for (int k = m; k <= l; k++) {                // d^m u^k / du^m = k! / (k-m)! u^(k-m)
                double f = 1.0;
                for (int a = k - m + 1; a <= k; a++) f *= a;
                Q.st_poly[t][m][k - m] = Nlm * f * leg[l][k];
            }
        }
    }
    const int n_ent = static_cast<int>(m_cv.size());  // MSD entries: RMSD / gyrate CVs, then path frames
    const int n_msd_atoms = m_first.back();
    // hydration CVs (kind 10, 0.5.0): counts, windows, atoms (in range, solvent and solute disjoint within a CV)
    if (hlist.empty()) hlist.assign(hcv.size(), 0.0);
    for (auto* l : {&hon, &hoff, &hnw, &hnl, &hlist})
        if (l->size() != hcv.size())
            return "every hyd_* list (except hyd_solvent / hyd_solute) must hold one entry per hydration CV";
    std::vector<int> h_amap;
    const int n_hyd = static_cast<int>(hcv.size());
    std::vector<int> hyd_of(n_cv, -1), h_solv, h_solu, h_blk_k, h_row_k;
    {
        size_t tw = 0, tl = 0;
        for (int k = 0; k < n_hyd; k++) {
            const long nw = static_cast<long>(hnw[k]), nl = static_cast<long>(hnl[k]);
            const std::string where = "hydration CV " + std::to_string(k) + ": ";
            if (hnw[k] != nw || nw < 1) return where + "hyd_nw must be an integer >= 1";
            if (hnl[k] != nl || nl < 1 || nl > 32 * kHydMaxTiles)
                return where + "hyd_nl must be an integer in [1, " + std::to_string(32 * kHydMaxTiles) +
                       "] (at most " + std::to_string(32 * kHydMaxTiles) + " solute atoms per hydration CV)";
            tw += static_cast<size_t>(nw);
            tl += static_cast<size_t>(nl);
        }
        if (hsolv.size() != tw || hsolu.size() != tl)
            return "hyd_solvent / hyd_solute must hold sum(hyd_nw) = " + std::to_string(tw) + " / sum(hyd_nl) = " +
                   std::to_string(tl) + " atoms";
    }
    int h_wpos = 0, h_lpos = 0, h_nblk = 0, h_gb = 0;
    for (int k = 0; k < n_hyd; k++) {
        const int c = static_cast<int>(hcv[k]);
        const std::string where = "hydration CV " + std::to_string(k) + ": ";
        if (hcv[k] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 10) return where + "hyd_cv must index a CV of kind 10";
        if (hyd_of[c] >= 0) return where + "CV " + std::to_string(c) + " is listed twice in hyd_cv";
        hyd_of[c] = k;
        if (!(std::isfinite(hon[k]) && std::isfinite(hoff[k]) && hon[k] >= 0 && hoff[k] > hon[k]))
            return where + "need finite 0 <= hyd_r_on < hyd_r_off (nm)";
        const int nw = static_cast<int>(hnw[k]), nl = static_cast<int>(hnl[k]);
        std::vector<int> sv, su;
        for (int g = 0; g < 2; g++) {
            const std::vector<double>& src = g == 0 ? hsolv : hsolu;
            const int base = g == 0 ? h_wpos : h_lpos, cnt = g == 0 ? nw : nl;
            std::vector<int>& dst = g == 0 ? sv : su;
            for (int i = 0; i < cnt; i++) {
                const double v = src[base + i];
                const long at = static_cast<long>(v);
                if (v != at || at < 0 || at >= s->n_atoms)
                    return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
                dst.push_back(static_cast<int>(at));
            }
        }
        {
            std::vector<int> a(sv), b(su), both;
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
            if (!both.empty()) return where + "atom " + std::to_string(both[0]) + " is both solvent and solute";
        }
        Q.hyd_cv[k] = c;
        Q.hyd_wfirst[k] = h_wpos;
        Q.hyd_lfirst[k] = h_lpos;
        Q.hyd_bfirst[k] = h_nblk;
        Q.hyd_gbase[k] = h_gb;
        Q.hyd_list[k] = -1;
        if (hlist[k] != 0 && hlist[k] != 1) return where + "hyd_list must be 0 (all pairs) or 1 (neighbor list)";
        if (hlist[k] == 1) {                              // 0.7.0: the runtime's list "hyd<c>"
            const std::string want = "hyd" + std::to_string(c);
            int l = -1;
            for (size_t i = 0; i < s->nl_name.size(); i++)
                if (s->nl_name[i] == want) l = static_cast<int>(i);
            if (l < 0) return where + "hyd_list 1 needs a neighbor list named \"" + want + "\" (MOLINKForce.addNeighborList)";
            if (s->nl_na[l] != nw || s->nl_nb[l] != nl)
                return where + "neighbor list \"" + want + "\" must have groupA = the solvent atoms and groupB = the solute atoms";
            if (!(s->nl_dmax[l] >= hoff[k])) return where + "neighbor list \"" + want + "\" needs d_max >= r_off";
            Q.hyd_list[k] = l;
            Q.hyd_amap_off[k] = static_cast<int>(h_amap.size());
            std::vector<int> mp(2 * static_cast<size_t>(s->n_atoms), -1);
            for (int i = 0; i < nw; i++) {
                if (mp[sv[i]] >= 0) return where + "list mode needs distinct solvent atoms (atom " + std::to_string(sv[i]) + " twice)";
                mp[sv[i]] = i;
            }
            for (int j = 0; j < nl; j++) {
                if (mp[s->n_atoms + su[j]] >= 0)
                    return where + "list mode needs distinct solute atoms (atom " + std::to_string(su[j]) + " twice)";
                mp[s->n_atoms + su[j]] = j;
            }
            h_amap.insert(h_amap.end(), mp.begin(), mp.end());
            s->n_list_cv++;
        }
        Q.hyd_on2[k] = hon[k] * hon[k];
        Q.hyd_iw[k] = 1.0 / (hoff[k] * hoff[k] - hon[k] * hon[k]);
        Q.cv_pbc[c] = P.cv_pbc[c];
        const int nb = (nw + kHydPerBlock - 1) / kHydPerBlock;
        h_blk_k.insert(h_blk_k.end(), nb, k);
        h_row_k.insert(h_row_k.end(), nl, k);
        h_solv.insert(h_solv.end(), sv.begin(), sv.end());
        h_solu.insert(h_solu.end(), su.begin(), su.end());
        h_wpos += nw;
        h_lpos += nl;
        h_nblk += nb;
        h_gb += nb * nl;
    }
    Q.hyd_wfirst[n_hyd] = h_wpos;
    Q.hyd_lfirst[n_hyd] = h_lpos;
    Q.hyd_bfirst[n_hyd] = h_nblk;
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 10 && hyd_of[c] < 0) return "CV " + std::to_string(c) + " (kind 10) has no hyd_* entry";
    struct Pair { int i, j, c; double w; };
    std::vector<Pair> prs;
    prs.reserve(pi.size());
    for (size_t p = 0; p < pi.size(); p++) {
        const long a = static_cast<long>(pi[p]), b = static_cast<long>(pj[p]);
        const int c = static_cast<int>(pc[p]);
        const std::string where = "pair " + std::to_string(p) + ": ";
        if (pi[p] != a || pj[p] != b || a < 0 || b < 0 || a >= s->n_atoms || b >= s->n_atoms)
            return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
        if (a == b) return where + "self pair (" + std::to_string(a) + ", " + std::to_string(a) + ")";
        if (pc[p] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 7) return where + "pair_cv must index a CV of kind 7";
        if (!std::isfinite(pw[p])) return where + "pair_w must be finite";
        prs.push_back({static_cast<int>(std::min(a, b)), static_cast<int>(std::max(a, b)), c, pw[p]});
    }
    std::stable_sort(prs.begin(), prs.end(), [&](const Pair& x, const Pair& y) { return pcv_of[x.c] < pcv_of[y.c]; });
    {
        std::vector<long long> key(prs.size());
        for (size_t p = 0; p < prs.size(); p++)
            key[p] = (static_cast<long long>(pcv_of[prs[p].c]) * s->n_atoms + prs[p].i) * s->n_atoms + prs[p].j;
        std::sort(key.begin(), key.end());
        const auto d = std::adjacent_find(key.begin(), key.end());
        if (d != key.end()) {
            const long long ij = *d % (static_cast<long long>(s->n_atoms) * s->n_atoms);
            return "pair (" + std::to_string(ij / s->n_atoms) + ", " + std::to_string(ij % s->n_atoms) +
                   ") appears twice in one pair CV";
        }
    }
    // pad every pair CV's range to a multiple of kReduceThreads with dummy pairs (0, 0) of weight 0 (value 0, gradient
    // 0), so each value block belongs to one CV; partials: pair blocks, then one per segment
    std::vector<Pair> padded;
    std::vector<int> first(n_pcv + n_ss + n_msd + n_hyd + 1, 0), idx(n_pcv + n_ss + n_msd + n_hyd);
    {
        size_t q0 = 0;
        for (int k = 0; k < n_pcv; k++) {
            first[k] = static_cast<int>(padded.size() / kReduceThreads);
            idx[k] = static_cast<int>(qcv[k]);
            while (q0 < prs.size() && pcv_of[prs[q0].c] == k) padded.push_back(prs[q0++]);
            while (padded.size() % kReduceThreads) padded.push_back({0, 0, static_cast<int>(qcv[k]), 0.0});
        }
    }
    prs.swap(padded);
    const int np = static_cast<int>(prs.size()), nblk = np / kReduceThreads;
    // segments, sorted by SS CV (stable)
    struct Seg { int c; std::vector<int> at; };
    std::vector<Seg> seg;
    for (size_t g = 0; g < sgcv.size(); g++) {
        const int c = static_cast<int>(sgcv[g]);
        const std::string where = "segment " + std::to_string(g) + ": ";
        if (sgcv[g] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 8) return where + "ss_seg_cv must index a CV of kind 8";
        Seg sg{c, std::vector<int>(30)};
        for (int a = 0; a < 30; a++) {
            const double v = sgat[30 * g + a];
            const long at = static_cast<long>(v);
            if (v != at || at < 0 || at >= s->n_atoms)
                return where + "atom indices must be integers in [0, n_atoms = " + std::to_string(s->n_atoms) + ")";
            sg.at[a] = static_cast<int>(at);
        }
        seg.push_back(sg);
    }
    std::stable_sort(seg.begin(), seg.end(), [&](const Seg& x, const Seg& y) { return ss_of[x.c] < ss_of[y.c]; });
    const int nseg = static_cast<int>(seg.size());
    {
        int g0 = 0;
        for (int k = 0; k < n_ss; k++) {
            first[n_pcv + k] = nblk + g0;
            idx[n_pcv + k] = static_cast<int>(scv[k]);
            while (g0 < nseg && ss_of[seg[g0].c] == k) g0++;
        }
        for (int k = 0; k < n_msd; k++) {             // one partial per RMSD CV, after the segments
            first[n_pcv + n_ss + k] = nblk + nseg + k;
            idx[n_pcv + n_ss + k] = m_cv[k];
        }
        const int hyd_part0 = nblk + nseg + n_msd;   // hydration: one partial per block, after the RMSD CVs
        for (int k = 0; k < n_hyd; k++) {
            first[n_pcv + n_ss + n_msd + k] = hyd_part0 + Q.hyd_bfirst[k];
            idx[n_pcv + n_ss + n_msd + k] = Q.hyd_cv[k];
        }
        first[n_pcv + n_ss + n_msd + n_hyd] = hyd_part0 + h_nblk;
    }
    struct Ent { int atom, slot, sign, cv; };
    std::vector<Ent> ent;
    ent.reserve(2 * prs.size() + 30 * seg.size() + static_cast<size_t>(n_msd_atoms) + h_wpos + h_lpos);
    for (int p = 0; p < np; p++) {
        if (prs[p].i == prs[p].j) continue;           // padding: no force rows
        ent.push_back({prs[p].i, p, -1, prs[p].c});
        ent.push_back({prs[p].j, p, +1, prs[p].c});
    }
    for (int g = 0; g < nseg; g++)
        for (int a = 0; a < 30; a++) ent.push_back({seg[g].at[a], np + 30 * g + a, +1, seg[g].c});
    for (int k = 0; k < n_ent; k++) {                 // path frames: dE/dd in pair_dEds[n_cv + frame entry] (0.8.0)
        const int cv = k < n_msd ? m_cv[k] : n_cv + (k - n_msd);
        for (int i = m_first[k]; i < m_first[k + 1]; i++) ent.push_back({m_atoms[i], np + 30 * nseg + i, +1, cv});
    }
    const int hyd_slot0 = np + 30 * nseg + n_msd_atoms;   // hydration: solvent atoms of every CV, then solute atoms
    for (int k = 0; k < n_hyd; k++) {
        for (int i = Q.hyd_wfirst[k]; i < Q.hyd_wfirst[k + 1]; i++)
            ent.push_back({h_solv[i], hyd_slot0 + i, +1, Q.hyd_cv[k]});
        for (int j = Q.hyd_lfirst[k]; j < Q.hyd_lfirst[k + 1]; j++)
            ent.push_back({h_solu[j], hyd_slot0 + h_wpos + j, +1, Q.hyd_cv[k]});
    }
    std::stable_sort(ent.begin(), ent.end(), [](const Ent& x, const Ent& y) { return x.atom < y.atom; });
    std::vector<int> row_atom, row_start;
    for (size_t e = 0; e < ent.size(); e++)
        if (e == 0 || ent[e].atom != ent[e - 1].atom) {
            row_atom.push_back(ent[e].atom);
            row_start.push_back(static_cast<int>(e));
        }
    row_start.push_back(static_cast<int>(ent.size()));
    std::vector<int>& H = s->h_int;
    H.clear();
    auto put = [&](int slot, const std::vector<int>& v) {
        s->off_int[slot] = H.size();
        H.insert(H.end(), v.begin(), v.end());
    };
    std::vector<int> a_i(np), a_j(np), a_c(np), e_p(ent.size()), e_s(ent.size()), e_c(ent.size());
    std::vector<int> g_at(30 * static_cast<size_t>(nseg)), g_cv(nseg);
    s->h_pair_w.resize(np);
    for (int p = 0; p < np; p++) {
        a_i[p] = prs[p].i;
        a_j[p] = prs[p].j;
        a_c[p] = prs[p].c;
        s->h_pair_w[p] = prs[p].w;
    }
    for (size_t e = 0; e < ent.size(); e++) {
        e_p[e] = ent[e].slot;
        e_s[e] = ent[e].sign;
        e_c[e] = ent[e].cv;
    }
    for (int g = 0; g < nseg; g++) {
        g_cv[g] = seg[g].c;
        for (int a = 0; a < 30; a++) g_at[30 * g + a] = seg[g].at[a];
    }
    put(0, a_i);
    put(1, a_j);
    put(2, a_c);
    put(3, row_atom);
    put(4, row_start);
    put(5, e_p);
    put(6, e_s);
    put(7, first);
    put(8, idx);
    put(9, e_c);
    put(10, g_at);
    put(11, g_cv);
    put(12, ss_pi);
    put(13, ss_pj);
    put(14, ap_start);
    put(15, ap_pair);
    put(16, ap_sign);
    put(17, m_cv);
    put(18, m_first);
    put(19, m_atoms);
    put(20, h_solv);
    put(21, h_solu);
    put(22, h_blk_k);
    put(23, h_row_k);
    put(24, h_amap);
    put(25, m_flag);
    put(26, st_cen);
    put(27, st_nei);
    put(28, st_ck);
    put(29, st_nk);
    {                                                     // Steinhardt force rows (0.8.2): one per atom, no write races
        std::vector<std::pair<int, int>> ent;             // (atom, entry), entries in CV order: centres then neighbours
        for (size_t c = 0; c < st_cen.size(); c++) ent.push_back({st_cen[c], static_cast<int>(c)});
        for (size_t r = 0; r < st_nei.size(); r++) ent.push_back({st_nei[r], -static_cast<int>(r) - 1});
        for (size_t c = 0; c < st_cen.size(); c++)        // 0.8.4: LOCAL pairs of each LOCAL_Q centre, entry ctot + c
            if (Q.st_local[st_ck[c]]) ent.push_back({st_cen[c], static_cast<int>(st_cen.size() + c)});
        std::stable_sort(ent.begin(), ent.end(), [](const std::pair<int, int>& u, const std::pair<int, int>& v) {
            return u.first < v.first; });
        std::vector<int> ra, rs, re;
        for (size_t e = 0; e < ent.size(); e++) {
            if (e == 0 || ent[e].first != ent[e - 1].first) {
                ra.push_back(ent[e].first);
                rs.push_back(static_cast<int>(e));
            }
            re.push_back(ent[e].second);
        }
        rs.push_back(static_cast<int>(ent.size()));
        Q.st_nrows = static_cast<int>(ra.size());
        put(30, ra);
        put(31, rs);
        put(32, re);
    }
    put(33, st_map);
    s->h_ss_ref = ss_ref;
    s->h_msd.clear();                                 // msd_ref (3 per atom), msd_wa, msd_wd
    s->h_msd.insert(s->h_msd.end(), m_ref.begin(), m_ref.end());
    s->h_msd.insert(s->h_msd.end(), m_wa.begin(), m_wa.end());
    s->h_msd.insert(s->h_msd.end(), m_wd.begin(), m_wd.end());
    Q.n_pairs = np;
    Q.n_rows = static_cast<int>(row_atom.size());
    Q.n_pcv = n_pcv + n_ss + n_msd + n_hyd;
    Q.n_seg = nseg;
    Q.seg_part0 = nblk;
    Q.seg_slot0 = np;
    Q.n_msd = n_ent;
    Q.n_path = n_path;
    Q.n_fent = n_ent - n_msd;
    Q.fent0 = n_msd;
    s->path_coef_len = static_cast<size_t>(coff);
    Q.msd_part0 = nblk + nseg;
    Q.msd_slot0 = np + 30 * nseg;
    s->n_msd_atoms = n_msd_atoms;
    Q.n_hyd = n_hyd;
    Q.hyd_part0 = nblk + nseg + n_msd;
    Q.fent_part0 = nblk + nseg + n_msd + h_nblk;     // path frames after the hydration blocks (0.8.0)
    Q.hyd_slot0 = hyd_slot0;
    Q.hyd_wtot = h_wpos;
    Q.hyd_ltot = h_lpos;
    Q.hyd_nblk = h_nblk;
    Q.n_atoms = s->n_atoms;
    Q.n_st = n_st;
    Q.st_ctot = static_cast<int>(st_cen.size());
    Q.st_ntot = static_cast<int>(st_nei.size());
    s->st_len = 2 * kStStride * st_cen.size() + 2 * static_cast<size_t>(n_st);   // st_q, st_sum, st_lq (0.8.4)
    s->hyd_gpart_len = 3 * static_cast<size_t>(h_gb);
    Q.use_box = P.use_box;
    return "";
}

// Copy the sum-CV arrays to the device and allocate the scratch, once (fixed addresses for the module's lifetime).
std::string ensure_device(GeomModule* s, cudaStream_t cs) {
    if (s->d_int) return "";
    PairParams& Q = s->q;
    const size_t ni = s->h_int.size(), np = static_cast<size_t>(Q.n_pairs), nc = static_cast<size_t>(s->p.n_cv);
    const size_t nr = s->h_ss_ref.size(), nseg = static_cast<size_t>(Q.n_seg);
    const size_t nma = static_cast<size_t>(s->n_msd_atoms), nm = s->h_msd.size();   // nm = 5 * nma
    const size_t nslot = np + 30 * nseg + nma + static_cast<size_t>(Q.hyd_wtot) + static_cast<size_t>(Q.hyd_ltot);
    const size_t npart = np / kReduceThreads + nseg + static_cast<size_t>(Q.n_msd) + static_cast<size_t>(Q.hyd_nblk);
    const size_t nfe = static_cast<size_t>(Q.n_fent);
    // pair_w, ss_ref, msd (ref, wa, wd), pair_val (partials), pair_grad (3 per slot), pair_s, pair_dEds (+ dE/dd of the
    // path frame entries), msd_X (3 per atom), hyd_gpart, path_coef
    const size_t nd = np + nr + nm + npart + 3 * nslot + nc + nc + nfe + 3 * nma + s->hyd_gpart_len + s->path_coef_len +
                      s->st_len;                      // + st_q, st_sum (0.8.2)
    cudaError_t e = cudaMalloc(&s->d_int, std::max<size_t>(ni, 1) * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&s->d_dbl, nd * sizeof(double));
    if (e == cudaSuccess && ni > 0) e = cudaMemcpyAsync(s->d_int, s->h_int.data(), ni * sizeof(int), cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess && np > 0)
        e = cudaMemcpyAsync(s->d_dbl, s->h_pair_w.data(), np * sizeof(double), cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess && nr > 0)
        e = cudaMemcpyAsync(static_cast<double*>(s->d_dbl) + np, s->h_ss_ref.data(), nr * sizeof(double),
                            cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess && nm > 0)
        e = cudaMemcpyAsync(static_cast<double*>(s->d_dbl) + np + nr, s->h_msd.data(), nm * sizeof(double),
                            cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess)
        e = cudaMemsetAsync(static_cast<double*>(s->d_dbl) + np + nr + nm, 0, (nd - np - nr - nm) * sizeof(double), cs);
    if (e != cudaSuccess) {
        if (s->d_int) cudaFree(s->d_int);
        if (s->d_dbl) cudaFree(s->d_dbl);
        s->d_int = s->d_dbl = nullptr;
        return std::string("CUDA allocation / upload of the sum-CV arrays: ") + cudaGetErrorString(e);
    }
    const int* I = static_cast<const int*>(s->d_int);
    double* D = static_cast<double*>(s->d_dbl);
    Q.pair_i = I + s->off_int[0];
    Q.pair_j = I + s->off_int[1];
    Q.pair_cv = I + s->off_int[2];
    Q.row_atom = I + s->off_int[3];
    Q.row_start = I + s->off_int[4];
    Q.ent_pair = I + s->off_int[5];
    Q.ent_sign = I + s->off_int[6];
    Q.pcv_first = I + s->off_int[7];
    Q.pcv_index = I + s->off_int[8];
    Q.ent_cv = I + s->off_int[9];
    Q.seg_atoms = I + s->off_int[10];
    Q.seg_cv = I + s->off_int[11];
    Q.ss_pi = I + s->off_int[12];
    Q.ss_pj = I + s->off_int[13];
    Q.ap_start = I + s->off_int[14];
    Q.ap_pair = I + s->off_int[15];
    Q.ap_sign = I + s->off_int[16];
    Q.msd_cv = I + s->off_int[17];
    Q.msd_first = I + s->off_int[18];
    Q.msd_atoms = I + s->off_int[19];
    Q.hyd_solvent = I + s->off_int[20];
    Q.hyd_solute = I + s->off_int[21];
    Q.hyd_blk_k = I + s->off_int[22];
    Q.hyd_row_k = I + s->off_int[23];
    Q.hyd_amap = I + s->off_int[24];
    Q.msd_flag = I + s->off_int[25];
    Q.st_centres = I + s->off_int[26];
    Q.st_neigh = I + s->off_int[27];
    Q.st_ck = I + s->off_int[28];
    Q.st_nk = I + s->off_int[29];
    Q.st_row_atom = I + s->off_int[30];
    Q.st_row_start = I + s->off_int[31];
    Q.st_ent = I + s->off_int[32];
    Q.st_map = I + s->off_int[33];
    if (s->n_st_list > 0) {                           // 0.8.3: masks, zeroed before every use
        cudaError_t e3 = cudaMalloc(&s->d_smask, static_cast<size_t>(s->st_mask_words) * sizeof(unsigned));
        if (e3 != cudaSuccess) return std::string("CUDA allocation of the Steinhardt masks: ") + cudaGetErrorString(e3);
        Q.st_mask = static_cast<unsigned*>(s->d_smask);
    }
    if (Q.n_st > 0) {                                 // 0.8.5: fixed-point Steinhardt forces, zeroed here and after use
        const size_t nf = 3 * static_cast<size_t>(s->n_atoms) * sizeof(long long);
        cudaError_t e4 = cudaMalloc(&s->d_sfacc, nf);
        if (e4 == cudaSuccess) e4 = cudaMemset(s->d_sfacc, 0, nf);
        if (e4 != cudaSuccess) return std::string("CUDA allocation of the Steinhardt force accumulators: ") + cudaGetErrorString(e4);
        Q.st_facc = static_cast<long long*>(s->d_sfacc);
    }
    if (s->n_list_cv > 0) {                           // 0.7.0: per-solvent-atom masks, zeroed before every use
        const size_t nm = static_cast<size_t>(Q.hyd_wtot) * kHydMaxTiles * sizeof(unsigned);
        cudaError_t e2 = cudaMalloc(&s->d_hmask, nm);
        if (e2 != cudaSuccess) return std::string("CUDA allocation of the hydration masks: ") + cudaGetErrorString(e2);
        Q.hyd_mask = static_cast<unsigned*>(s->d_hmask);
    }
    Q.pair_w = D;
    Q.ss_ref = D + np;
    Q.msd_ref = D + np + nr;
    Q.msd_wa = Q.msd_ref + 3 * nma;
    Q.msd_wd = Q.msd_wa + nma;
    Q.pair_val = D + np + nr + nm;
    Q.pair_grad = Q.pair_val + npart;
    Q.pair_s = Q.pair_grad + 3 * nslot;
    Q.pair_dEds = Q.pair_s + nc;
    Q.path_dEdd = Q.pair_s + 2 * nc;
    Q.msd_X = Q.path_dEdd + nfe;
    Q.hyd_gpart = Q.msd_X + 3 * nma;
    Q.path_coef = Q.hyd_gpart + s->hyd_gpart_len;
    Q.st_q = Q.path_coef + s->path_coef_len;
    Q.st_sum = Q.st_q + kStStride * static_cast<size_t>(Q.st_ctot);
    Q.st_lq = Q.st_sum + 2 * static_cast<size_t>(Q.n_st);
    s->p.pair_s = Q.pair_s;
    s->p.pair_dEds = Q.pair_s + nc;
    return "";
}

// Copy the group-point arrays to the device and allocate their scratch, once (0.6.0).
std::string ensure_groups(GeomModule* s, cudaStream_t cs) {
    if (s->d_gint) return "";
    GroupParams& G = s->gq;
    std::vector<int> I;
    I.insert(I.end(), s->g_first.begin(), s->g_first.end());
    I.insert(I.end(), s->g_atoms.begin(), s->g_atoms.end());
    I.insert(I.end(), s->g_row_atom.begin(), s->g_row_atom.end());
    I.insert(I.end(), s->g_row_start.begin(), s->g_row_start.end());
    I.insert(I.end(), s->g_ent_g.begin(), s->g_ent_g.end());
    const size_t nw = s->g_w.size(), ne = s->g_ent_w.size(), ng = static_cast<size_t>(G.n_grp);
    const size_t nd = nw + ne + 6 * ng;
    cudaError_t e = cudaMalloc(&s->d_gint, I.size() * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&s->d_gdbl, nd * sizeof(double));
    if (e == cudaSuccess) e = cudaMemcpyAsync(s->d_gint, I.data(), I.size() * sizeof(int), cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess) e = cudaMemcpyAsync(s->d_gdbl, s->g_w.data(), nw * sizeof(double), cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(static_cast<double*>(s->d_gdbl) + nw, s->g_ent_w.data(), ne * sizeof(double),
                            cudaMemcpyHostToDevice, cs);
    if (e == cudaSuccess) e = cudaMemsetAsync(static_cast<double*>(s->d_gdbl) + nw + ne, 0, 6 * ng * sizeof(double), cs);
    if (e != cudaSuccess) {
        if (s->d_gint) cudaFree(s->d_gint);
        if (s->d_gdbl) cudaFree(s->d_gdbl);
        s->d_gint = s->d_gdbl = nullptr;
        return std::string("CUDA allocation / upload of the group arrays: ") + cudaGetErrorString(e);
    }
    const int* P = static_cast<const int*>(s->d_gint);
    double* D = static_cast<double*>(s->d_gdbl);
    size_t o = 0;
    G.first = P + o; o += s->g_first.size();
    G.atoms = P + o; o += s->g_atoms.size();
    G.row_atom = P + o; o += s->g_row_atom.size();
    G.row_start = P + o; o += s->g_row_start.size();
    G.ent_g = P + o;
    G.w = D;
    G.ent_w = D + nw;
    G.x = D + nw + ne;
    G.f = G.x + 3 * ng;
    s->p.grp_x = G.x;
    s->p.grp_f = D + nw + ne + 3 * ng;
    return "";
}

// Group points (0.6.0): validate, normalise the weights, build the per-atom force rows.
std::string parse_groups(const std::string& config, GeomModule* s) {
    std::vector<double> gn, gwhole, gat, gw;
    const char* keys[] = {"grp_n", "grp_whole", "grp_atoms", "grp_w"};
    std::vector<double>* lists[] = {&gn, &gwhole, &gat, &gw};
    for (int i = 0; i < 4; i++) {
        const std::string pr = optional_list(config, keys[i], *lists[i]);
        if (!pr.empty()) return pr;
    }
    GroupParams& G = s->gq;
    std::memset(&G, 0, sizeof(G));
    const int n = static_cast<int>(gn.size());
    if (gwhole.size() != gn.size()) return "grp_n and grp_whole must hold one entry per group";
    if (n > kMaxGroups) return "at most " + std::to_string(kMaxGroups) + " groups, got " + std::to_string(n);
    size_t tot = 0;
    for (int k = 0; k < n; k++) {
        const long nk = static_cast<long>(gn[k]);
        if (gn[k] != nk || nk < 1) return "group " + std::to_string(k) + ": grp_n must be an integer >= 1";
        if (gwhole[k] != 0 && gwhole[k] != 1) return "group " + std::to_string(k) + ": grp_whole must be 0 or 1";
        tot += static_cast<size_t>(nk);
    }
    if (gat.size() != tot || gw.size() != tot)
        return "grp_atoms and grp_w must hold one entry per group atom (sum of grp_n = " + std::to_string(tot) + ")";
    G.n_grp = n;
    s->g_first.assign(1, 0);
    s->g_atoms.clear();
    s->g_w.clear();
    struct Ent { int atom, g; double w; };
    std::vector<Ent> ent;
    for (int k = 0; k < n; k++) {
        const int a0 = s->g_first.back(), nk = static_cast<int>(gn[k]);
        double sum = 0.0;
        for (int i = 0; i < nk; i++) {
            const double v = gat[a0 + i], w = gw[a0 + i];
            const long at = static_cast<long>(v);
            if (v != at || at < 0 || at >= s->n_atoms)
                return "group " + std::to_string(k) + ": atom indices must be integers in [0, n_atoms = " +
                       std::to_string(s->n_atoms) + ")";
            if (!std::isfinite(w) || w < 0) return "group " + std::to_string(k) + ": grp_w must be finite and >= 0";
            sum += w;
        }
        if (!(sum > 0)) return "group " + std::to_string(k) + ": grp_w must have a positive sum (total mass is zero?)";
        for (int i = 0; i < nk; i++) {
            const int at = static_cast<int>(gat[a0 + i]);
            s->g_atoms.push_back(at);
            s->g_w.push_back(gw[a0 + i] / sum);
            ent.push_back({at, k, gw[a0 + i] / sum});
        }
        G.whole[k] = gwhole[k] != 0 ? 1 : 0;
        s->g_first.push_back(a0 + nk);
    }
    std::stable_sort(ent.begin(), ent.end(), [](const Ent& x, const Ent& y) { return x.atom < y.atom; });
    s->g_row_atom.clear();
    s->g_row_start.clear();
    s->g_ent_g.clear();
    s->g_ent_w.clear();
    for (size_t e = 0; e < ent.size(); e++) {
        if (e == 0 || ent[e].atom != ent[e - 1].atom) {
            s->g_row_atom.push_back(ent[e].atom);
            s->g_row_start.push_back(static_cast<int>(e));
        }
        s->g_ent_g.push_back(ent[e].g);
        s->g_ent_w.push_back(ent[e].w);
    }
    s->g_row_start.push_back(static_cast<int>(ent.size()));
    G.n_rows = static_cast<int>(s->g_row_atom.size());
    s->p.n_grp = n;
    return "";
}

std::string parse_create(const std::string& json, GeomModule* s) {
    size_t p = find_key(json, "config");
    if (p == std::string::npos) return "create JSON has no \"config\" (setModuleConfig)";
    const std::string config = enclosed(json, p, '{', '}');
    if (config.empty()) return "\"config\" is not a JSON object";
    std::string top = json;
    top.replace(json.find(config, p), config.size(), "{}");
    long v = 0;
    if (!integer_member(top, "molink_abi_module", v) || v != kFormat)
        return "\"molink_abi_module\" must be " + std::to_string(kFormat) + " (create JSON format, loader design §2.4)";
    if (!integer_member(top, "n_atoms", v) || v < 1) return "create JSON needs \"n_atoms\" >= 1";
    s->n_atoms = static_cast<int>(v);
    p = find_key(top, "globals");
    if (p != std::string::npos) {
        const std::string g = enclosed(top, p, '[', ']');
        if (g.empty()) return "\"globals\" is not a list";
        std::string pr = string_list(g, s->global_names);
        if (!pr.empty()) return "\"globals\": " + pr;
    }
    if (static_cast<int>(s->global_names.size()) > kMaxGlobals) return "more than " + std::to_string(kMaxGlobals) + " globals";
    p = find_key(top, "per_particle");
    if (p != std::string::npos) {
        std::vector<std::string> pp;
        const std::string l = enclosed(top, p, '[', ']');
        if (l.empty()) return "\"per_particle\" is not a list";
        string_list(l, pp);
        if (!pp.empty()) return "this module takes no per-particle parameters, got " + std::to_string(pp.size());
    }
    std::vector<double> kind, atoms, pbc, tcv, tkind, texp, teps, toff, tper, tk, ta, cgrp;
    std::vector<double> sa, sb, sk, sper, tbcv, tbmin, tbmax, tbn, tbper, tblo, tbhi;
    std::vector<double> pbcv, pbn, pbmin, pbmax, pbper, pblo, pbhi, pbkbt;   // 0.8.7 PBMetaD families
    const char* keys[] = {"cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                          "term_offset", "term_period", "term_kappa", "term_at", "spring_a", "spring_b",
                          "spring_kappa", "spring_period", "table_cv", "table_min", "table_max", "table_n",
                          "table_periodic", "table_lo", "table_hi", "pb_cv", "pb_n", "pb_min", "pb_max",
                          "pb_periodic", "pb_lo", "pb_hi", "pb_kbt"};
    std::vector<double>* lists[] = {&kind, &atoms, &pbc, &tcv, &tkind, &texp, &teps, &toff, &tper, &tk, &ta,
                                    &sa, &sb, &sk, &sper, &tbcv, &tbmin, &tbmax, &tbn, &tbper, &tblo, &tbhi,
                                    &pbcv, &pbn, &pbmin, &pbmax, &pbper, &pblo, &pbhi, &pbkbt};
    static_assert(sizeof(keys) / sizeof(keys[0]) == sizeof(lists) / sizeof(lists[0]), "keys / lists");
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        std::string pr = i < 3 ? number_list(config, keys[i], *lists[i]) : optional_list(config, keys[i], *lists[i]);
        if (!pr.empty()) return pr;
    }
    const int n_cv = static_cast<int>(kind.size()), n_t = static_cast<int>(tcv.size());
    const int n_s = static_cast<int>(sa.size()), n_tb = static_cast<int>(tbcv.size());
    const int n_pb = static_cast<int>(pbcv.size());
    if (n_cv < 1 || n_cv > kMaxCV) return "1.." + std::to_string(kMaxCV) + " CVs, got " + std::to_string(n_cv);
    if (n_t > kMaxTerms) return "at most " + std::to_string(kMaxTerms) + " terms, got " + std::to_string(n_t);
    if (n_s > kMaxSprings) return "at most " + std::to_string(kMaxSprings) + " springs, got " + std::to_string(n_s);
    if (n_tb > 3) return "a table has 1-3 axes, got " + std::to_string(n_tb);
    if (n_pb > kMaxCV)
        return "at most " + std::to_string(kMaxCV) + " PBMetaD families (pb_cv), got " + std::to_string(n_pb);
    if (n_pb > 0 && n_tb > 0) return "pb_* (PBMetaD families) and table_* cannot be used together in one module";
    if (n_t + n_s + n_tb + n_pb == 0) return "nothing to compute: no term, spring, table or PBMetaD family";
    if (static_cast<int>(atoms.size()) != 4 * n_cv || static_cast<int>(pbc.size()) != n_cv)
        return "cv_atoms must hold 4 entries per CV and cv_pbc one per CV";
    for (auto* l : {&tkind, &texp, &teps, &toff, &tper, &tk, &ta})
        if (static_cast<int>(l->size()) != n_t) return "every term_* list must hold one entry per term";
    GeomParams& P = s->p;
    std::memset(&P, 0, sizeof(P));
    P.n_cv = n_cv;
    P.n_terms = n_t;
    {
        const std::string pr = parse_groups(config, s);   // 0.6.0 (sets P.n_grp)
        if (!pr.empty()) return pr;
    }
    {
        const std::string pr = optional_list(config, "cv_grp", cgrp);
        if (!pr.empty()) return pr;
        if (!cgrp.empty() && static_cast<int>(cgrp.size()) != 4 * n_cv)
            return "cv_grp must hold 4 entries per CV (-1 = no group) or be absent";
        if (cgrp.empty()) cgrp.assign(4 * static_cast<size_t>(n_cv), -1.0);
    }
    std::vector<int> uniq;
    const int need[14] = {2, 3, 4, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < n_cv; c++) {
        const int k = static_cast<int>(kind[c]);
        if (kind[c] != k || k < 0 || k > 13)
            return "cv_kind must be 0..13 (distance, angle, torsion, position x/y/z, xdiff, pair sum, secondary structure, "
                   "rmsd, hydration, combine, pathmsd, steinhardt)";
        P.cv_kind[c] = k;
        P.cv_pbc[c] = pbc[c] != 0 ? 1 : 0;
        s->any_pbc = s->any_pbc || P.cv_pbc[c];
        for (int a = 0; a < 4; a++) {
            const double av = atoms[4 * c + a], gv = cgrp[4 * c + a];
            if (a >= need[k]) {
                if (av != -1 || gv != -1) return "CV " + std::to_string(c) + ": unused cv_atoms / cv_grp slots must be -1";
                P.cv_u[c][a] = -1;
                continue;
            }
            if (gv != -1) {                               // group point (0.6.0)
                const long g = static_cast<long>(gv);
                if (k > 5) return "CV " + std::to_string(c) + ": group points only for distance / angle / torsion / position";
                if (av != -1) return "CV " + std::to_string(c) + ": a slot has either an atom or a group (cv_atoms -1)";
                if (gv != g || g < 0 || g >= P.n_grp)
                    return "CV " + std::to_string(c) + ": cv_grp must index a group (" + std::to_string(P.n_grp) + " groups)";
                if (s->gq.whole[g] && !P.cv_pbc[c])
                    return "CV " + std::to_string(c) + ": group " + std::to_string(g) + " has grp_whole 1 but the CV has cv_pbc 0";
                P.cv_u[c][a] = kMaxUnique + static_cast<int>(g);
                continue;
            }
            const long at = static_cast<long>(av);
            if (av != at || at < 0) return "CV " + std::to_string(c) + ": atom indices must be integers >= 0";
            if (at >= s->n_atoms)
                return "CV " + std::to_string(c) + ": atom " + std::to_string(at) + " >= n_atoms " + std::to_string(s->n_atoms);
            auto it = std::find(uniq.begin(), uniq.end(), static_cast<int>(at));
            if (it == uniq.end()) {
                if (static_cast<int>(uniq.size()) == kMaxUnique) return "more than " + std::to_string(kMaxUnique) + " atoms";
                uniq.push_back(static_cast<int>(at));
                it = uniq.end() - 1;
            }
            P.cv_u[c][a] = static_cast<int>(it - uniq.begin());
        }
    }
    P.n_unique = static_cast<int>(uniq.size());
    for (int u = 0; u < P.n_unique; u++) P.unique[u] = uniq[u];
    const int G = static_cast<int>(s->global_names.size());
    for (int t = 0; t < n_t; t++) {
        const int c = static_cast<int>(tcv[t]), k = static_cast<int>(tkind[t]);
        if (tcv[t] != c || c < 0 || c >= n_cv) return "term " + std::to_string(t) + ": term_cv out of range";
        if (tkind[t] != k || k < 0 || k > 2) return "term " + std::to_string(t) + ": term_kind must be 0..2";
        const int ks = static_cast<int>(tk[t]), as = static_cast<int>(ta[t]);
        if (tk[t] != ks || ta[t] != as || ks < 0 || as < 0 || ks >= G || as >= G)
            return "term " + std::to_string(t) + ": term_kappa / term_at must index \"globals\" (" + std::to_string(G) + " names)";
        if (k != 0 && !(teps[t] > 0)) return "term " + std::to_string(t) + ": eps must be > 0";
        if (tper[t] < 0) return "term " + std::to_string(t) + ": period must be >= 0";
        P.term_cv[t] = c;
        P.term_kind[t] = k;
        P.term_exp[t] = texp[t];
        P.term_eps[t] = teps[t];
        P.term_offset[t] = toff[t];
        P.term_period[t] = tper[t];
        s->term_kappa_slot.push_back(ks);
        s->term_at_slot.push_back(as);
    }
    // COMBINE rows (0.6.0)
    {
        std::vector<double> ccv, carg, ccoef, coff, cpow, cper;
        const char* ck[] = {"comb_cv", "comb_arg", "comb_coef", "comb_off", "comb_pow", "comb_period"};
        std::vector<double>* cl[] = {&ccv, &carg, &ccoef, &coff, &cpow, &cper};
        for (int i = 0; i < 6; i++) {
            const std::string pr = optional_list(config, ck[i], *cl[i]);
            if (!pr.empty()) return pr;
        }
        for (auto* l : {&carg, &ccoef, &coff, &cpow, &cper})
            if (l->size() != ccv.size()) return "every comb_* list must hold one entry per COMBINE row";
        if (static_cast<int>(ccv.size()) > kMaxTerms)
            return "at most " + std::to_string(kMaxTerms) + " COMBINE rows, got " + std::to_string(ccv.size());
        P.n_comb = static_cast<int>(ccv.size());
        std::vector<int> rows_of(n_cv, 0);
        for (int r = 0; r < P.n_comb; r++) {
            const int c = static_cast<int>(ccv[r]), a = static_cast<int>(carg[r]);
            const std::string where = "COMBINE row " + std::to_string(r) + ": ";
            if (ccv[r] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 11) return where + "comb_cv must index a CV of kind 11";
            if (carg[r] != a || a < 0 || a >= n_cv || P.cv_kind[a] == 11)
                return where + "comb_arg must index a CV that is not a COMBINE (no nesting)";
            for (double v : {ccoef[r], coff[r], cpow[r], cper[r]})
                if (!std::isfinite(v)) return where + "coefficient, offset, power and period must be finite";
            if (cper[r] < 0) return where + "comb_period must be >= 0";
            P.comb_cv[r] = c;
            P.comb_arg[r] = a;
            P.comb_coef[r] = ccoef[r];
            P.comb_off[r] = coff[r];
            P.comb_pow[r] = cpow[r];
            P.comb_period[r] = cper[r];
            rows_of[c]++;
        }
        for (int c = 0; c < n_cv; c++)
            if (P.cv_kind[c] == 11 && rows_of[c] == 0) return "CV " + std::to_string(c) + " (kind 11) has no comb_* row";
    }
    for (auto* l : {&sb, &sk, &sper})
        if (static_cast<int>(l->size()) != n_s) return "every spring_* list must hold one entry per spring";
    P.n_springs = n_s;
    for (int q = 0; q < n_s; q++) {
        const int a = static_cast<int>(sa[q]), b = static_cast<int>(sb[q]), ks = static_cast<int>(sk[q]);
        if (sa[q] != a || sb[q] != b || a < 0 || b < 0 || a >= n_cv || b >= n_cv || a == b)
            return "spring " + std::to_string(q) + ": spring_a / spring_b must be two different CV indices";
        if (sk[q] != ks || ks < 0 || ks >= G) return "spring " + std::to_string(q) + ": spring_kappa must index \"globals\"";
        if (sper[q] < 0) return "spring " + std::to_string(q) + ": period must be >= 0";
        P.spring_a[q] = a;
        P.spring_b[q] = b;
        P.spring_period[q] = sper[q];
        s->spring_kappa_slot.push_back(ks);
    }
    for (auto* l : {&tbmin, &tbmax, &tbn, &tblo, &tbhi})
        if (static_cast<int>(l->size()) != n_tb) return "every table_* list (except table_periodic) must hold one entry per axis";
    P.table_dim = n_tb;
    if (n_tb > 0) {
        if (tbper.size() != 1) return "table_periodic must hold one flag (OpenMM tables have one periodic flag)";
        P.table_periodic = tbper[0] != 0 ? 1 : 0;
        size_t cells = 1;
        for (int a = 0; a < n_tb; a++) {
            const int c = static_cast<int>(tbcv[a]), n = static_cast<int>(tbn[a]);
            if (tbcv[a] != c || c < 0 || c >= n_cv) return "table axis " + std::to_string(a) + ": table_cv out of range";
            if (tbn[a] != n || n < 3) return "table axis " + std::to_string(a) + ": table_n must be an integer >= 3";
            if (!(tbmax[a] > tbmin[a])) return "table axis " + std::to_string(a) + ": table_max must exceed table_min";
            if (!P.table_periodic && !(tblo[a] >= tbmin[a] && tbhi[a] <= tbmax[a] && tbhi[a] > tblo[a]))
                return "table axis " + std::to_string(a) + ": need table_min <= table_lo < table_hi <= table_max";
            P.table_cv[a] = c;
            P.table_n[a] = n;
            P.table_min[a] = tbmin[a];
            P.table_max[a] = tbmax[a];
            P.table_lo[a] = tblo[a];
            P.table_hi[a] = tbhi[a];
            cells *= static_cast<size_t>(n - 1);
        }
        s->table_len = n_tb == 1 ? 2 * static_cast<size_t>(P.table_n[0]) : (n_tb == 2 ? 16 * cells : 64 * cells);
    }
    P.n_pb = n_pb;                                        // 0.8.7: PBMetaD families (docs/design_pbmetad_molink.md §2)
    if (n_pb > 0) {
        for (auto* l : {&pbn, &pbmin, &pbmax, &pbper, &pblo, &pbhi})
            if (static_cast<int>(l->size()) != n_pb) return "every pb_* list (except pb_kbt) must hold one entry per family";
        if (pbkbt.size() != 1 || !(pbkbt[0] > 0)) return "pb_kbt must hold one value > 0 (kT in kJ/mol)";
        P.pb_kbt = pbkbt[0];
        size_t off = 0;
        for (int q = 0; q < n_pb; q++) {
            const std::string fam = "PBMetaD family " + std::to_string(q) + ": ";
            const int c = static_cast<int>(pbcv[q]), n = static_cast<int>(pbn[q]);
            if (pbcv[q] != c || c < 0 || c >= n_cv) return fam + "pb_cv out of range";
            for (int r = 0; r < q; r++)
                if (P.pb_cv[r] == c) return fam + "pb_cv repeats CV " + std::to_string(c) + " (one family per CV)";
            if (pbn[q] != n || n < 3) return fam + "pb_n must be an integer >= 3";
            if (!(pbmax[q] > pbmin[q])) return fam + "pb_max must exceed pb_min";
            const int per = pbper[q] != 0 ? 1 : 0;
            if (!per && !(pblo[q] >= pbmin[q] && pbhi[q] <= pbmax[q] && pbhi[q] > pblo[q]))
                return fam + "need pb_min <= pb_lo < pb_hi <= pb_max";
            P.pb_cv[q] = c;
            P.pb_n[q] = n;
            P.pb_periodic[q] = per;
            P.pb_min[q] = pbmin[q];
            P.pb_max[q] = pbmax[q];
            P.pb_lo[q] = pblo[q];
            P.pb_hi[q] = pbhi[q];
            P.pb_off[q] = static_cast<int>(off);
            off += 2 * static_cast<size_t>(n);
        }
        s->table_len = off;
    }
    P.use_box = s->any_pbc ? 1 : 0;
    // 0.7.0: the runtime's neighbor lists ("neighbor_lists": [{"name", "n_a", "n_b", "d_max"}, ...], top level)
    p = find_key(top, "neighbor_lists");
    if (p != std::string::npos) {
        const std::string l = enclosed(top, p, '[', ']');
        if (l.empty()) return "\"neighbor_lists\" is not a list";
        for (size_t q = l.find('{'); q != std::string::npos; q = l.find('{', q + 1)) {
            const std::string o = enclosed(l, q, '{', '}');
            std::vector<std::string> nm;
            const size_t pn = find_key(o, "name");
            if (pn == std::string::npos) return "a neighbor list without \"name\"";
            const size_t qs = o.find('"', pn), qe = qs == std::string::npos ? qs : o.find('"', qs + 1);
            if (qe == std::string::npos) return "neighbor list name is not a string";
            long na = 0, nb = 0;
            if (!integer_member(o, "n_a", na) || !integer_member(o, "n_b", nb)) return "a neighbor list without n_a / n_b";
            const size_t pd = find_key(o, "d_max");
            if (pd == std::string::npos) return "a neighbor list without d_max";
            s->nl_name.push_back(o.substr(qs + 1, qe - qs - 1));
            s->nl_na.push_back(static_cast<int>(na));
            s->nl_nb.push_back(static_cast<int>(nb));
            s->nl_dmax.push_back(std::strtod(o.c_str() + skip_space(o, pd), nullptr));
            q += o.size() - 1;
        }
    }
    return parse_pairs(config, s);
}

void clear_binding(GeomModule* s) {
    s->bound = false;
    s->pos = s->forces = s->energy = s->globals = s->box = s->cv = s->tables = s->nb_pairs = s->nb_counts = Slot{};
}

const char* slot_problem(const molink_buffer_slot& slot, molink_location loc, bool need_read, bool need_write) {
    if (slot.location != loc) return loc == MOLINK_LOC_HOST ? "must be host memory" : "must be device memory";
    if (slot.ptr == nullptr) return "has a null pointer";
    const bool can_read = slot.access == MOLINK_ACCESS_READ || slot.access == MOLINK_ACCESS_READWRITE;
    const bool can_write = slot.access == MOLINK_ACCESS_WRITE || slot.access == MOLINK_ACCESS_READWRITE;
    if (need_read && !can_read) return "is not readable";
    if (need_write && !can_write) return "is not writable";
    return nullptr;
}

} // namespace

extern "C" {

const char* molink_module_create_error(void) { return g_create_error.empty() ? nullptr : g_create_error.c_str(); }

molink_status molink_module_create(const molink_manifest_desc* desc, molink_module** out) {
    g_create_error.clear();
    if (!desc || !out || !desc->manifest_json) {
        g_create_error = "null argument";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (desc->abi_version != MOLINK_ABI_VERSION) {
        g_create_error = "ABI version mismatch";
        return MOLINK_ERR_INVALID_ARG;
    }
    if (desc->variant_id && std::strcmp(desc->variant_id, "native_cuda") != 0) {
        g_create_error = std::string("only variant 'native_cuda' is built, not '") + desc->variant_id + "'";
        return MOLINK_ERR_UNSUPPORTED;
    }
    auto* s = new GeomModule();
    const std::string json(desc->manifest_json, desc->manifest_len ? desc->manifest_len : std::strlen(desc->manifest_json));
    const std::string problem = parse_create(json, s);
    if (!problem.empty()) {
        g_create_error = problem;
        delete s;
        return MOLINK_ERR_INVALID_ARG;
    }
    s->describe_json = "{\"name\":\"ost_geom_bias\",\"version\":\"0.8.7\",\"variant\":\"native_cuda\",\"abi\":\"0.1\","
                       "\"n_atoms\":" + std::to_string(s->n_atoms) + ",\"n_cv\":" + std::to_string(s->p.n_cv) +
                       ",\"n_terms\":" + std::to_string(s->p.n_terms) + ",\"n_globals\":" +
                       std::to_string(s->global_names.size()) + ",\"pbc\":" + (s->any_pbc ? "true" : "false") + ",\"n_springs\":" +
                       std::to_string(s->p.n_springs) + ",\"table_dim\":" + std::to_string(s->p.table_dim) +
                       ",\"n_pb\":" + std::to_string(s->p.n_pb) + ",\"table_len\":" + std::to_string(s->table_len) + ",\"n_pair_cv\":" +
                       std::to_string(s->q.n_pcv) + ",\"n_pairs\":" + std::to_string(s->q.n_pairs) + ",\"n_rmsd\":" +
                       std::to_string(s->q.fent0) + ",\"n_path\":" + std::to_string(s->q.n_path) + ",\"n_path_frames\":" +
                       std::to_string(s->q.n_fent) + ",\"n_steinhardt\":" + std::to_string(s->q.n_st) + ",\"n_hydration\":" + std::to_string(s->q.n_hyd) +
                       ",\"n_groups\":" + std::to_string(s->p.n_grp) + ",\"n_combine_rows\":" + std::to_string(s->p.n_comb) + "}";
    *out = reinterpret_cast<molink_module*>(s);
    return MOLINK_OK;
}

molink_status molink_module_destroy(molink_module* m) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    delete s;
    return MOLINK_OK;
}

const char* molink_module_describe(const molink_module* m) { return m ? as_state(m)->describe_json.c_str() : ""; }

molink_status molink_module_bind_buffers(molink_module* m, const molink_buffer_map* map) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    clear_binding(s);
    if (!map || (!map->slots && map->n_slots > 0)) {
        s->last_error = "buffer map is null";
        return MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < map->n_slots; ++i) {
        const auto& slot = map->slots[i];
        if (!slot.name) {
            s->last_error = "buffer slot without a name";
            return MOLINK_ERR_INVALID_ARG;
        }
        const std::string name(slot.name);
        Slot* view = nullptr;
        const char* problem = nullptr;
        if (name == "positions") {
            view = &s->pos;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, true, false);
        } else if (name == "forces") {
            view = &s->forces;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else if (name == "energy") {
            view = &s->energy;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else if (name == "globals") {
            view = &s->globals;
            problem = slot_problem(slot, MOLINK_LOC_HOST, true, false);
        } else if (name == "box") {
            view = &s->box;
            problem = slot_problem(slot, MOLINK_LOC_HOST, true, false);
        } else if (name == "cv_values") {
            view = &s->cv;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, false, true);
        } else if (name == "neighbor_pairs" && s->n_list_cv + s->n_st_list > 0) {
            view = &s->nb_pairs;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, true, false);
        } else if (name == "neighbor_counts" && s->n_list_cv + s->n_st_list > 0) {
            view = &s->nb_counts;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, true, false);
        } else if (name == "tables" && s->table_len > 0) {
            view = &s->tables;
            problem = slot_problem(slot, MOLINK_LOC_DEVICE, true, false);
        } else {
            continue;
        }
        if (problem) {
            s->last_error = "buffer slot '" + name + "' " + problem;
            clear_binding(s);
            return MOLINK_ERR_INVALID_ARG;
        }
        view->ptr = slot.ptr;
        view->nbytes = slot.nbytes;
    }
    const size_t G = s->global_names.size();
    std::string bad;
    if (!s->pos.ptr || !s->forces.ptr || !s->energy.ptr) bad = "buffer map incomplete: positions, forces and energy are required";
    else if (G > 0 && !s->globals.ptr) bad = "buffer map incomplete: 'globals' is required (" + std::to_string(G) + " globals)";
    else if (s->any_pbc && !s->box.ptr) bad = "buffer map incomplete: 'box' is required (a CV uses PBC)";
    else if (s->table_len > 0 && !s->tables.ptr) bad = "buffer map incomplete: 'tables' is required (the config has a table)";
    else if (s->n_list_cv + s->n_st_list > 0 && (!s->nb_pairs.ptr || !s->nb_counts.ptr))
        bad = "buffer map incomplete: 'neighbor_pairs' and 'neighbor_counts' are required (a CV uses a neighbor list)";
    else if (s->n_list_cv + s->n_st_list > 0 && (s->nb_pairs.nbytes % (2 * sizeof(int)) != 0 ||
                                  s->nb_counts.nbytes != 2 * sizeof(int) * s->nl_name.size()))
        bad = "buffer slot 'neighbor_pairs' / 'neighbor_counts' size does not match the neighbor lists";
    else if (s->table_len > 0 && s->tables.nbytes != s->table_len * sizeof(double))
        bad = "buffer slot 'tables' nbytes " + std::to_string(s->tables.nbytes) + " != " + std::to_string(s->table_len) +
              " doubles (the table's spline coefficients)";
    else if (s->pos.nbytes != 3 * sizeof(float) * static_cast<size_t>(s->n_atoms))
        bad = "buffer slot 'positions' nbytes " + std::to_string(s->pos.nbytes) + " != 3 * sizeof(float) * n_atoms";
    else if (s->forces.nbytes != s->pos.nbytes) bad = "buffer slot 'forces' nbytes != positions";
    else if (s->energy.nbytes != sizeof(double)) bad = "buffer slot 'energy' nbytes must be sizeof(double)";
    else if (G > 0 && s->globals.nbytes != G * sizeof(double))
        bad = "buffer slot 'globals' nbytes " + std::to_string(s->globals.nbytes) + " != " + std::to_string(G) + " doubles";
    else if (s->box.ptr && s->box.nbytes != 9 * sizeof(double)) bad = "buffer slot 'box' nbytes must be 9 doubles";
    else if (s->cv.ptr && s->cv.nbytes != static_cast<size_t>(s->p.n_cv) * sizeof(double))
        bad = "buffer slot 'cv_values' nbytes must be n_cv doubles";
    if (!bad.empty()) {
        s->last_error = bad;
        clear_binding(s);
        return MOLINK_ERR_INVALID_ARG;
    }
    s->bound = true;
    s->last_error.clear();
    return MOLINK_OK;
}

molink_status molink_module_select_variant(molink_module* m, const char* variant_id) {
    auto* s = as_state(m);
    if (!s || !variant_id) return MOLINK_ERR_INVALID_ARG;
    if (std::strcmp(variant_id, "native_cuda") != 0) {
        s->last_error = "only variant 'native_cuda' is built";
        return MOLINK_ERR_UNSUPPORTED;
    }
    return MOLINK_OK;
}

molink_status molink_module_enqueue(molink_module* m, molink_stream stream, const molink_event* wait, size_t n_wait,
                                    molink_event* signal) {
    auto* s = as_state(m);
    if (!s) return MOLINK_ERR_INVALID_ARG;
    (void)signal;
    std::lock_guard<std::mutex> lk(s->mu);
    if (!s->bound) {
        s->last_error = "no active binding: call bind_buffers before every enqueue (rule B1)";
        return MOLINK_ERR_CONTRACT;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    molink_status status = MOLINK_OK;
    if (n_wait > 0 && !wait) {
        s->last_error = "wait list is null";
        status = MOLINK_ERR_INVALID_ARG;
    }
    for (size_t i = 0; status == MOLINK_OK && i < n_wait; ++i) {
        const cudaError_t err = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait[i]), 0);
        if (err != cudaSuccess) {
            s->last_error = std::string("cudaStreamWaitEvent: ") + cudaGetErrorString(err);
            status = MOLINK_ERR_DEVICE;
        }
    }
    if (status == MOLINK_OK) {
        GeomParams P = s->p;
        const double* gl = static_cast<const double*>(s->globals.ptr);
        for (int t = 0; t < P.n_terms; t++) {
            P.term_kappa[t] = gl[s->term_kappa_slot[t]];
            P.term_at[t] = gl[s->term_at_slot[t]];
        }
        if (s->box.ptr) std::memcpy(P.box, s->box.ptr, 9 * sizeof(double));
        for (int q = 0; q < P.n_springs; q++) P.spring_kappa[q] = gl[s->spring_kappa_slot[q]];
        P.table = static_cast<const double*>(s->tables.ptr);
        std::string dev;
        if (s->q.n_pcv > 0 || s->q.n_path > 0 || s->q.n_st > 0) dev = ensure_device(s, cs);
        if (dev.empty() && s->gq.n_grp > 0) dev = ensure_groups(s, cs);
        if (!dev.empty()) {
            s->last_error = dev;
            status = MOLINK_ERR_DEVICE;
        } else {
            P.pair_s = s->p.pair_s;
            P.pair_dEds = s->p.pair_dEds;
            P.grp_x = s->p.grp_x;
            P.grp_f = s->p.grp_f;
            GroupParams G = s->gq;
            if (s->box.ptr) std::memcpy(G.box, s->box.ptr, 9 * sizeof(double));
            PairParams Q = s->q;
            if (s->box.ptr) {
                std::memcpy(Q.box, s->box.ptr, 9 * sizeof(double));
                for (int i = 0; i < 3; i++) Q.inv_box[i] = 1.0 / Q.box[4 * i];
                for (int i = 0; i < 9; i++) Q.fbox[i] = static_cast<float>(Q.box[i]);         // 0.8.3 prefilter
                for (int i = 0; i < 3; i++) Q.finv[i] = static_cast<float>(Q.inv_box[i]);
            }
            Q.nb_pairs = static_cast<const int*>(s->nb_pairs.ptr);
            Q.nb_counts = static_cast<const int*>(s->nb_counts.ptr);
            Q.nb_capacity = static_cast<long long>(s->nb_pairs.nbytes / (2 * sizeof(int)));
            const float* pos = static_cast<const float*>(s->pos.ptr);
            float* frc = static_cast<float*>(s->forces.ptr);
            cudaError_t err = cudaMemsetAsync(s->forces.ptr, 0, s->forces.nbytes, cs);
            if (err == cudaSuccess && (Q.n_pcv > 0 || Q.n_path > 0 || Q.n_st > 0)) {
                if (Q.n_pairs > 0) pairValueKernel<<<Q.n_pairs / kReduceThreads, kReduceThreads, 0, cs>>>(pos, Q);
                if (Q.n_seg > 0 && Q.ss_any_drmsd) ssKernel<<<Q.n_seg, 128, 0, cs>>>(pos, Q);
                if (Q.n_seg > 0 && Q.ss_any_rmsd) ssRmsdKernel<<<Q.n_seg, 32, 0, cs>>>(pos, Q);   // 0.8.1
                if (Q.n_msd > 0) msdKernel<<<Q.n_msd, kMsdThreads, 0, cs>>>(pos, Q);
                if (Q.n_hyd > 0 && s->n_list_cv > 0) {     // 0.7.0: masks from the neighbor lists
                    cudaMemsetAsync(Q.hyd_mask, 0, static_cast<size_t>(Q.hyd_wtot) * kHydMaxTiles * sizeof(unsigned), cs);
                    const int grid = static_cast<int>(std::min<long long>((Q.nb_capacity + 255) / 256, 65535));
                    for (int k = 0; k < Q.n_hyd; k++)
                        if (Q.hyd_list[k] >= 0) hydMaskKernel<<<grid > 0 ? grid : 1, 256, 0, cs>>>(Q, k);
                }
                if (Q.n_hyd > 0) {
                    hydKernel<<<Q.hyd_nblk, 32 * kHydWarps, 0, cs>>>(pos, Q);
                    hydSoluteKernel<<<(Q.hyd_ltot + 3) / 4, 128, 0, cs>>>(Q);   // 4 warps = 4 solute atoms per block
                }
                if (Q.n_pcv > 0) pairReduceKernel<<<Q.n_pcv, kReduceThreads, 0, cs>>>(Q);
                if (Q.n_path > 0) pathKernel<<<Q.n_path, 32, 0, cs>>>(Q);   // 0.8.0
                if (Q.n_st > 0 && s->n_st_list > 0) {          // 0.8.3: masks from the neighbor lists
                    cudaMemsetAsync(Q.st_mask, 0, static_cast<size_t>(s->st_mask_words) * sizeof(unsigned), cs);
                    const int grid = static_cast<int>(std::min<long long>((Q.nb_capacity + 255) / 256, 65535));
                    for (int k = 0; k < Q.n_st; k++)
                        if (Q.st_list[k] >= 0) {
                            stMaskKernel<<<grid > 0 ? grid : 1, 256, 0, cs>>>(Q, k);
                            if (Q.st_llist[k] >= 0) stLMaskKernel<<<grid > 0 ? grid : 1, 256, 0, cs>>>(Q, k);   // 0.8.5
                        }
                }
                if (Q.n_st > 0) {                              // 0.8.3 v5: kStCPW centres per warp
                    stCentreKernel<<<(Q.st_ctot + kStWarps * kStCPW - 1) / (kStWarps * kStCPW), 32 * kStWarps, 0, cs>>>(pos, Q);
                    if (Q.n_st_local > 0)                  // 0.8.4: A_i, B_i of the LOCAL_Q centres
                        stLocalKernel<<<(Q.st_ctot + kStWarps - 1) / kStWarps, 32 * kStWarps, 0, cs>>>(pos, Q);
                    stSumKernel<<<Q.n_st, 256, 0, cs>>>(Q);
                }
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && G.n_grp > 0) {
                groupKernel<<<G.n_grp, kReduceThreads, 0, cs>>>(pos, G);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess) {
                geomBiasKernel<<<1, 1, 0, cs>>>(pos, P, frc, static_cast<double*>(s->energy.ptr), static_cast<double*>(s->cv.ptr));
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_st > 0) {        // 0.8.2: Steinhardt forces (after geomBiasKernel's dE/dQ)
                stForceKernel<<<(Q.st_ctot + kStWarps - 1) / kStWarps, 32 * kStWarps, 0, cs>>>(pos, Q);   // 0.8.5: per centre
                stApplyKernel<<<(Q.st_nrows + 255) / 256, 256, 0, cs>>>(Q, frc);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_fent > 0) {      // 0.8.0: dE/dd of the path frames
                pathGradKernel<<<(Q.n_fent + 127) / 128, 128, 0, cs>>>(Q);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_rows > 0) {
                pairForceKernel<<<(Q.n_rows + 3) / 4, 128, 0, cs>>>(Q, frc);   // 4 warps = 4 rows per block
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && G.n_rows > 0) {
                groupForceKernel<<<(G.n_rows + 3) / 4, 128, 0, cs>>>(G, frc);  // 4 warps = 4 atoms per block
                err = cudaGetLastError();
            }
            if (err != cudaSuccess) {
                s->last_error = std::string("CUDA: ") + cudaGetErrorString(err);
                status = MOLINK_ERR_DEVICE;
            }
        }
    }
    clear_binding(s);
    return status;
}

molink_status molink_module_validate(molink_module* m, const molink_reference* ref, molink_report** out) {
    (void)m; (void)ref; (void)out;
    return MOLINK_ERR_UNSUPPORTED;
}

molink_status molink_report_free(molink_report* r) {
    (void)r;
    return MOLINK_OK;
}

const char* molink_module_last_error(const molink_module* m) { return m ? as_state(m)->last_error.c_str() : "null module"; }

} // extern "C"
