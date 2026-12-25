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
 *   term_cv, term_kind (0 harmonic, 1 upper_wall, 2 lower_wall, 3 linear: kappa d, 0.8.23), term_exp, term_eps, term_offset, term_period,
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
 * 0.8.35 (2026-12-24): the first zeroing of the Steinhardt force accumulators runs on the stream of the enqueue (cudaMemsetAsync), as
 * every other one: with MOLINK async that stream does not wait for the default stream. No numbers change.
 * 0.8.34 (2026-12-23, performance): site_match (pcv_fn 7): pairs beyond r_off + kStPreMargin (float test) are not evaluated;
 * pairValueKernel puts the atoms in reach on a list per CV (match_buf), which matchKernel sorts, so the order of the sums does not depend
 * on the order of arrival; the force kernels skip atoms that are only in site_match pairs and out of reach. Other CVs unchanged.
 * 0.8.33 (2026-12-23): pcv_fn 7 = site_match (spec/cv.py): how many of M sites are filled by different atoms. The CV's pairs are
 * site 1 x every movable atom, site 2 x every movable atom, ...; pcv_nn = M (1-32), pcv_r0 = max_atoms (1-128), pair_w = the
 * strength (the same for all, > 0), pcv_cut_start / end = r_on / r_off (0 < r_on < r_off). pairValueKernel writes K = strength S(r) per pair,
 * matchKernel (one block per CV, after pairReduceKernel) collects the atoms with K > 0, solves the matching (sweeps, then Newton
 * with elimination until the step is < 1e-13), writes the value into pair_s and multiplies the pair gradients by d value / d K; more
 * than max_atoms atoms in reach: NaN. Other pcv_fn unchanged.
 * 0.8.32 (2026-12-23): the native leg of dipole, point_distance, plane_angle, puckering (spec/cv.py) and min_distance.
 * Optional keys, one block per CV: cv_par (3 per CV, parameters) and cv_mate (one per CV, -1 = none). A CV of more than 4 points
 * has a second row, its mate (kind 32: 3 points, kind 33: 2 points): cv_mate links the two rows to each other, the CV's row holds
 * points 0-2, the mate points 3-5; each row's lane evaluates the CV and keeps the gradients of its own points; the mate's s is 0
 * and it takes the CV's dE/ds. cv_kind 22 / 23 / 24 / 25: par0 |P1 - P0| and par0 (P1 - P0)_x / y / z, not imaged (dipole: P1, P0 =
 * centres of the same chained atoms weighted with the positive and the negative charges, par0 = their sum; gradient 0 at 0);
 * 26 / 27 / 28 / 29: norm, x, y, z of P0 - par, imaged if cv_pbc; 30 / 31: angle between the normals (P1 - P0) x (P2 - P0) and
 * (P4 - P3) x (P5 - P3), 31: min(angle, pi - angle); 34-37 puckering of a 5-ring phs, amp, Zx, Zy (mate 33), 38-43 of a 6-ring qx, qy,
 * qz, phi, theta, amplitude (mate 32), atoms in ring order, chained if cv_pbc. pcv_fn 4 / 5 / 6: min_distance min b / L, alt_min
 * -L / b, max b L with L = log sum exp(z), z = b / r, -b r, r / b, b = pcv_r0 (pair_w 1): pairShiftKernel / pairShiftReduceKernel find m
 * = max z first, the pair terms are exp(z - m) and L = m + log(sum). Kinds 0..21 and pcv_fn 0..3 unchanged.
 * 0.8.31 (2026-12-23, performance): kernel-sum OPES with many kernels: when more than ok_split kernels are in use,
 * geomBiasKernel is launched twice. First on kOkBlocks blocks: each evaluates the CVs, sums every kOkBlocks-th stripe of the
 * kernels as before and writes (max m, sum S, G) to scratch, nothing else; then the usual single block, whose thread t takes
 * the partial sum of block t in place of its own stripe. Up to ok_split kernels: 0.8.30 bit for bit; above, the sums are
 * grouped differently (rounding, 1e-14 relative). Optional key ok_split [n] (default kOkSplit; for tests and timing).
 * 0.8.30 (2026-12-22, performance only, same bits): kernel-sum OPES (ok_*): the factors exp(m_t - M) of the final merge are
 * computed by their own threads; thread 0 only adds, in the same order.
 * 0.8.29 (2026-12-22): cv_kind 14-21, geometric CVs of spec/cv.py that had only the TorchForce leg; points are atoms or groups as
 * for kinds 0-5, vectors minimum-imaged if cv_pbc. 14 / 15 / 16 displacement x / y / z of P1 - P0; axis_projection with
 * u = P1 - P0, w = P2 - P0: 17 proj = w . u / |u|, 18 ext = |w - proj u / |u|| (gradient 0 at ext = 0); 19 vector_angle between
 * P1 - P0 and P3 - P2; plane_distance (P3 - P0) . n, n = unit((P1 - P0) x (P2 - P0)): 20 signed, 21 abs (gradient 0 at 0).
 * Kinds 0..13 unchanged. Also pcv_fn 2 = native contacts: pair_w is the distance d0 = lambda r0 (nm, > 0), pcv_r0 is beta (1/nm),
 * term 1 / (1 + exp(beta (r - d0))) with weight 1 / (number of pairs); pcv_fn 3 = screened Coulomb: pair_w = C q_i q_j (kJ/mol nm),
 * pcv_r0 = kappa (1/nm, >= 0), term pair_w exp(-kappa r) / r. As pcv_fn 1: no cutoff, no pair_share, padding pairs are 0.
 * 0.8.28 (2026-12-22, performance only, same bits): hydKernel tests the solvent atoms of a warp (kHydPerWarp) against a sphere
 * around the solute group in one pass, one per lane, and visits only those inside: SERT has 10 hydration CVs of 33781 waters x 1-21
 * atoms, where a warp per water did nothing for 98 % of them. An atom outside is farther than r_off from every solute atom (triangle
 * inequality for minimum-image distances), where q = 1 exactly: value 0, gradient 0, as before. No cull when the sphere (group
 * radius + r_off) reaches half the shortest box diagonal, where the minimum-image formula need not give the nearest image.
 * hydKernel<NT>: groups of up to 32 solute atoms use a version with 3 KB of shared memory per block instead of 25 (many more blocks at
 * once). hyd_hot marks the solvent atoms with a gradient this time; pairForce kernels skip rows that hold nothing but slots of others.
 * 0.8.27 (2026-12-22, plan 12-16 T145): optional ok_per [d flags]: kernel dimension j is an angle (radians, period 2 pi),
 * its exponent term is is_kj (1 - cos(y_j - c_kj)) = 2 is_kj sin^2((y_j - c_kj) / 2) instead of 1/2 is_kj (y_j - c_kj)^2:
 * equal for narrow kernels, smooth and periodic everywhere. Not with ok_dz (a projection has no period of its own).
 * Without ok_per: 0.8.26 unchanged.
 * 0.8.26 (2026-12-15, asked by IBS-OPES, user chose "openmm-ES 放宽维数" for the 6D/7D mainline bias): ok_* kernel
 * dimension d (ok_cv without ok_dz, or ok_dz) 1-8 (was 1-4); table layout and formula unchanged. The per-thread G_j go
 * through lrD (64 threads x 4) in batches of 4: d <= 4 is one batch, the 0.8.25 arithmetic and order (bitwise);
 * d = 5-8 merges G_0..3, syncs, then G_4..7 with the same per-thread factors. No new shared arrays (okG 4 -> 8).
 * 0.8.25 (2026-12-12, user "3d表他做了torch版本没坐上molink版本"; IBS-OPES online 3D OPES, their LiveOPES3DModule):
 * optional kernel-sum OPES on ok_cv (1-4 module CVs y, usually COMBINE rows), ok_cap [K]: E = pref logaddexp(log p -
 * log Z, log eps), log p = logsumexp_k (logw_k - 1/2 sum_j is_kj (y_j - c_kj)^2), diagonal widths, every kernel (no
 * cutoff). `tables` = [n, log Z, log eps, pref, K x (c (d), is (d), logw)] (n <= K kernels in use, the first n rows);
 * an update is one table upload (no globals, so it also works inside a CustomCVForce: write the inner clone). One
 * online log-sum-exp per thread over its kernels, merged by thread 0 (block order fixed: deterministic). Exclusive
 * with table_* / pb_* / lr_* (shares the lowrank shared arrays). Without ok_*: 0.8.24 unchanged.
 * Optional ok_dz [d] (1-4, 12-12, asked by IBS-OPES: the projection is fitted after the Context exists): ok_cv are then
 * n inputs r (up to kMaxCV module CVs) and y = A r + b with A (d x n) and b (d) in the table after the header:
 * `tables` = [n, log Z, log eps, pref, A (d x n), b (d), K x (c, is, logw)]; dE/dr_i = sum_j dE/dy_j A_ji.
 * 0.8.24 (docs/design_lowrank_opes.md 子空间模式, 2026-12-09): optional lr_dz [dz] (1 <= dz <= non-periodic CVs, no
 * angle CVs): factors are dz projections z_kf = sum_i Q_k[i, f] (s_i / scale_i - mu_k[i]); `tables` Q is K x dn x dz
 * (readout-as-bias: the projection W lives in Q, replaced at every commit). Without lr_dz: 0.8.23 unchanged.
 * 0.8.23 (docs/design_lowrank_opes.md, 2026-12-09): term_kind 3 linear, E = kappa d (d = s - at, wrapped if
 * term_period > 0), dE/ds = kappa: with kappa 1, at 0 the module's energy is the CV value, so a MOLINKForce can be a
 * CustomCVForce collective variable (lowrank_opes MOLINK leg). Kinds 0..2 unchanged.
 * 0.8.23 also: optional lowrank_opes density (exclusive with table_* / pb_*): lr_cv (module CV per bias CV, d), lr_per
 * (flags), lr_scale (d; periodic entries ignored), lr_rank [R], lr_clusters [K] (R % K == 0, R <= 64, R d <= 256), lr_basis
 * [NB, lo, hi, h], lr_kp [kT (1 - 1/gamma)], lr_eps [eps]. `tables` = [on, zed, pi (R), mu (K x dn), Q (K x dn x dn),
 * w (R x d x NB)], dn = non-periodic CVs. V = on kp ln(sum_r pi_r prod_j g_rj(z_{k(r) j}) / zed + eps) with
 * z_kj = sum_i Q_k[i, j] (s_i / scale_i - mu_k[i]) over the non-periodic block, z = wrap(s) for angles, g_rj =
 * max(sum_b w_rjb N(z; c_b, h), 1e-300) (periodic: NB wrapped Gaussians on [-pi, pi), width 2 pi / NB, images
 * -1, 0, 1): the Sidecar's direct evaluation (sidecar/methods/lowrank_opes.py), no spline. One thread per factor
 * (r, j) summing the basis terms within 10 widths of z (omitted terms < exp(-50) relative), one thread per component
 * for pi_r prod_j g_rj, thread 0 forms V and dV/ds.
 * 0.8.22 (docs/design_opes_gpu_table.md, user "可" 2026-11-27): optional table_src (one flag) with opes_scale (kT prefactor),
 * opes_eps, opes_cut2, opes_vac, opes_cap (kernel capacity), opes_n (a "globals" index: kernels in use, -1 = all-zero
 * table), opes_x (the Sidecar grid's node coordinates, nx + ny), opes_dx (its spacings). table_src 1 (needs table_fit 1):
 * `tables` = [n, zed, kdenorm, 5 x opes_cap kernel rows]; at a refit the module computes V at the nodes from the kernels
 * (OpesTableHost, OPESMethod.grid_values up to rounding) and fits them as 0.8.21. Absent keys: 0.8.21 input unchanged.
 * 0.8.21 (docs/design_gpu_spline.md, user "走起" 2026-11-27): optional table_fit (one flag), table_seq (one "globals" index),
 * table_x (nx + ny node coordinates, = numpy.linspace(table_min, table_max, table_n) of the runtime). table_fit 1 (2D,
 * non-periodic tables only): `tables` holds the nx * ny node values (x fastest) and the module fits the 16 coefficients
 * per cell on the device (SplineFitHost: ost_spline2d_mt's arithmetic with explicit round-to-nearest intrinsics, so the
 * same doubles; ost_spline2d_gpu exposes it for tests) into module-owned memory, on the module's stream before
 * geomBiasKernel, at the first enqueue and whenever globals[table_seq] changed. Absent keys: 0.8.20 input unchanged.
 * 0.8.20 (docs/design_drmsd.md, user "走起" 2026-11-26): optional pcv_fn / pcv_sqrt (one per pair CV; absent = 0, so
 * older configs are byte-for-byte the same input). pcv_fn 1 = distance-RMSD terms: that CV's pair_w entry is the
 * reference distance d0 (nm, > 0), the term is (r - d0)^2 with weight 1 / (number of its pairs) (its pcv_r0 / pcv_nn are
 * not used, pcv_cut_* must be 0), so s = MSD; pcv_sqrt 1 (only with pcv_fn 1) makes geomBias read s = sqrt(MSD) (0 at
 * MSD = 0) and pass dE/dMSD = dE/ds / (2 s) (0 at s = 0) to pairForceKernel. A padding pair (0, 0) has d0 = 0 and r = 0:
 * term 0, gradient 0. pair_share is refused together with pcv_fn 1.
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
 *   period P > 0; non-periodic; arguments are any CV of the module (kind 11 too since 0.8.8, see below). Keys:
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
 * Tuned on the RTX 5090 (nsys, DHFR q6 over 2000 water oxygens, experiments/2026-11-13_steinhardt RESULTS): one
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
 *
 * 0.8.8 (docs/design_cvgraph.md, user decisions CG1-CG5 2026-11-20 "可以"): nested COMBINE (S6, contract §1 relaxed by
 * CG2): comb_arg may index a kind-11 CV, provided each combine's rows are contiguous and an inner combine's rows all come
 * before the rows that read it (create checks both; self reference refused). The forward pass is unchanged (rows in
 * order accumulate into s, which is 0 for kind 11); the chain rule runs layer by layer, outermost first (layer = depth:
 * 0 if no argument is a combine). A configuration without nesting is one layer: same rows, same order, same numbers as 0.8.7.
 * Also 0.8.8 (S2): optional pair_share = [1]: pair terms (padding included) with the same (i, j), PBC flag and switch
 * (r0, nn, cutoff) form one unique pair; pairSharedKernel (one thread per unique pair) evaluates v, f and df/dr2 once,
 * pairValueKernel reads them and does the 0.3.0 per-term arithmetic (w f, w df/dr2 2 v), so values, gradients and forces
 * are the same numbers as without sharing; pairForceKernel is unchanged. Absent / [0]: 0.8.7 behaviour.
 *
 * 0.8.9 (2026-11-22; user 2026-11-20 "可以" to the profile, then "做起来"): Steinhardt list mode (st_list 1) takes its q~
 * pairs from a per-centre CSR built every step from the neighbor list (stCsrCount / Scan / Fill / Sort kernels) instead
 * of the 0.8.3 centre x neighbour bit mask, whose ceil(n_b / 32) words per centre were scanned by stCentreKernel and
 * stForceKernel (n_a n_b / 32 dependent loads; the ncu of q6 over the 7023 water O of DHFR on the RTX 5090 showed the
 * kernels latency-bound, experiments/2026-11-20_cvgraph/profile_neighbor/RESULTS.md). Rows are sorted ascending and
 * deduplicated (one warp per centre, rank sort in shared memory), and pairs well beyond the cutoff are dropped while the
 * CSR is built (float test at the prefilter radius + kStPreMargin, so nothing the kernels' prefilter accepts is lost); the
 * kept rows are the old mask's set bits that can contribute, in the old order: same pairs, same sums, same numbers as 0.8.8, and
 * list == all pairs still. The q~ mask words and their kStMaskWords limit are gone; LOCAL_Q pairs keep their 0.8.5 mask.
 *
 * 0.8.10 (2026-11-22, user "做stForceKernel试试"): with the CSR a centre has ~10 candidate pairs, so one centre per warp
 * left most lanes idle in the FP64-bound pair work. stPairGradT fuses stYlmT's loop and accumulates T in it (no yr / yi /
 * qr / qi arrays: stForceKernel 164-166 -> 124-128 registers on sm_75..120; alone no faster), stForceKernel takes
 * kStFPW centres per warp (ring entries (centre, partner); the centre's force by per-pair fixed-point atomics instead of
 * a warp sum of the same integers) and kStCPW = kStFPW = 2 (RTX 5090 nsys, complex DHFR workload: stForceKernel 170 ->
 * 96 us, stCentreKernel 69 -> 44 us; 4 and 8 per warp within a few us). Integer force sums and unchanged left-to-right
 * q~ sums: bit for bit 0.8.8 / 0.8.9 (experiments/2026-11-22_q6_csr/RESULTS.md).
 *
 * 0.8.11 (2026-11-22, user "hydration和 pathmsd看看？" / "q6 之后处理先处理这个"): pathKernel runs one warp per path CV
 * (exp and coefficients on the lanes, sums still sequential in frame order on lane 0: same numbers; RTX 5090 12.6 ->
 * 3.1 us). A hydration split into per-solvent-atom warps was tried and dropped (user H1: ~4 us for nw x nl x 3 doubles of
 * scratch; experiments/2026-11-22_hyd_path/RESULTS.md). Also 0.8.11: jacobi4 / rotation_q are force-inlined with fully unrolled pair / index loops and a rank-based stable
 * sort, and msdKernel stores its partial sums with compile-time indices: msdKernel / ssRmsdKernel no longer use local
 * memory (stack 368 / 256 -> 0 bytes, sm_120). Same operations in the same order (RMSD / PATHMSD / gyrate / secondary).
 *
 * 0.8.12 (2026-11-22, user J1 "做"): the optimal-rotation quaternion of RMSD / PATHMSD frames without the w' != w rotation
 * term and of the secondary-structure OPTIMAL segments by QCP (qcp_q0), jacobi4 only as the fallback for a near-degenerate
 * lowest eigenpair and for the rotation term (which needs every eigenpair). Not bit for bit 0.8.11: R comes from another
 * eigensolver (eigenvector within 1.6e-13 of eigh's in the CPU check, see qcp_q0); values / forces checked against 0.8.11,
 * TorchForce and PLUMED (experiments/2026-11-22_hyd_path/RESULTS.md).
 *
 * 0.8.13 (2026-11-22, user "继续搞啊"): geomBiasKernel uses powi_fast for COMBINE / wall exponents 0, 1, 2 (bit for bit
 * for 0 and 1; x * x for 2 may differ from pow by an ulp); the Steinhardt CSR count pass stages the kept entries and the
 * fill pass reads only those (same CSR, same numbers). experiments/2026-11-22_geombias/RESULTS.md.
 * 0.8.14 (2026-11-22, PTP1B base code B1, docs/design_ptp1b_base.md §1; user "好了继续"): optional key comb_func (one
 *   int per COMBINE row; absent = all 0): 0 = the power row c wrap(.)^n as before, 1 = c cos(n wrap(.)), 2 =
 *   c sin(n wrap(.)) with comb_pow holding the multiplier n (kind trig of openmm-ES = a kind-11 CV with one such row).
 *   Configs without comb_func take the same code path as 0.8.13 (bit for bit).
 *   comb_func 3 = CVPATH row (B2, docs/design_ptp1b_base.md §2; PLUMED FUNCPATHGENERAL): one row per path CV (a kind-11
 *   CV), comb_pow = the path index q, comb_arg = its first argument; path q is given by cp_lambda, cp_comp (0 s, 1 z),
 *   cp_nargs (m <= 8), cp_nframes (K = 2..64), and concatenated cp_args (module CV indices), cp_coef (c_j), cp_period
 *   (per argument) and cp_frames (K x m, frame-major). D_i = sum_j (c_j wrap(s_arg_j - f_ij))^2, w_i =
 *   exp(-lambda (D_i - D_min)), s = sum_i (i + 1) w_i / sum w, z = D_min - ln(sum w) / lambda; at most 8 paths per
 *   module. The frames live in device memory (uploaded once); thread 0 of geomBiasKernel evaluates the path and its
 *   gradient with respect to the m arguments, which the COMBINE chain rule passes on in its layer.
 * 0.8.15 (2026-11-22, user "可以"; experiments/2026-11-22_geombias_split: the single-thread geomBiasKernel spent 5.5 us
 *   per torsion, 1.7 us per trig row and 33 us per CV-space path on the 5090, 140 us at PTP1B C5): geomBiasKernel runs
 *   one block of kGeomThreads (64) threads: atoms, CV geometry, the row functions of each COMBINE layer, CVPATH frames
 *   (one warp per path, lanes over frames) and the force accumulation per atom are spread over threads; every sum
 *   and chain-rule accumulation keeps the 0.8.14 order on one thread, so results are bit for bit those of 0.8.14.
 * 0.8.16 (2026-11-23 candidate, experiments/2026-11-23_c2_torsion_perf; user "你可以做加速线路"): of geomBiasKernel's
 *   cycles at PTP1B C2's 20 torsion / trig CVs (2080 Ti) 36% were thread 0 evaluating every energy term (FP64 wrap,
 *   floor, division) and chain-rule product serially, 22% the per-atom force loop scanning all CV slots. Now each
 *   term's and each chain row's arithmetic runs on its own thread (factors kept as the fused multiply-add operands of
 *   the 0.8.15 expressions) and thread 0 only accumulates them in the 0.8.15 order; each atom loops over its own (CV,
 *   slot) list built at create (fa_off / fa_ca, CV then slot ascending, the 0.8.15 order). Target: bit for bit 0.8.15.
 * 0.8.17 (2026-11-24 candidate, experiments/2026-11-24_layer_streams; user "是的 走 c3-5    开始处理"): every kernel of
 *   the module ran in order on the Context's stream, on the critical path (5090 PTP1B C5, 0.8.15: ~119 us of the
 *   282 us step). The independent value chains now run concurrently: msdKernel, the hydration chain and the
 *   Steinhardt chain each on a module-owned stream forked from the Context's stream by an event and joined back
 *   (pairReduce / path wait for msd + hydration, geomBias for Steinhardt); pair / ss kernels stay on the Context's
 *   stream. Kernels unchanged and they write disjoint buffers, so results are bit for bit those of 0.8.16.
 *   hydKernel (the longest branch at C5): a float prefilter at r_off + 1e-3 nm (as Steinhardt's, 0.8.3) skips the
 *   FP64 q of far pairs (q = 1, dq = 0 exactly there); a tile whose q are all 1 skips the shuffle product (exactly 1);
 *   pass 2 skips tiles without a lane in the switching window (their terms are +-0). Same numbers as 0.8.16.
 *   pairForce: rows with one entry (e.g. every solvent atom of a hydration CV) get one thread instead of a warp and its
 *   FP64 shuffle tree of zeros (pairForceRow1Kernel); the other rows as before. Same numbers.
 *   msdKernel (then the longest branch at C5; entries of 6 / 54 atoms on 256 threads): block_reduce skips the levels
 *   h >= n (they add +0.0 to partials that are never -0.0) and does h < 32 by warp shuffles (same operands, same
 *   order); the whole-chaining scan only updates the n - base used slots and skips offsets >= n - base. Same numbers.
 *   block_reduce takes the value count at compile time so the independent shuffle / add chains interleave. Same numbers.
 * 0.8.18 (2026-11-24 candidate; user "可以 把需求丢给对面"): the branch streams are created at the device's greatest
 *   stream priority (MOLINK async execution overlaps the module with OpenMM's nonbonded / PME; on the 5090 PTP1B C5
 *   timeline the overlapped branch kernels were stretched 2-4x and the MOLINK chain became the critical path).
 *   Scheduling only: same results. The force buffer clear moved from before the fork to right after it (still before
 *   geomBiasKernel, its first writer): it no longer delays the branches. * 0.8.19 (2026-11-24 candidate; user "1e-15  本质是 精度下线啊" after Claude asked about rounding-level changes in
 *   geomBiasKernel, the C5 critical path under MOLINK async execution): first the changes that keep every result bit
 *   for bit: CVPATH wraps each (frame, argument) difference once, lanes over the pairs, and reuses it in the gradient
 *   pass; dE/ds from the energy terms on one thread per CV (term order) with the energy sum on another warp; the
 *   combine forward sums and the backward chain rule on one thread per receiving CV (row order).
 */
#include "molink/abi.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>   // 0.8.22: stable radix sort of the OPES kernels by coarse cell
#include <math.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "ost_spline_axis.h"   // 0.8.21: Axis1D for the device fit (table_fit)

namespace {

const int kMaxCV = 64;
const int kMaxTerms = 128;
const int kMaxGlobals = 256;
const int kMaxUnique = 256;
const long kFormat = 1;

const int kMaxSprings = 8;
const int kMaxCvPaths = 8;            // 0.8.14: CV-space paths per module
const int kMaxCvPathArgs = 8;
const int kMaxCvPathFrames = 64;
const int kMaxLR = 256;              // 0.8.23: lowrank factors R x d
const int kMaxLRRank = 64;           // 0.8.23: lowrank components R (shared memory: geomBiasKernel is near 48 KB)
const double kLrCut = 10.0;          // 0.8.23: lowrank basis terms with |x| <= 10 widths (the rest < exp(-50))
const int kOkBlocks = 64;            // 0.8.31: blocks of the first pass of a large kernel sum (= kGeomThreads: one partial per thread)
const int kOkSplit = 1024;           // 0.8.31: more kernels than this: two passes
const int kGeomThreads = 64;          // 0.8.15: threads of geomBiasKernel (one block; = kMaxCV)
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
    int comb_layer[kMaxTerms], n_comb_layers;   // 0.8.8: nested COMBINE, layer = depth of the row's combine
    int comb_func[kMaxTerms], any_comb_func;     // 0.8.14: 0 power, 1 cos, 2 sin (trig rows), 3 CVPATH; any = some != 0
    int n_cp;                                    // 0.8.14: CV-space paths (comb_func 3), see the header
    int cp_m[kMaxCvPaths], cp_k[kMaxCvPaths], cp_f0[kMaxCvPaths], cp_comp[kMaxCvPaths];
    int cp_arg[kMaxCvPaths][kMaxCvPathArgs];
    double cp_lambda[kMaxCvPaths], cp_c2[kMaxCvPaths][kMaxCvPathArgs], cp_period[kMaxCvPaths][kMaxCvPathArgs];
    const double* cp_frames;                     // device, sum K x m (bound per enqueue)
    // 0.8.7: PBMetaD families (one 1D table each, packed in `table`), exclusive with table_dim > 0
    int n_pb;
    int pb_cv[kMaxCV], pb_n[kMaxCV], pb_periodic[kMaxCV], pb_off[kMaxCV];
    double pb_min[kMaxCV], pb_max[kMaxCV], pb_lo[kMaxCV], pb_hi[kMaxCV], pb_kbt;
    // 0.8.23: lowrank_opes density (parameters in `table`), exclusive with table_dim > 0 and n_pb > 0
    int n_lr, lr_R, lr_K, lr_dn, lr_nb, lr_nf, lr_dz;   // 0.8.24: nf factors per component, dz projections
    // per factor f: lr_jj[f] = its projection (column of Q_k) or -1 for an angle factor on CV slot lr_fcv[f]
    int lr_cv[kMaxCV], lr_jj[kMaxCV], lr_fcv[kMaxCV], lr_ni[kMaxCV];
    int lr_cvii[kMaxCV], lr_cvf[kMaxCV];   // per CV slot: position in the non-periodic block / angle factor (-1: none)
    double lr_scale[kMaxCV], lr_lo, lr_dc, lr_h, lr_kp, lr_eps;
    // 0.8.25: kernel-sum OPES (parameters and kernels in `table`), exclusive with table_dim, n_pb and n_lr
    int ok_per[8], ok_anyper;        // 0.8.27: angle dimensions of the kernel sum
    int ok_split, ok_pass;           // 0.8.31: threshold; 1 = this launch is the first pass (partial sums only)
    double* ok_part;                 // 0.8.31: device scratch, 10 per block of the first pass: m, S, G (8)
    int n_ok, ok_d, ok_proj, ok_cap, ok_cv[kMaxCV];   // ok_proj: y = A r + b from the table (ok_dz)
    // 0.8.16: per point k (atoms 0 .. n_unique - 1, then group points) its (CV, slot) entries c * 4 + a, CV then slot
    // ascending: entries fa_ca[fa_off[k] .. fa_off[k + 1])
    short fa_off[kMaxUnique + kMaxGroups + 1];
    unsigned char fa_ca[kMaxCV * 4];
    int n_tors;                       // 0.8.16: torsion CVs (kind 2), in CV order, for the gradient tasks
    unsigned char tors_cv[kMaxCV];
    unsigned char cv_sqrt[kMaxCV];          // 0.8.20: kind 7 value = sqrt of the pair sum (drmsd); 0 elsewhere; 0.8.32: 2 / 3 / 4 = pcv_fn 4 / 5 / 6
    int n_mate;                             // 0.8.32: mate rows (kinds 32, 33)
    signed char cv_mate[kMaxCV];            // 0.8.32: the other row of a CV of 5-6 points, -1: none
    double cv_par[kMaxCV][3];               // 0.8.32: parameters of kinds 22-29; [0] = b of a min_distance CV
    const double* pair_shift;               // 0.8.32: device, n_cv: m of the min_distance CVs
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
    // 0.8.8 (CVGraph S2, pair_share): terms with the same atoms, PBC flag and switch share one evaluation
    int pair_share, n_pu;
    const int* pair_u;                // device, n_pairs: the unique pair of each term
    const int* pu_i;                  // device, n_pu
    const int* pu_j;
    const int* pu_cv;                 // device, n_pu: a CV whose switch parameters the unique pair uses
    double* pu_f;                     // device scratch, n_pu: switch value f(r2)
    double* pu_g;                     // device scratch, 4 per unique pair: df/dr2, then the (imaged) vector x_j - x_i
    int n_seg, seg_part0, seg_slot0;  // segments; their partials start at pair_val[seg_part0], gradients at slot seg_slot0
    const int* pair_i;                // device, n_pairs (i < j)
    const int* pair_j;
    const int* pair_cv;               // module CV index
    const double* pair_w;
    const int* row_atom;              // device, n_rows: atoms that appear in a pair, ascending
    const int* row1;                  // 0.8.17: device, n_row1: rows with exactly one entry (thread per row)
    const int* rowM;                  // 0.8.17: device, n_rowM: the other rows (warp per row)
    int n_row1, n_rowM;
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
    int cv_fn[kMaxCV];                      // 0.8.20: 0 switch, 1 (r - d0)^2 with d0 = pair_w (drmsd)
    double cv_scale[kMaxCV];                // 0.8.20: pcv_fn 1: 1 / number of the CV's pairs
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
    unsigned* st_mask;                // device scratch: LOCAL masks only since 0.8.9 (st_lW words per centre)
    // 0.8.9: the q~ pairs of a list-mode CV as a per-centre list (CSR), built from the neighbor list every step
    int* st_coff;                     // device scratch, st_ctot + 1: counts at [ci + 1], then inclusive scan = offsets
    int* st_ccur;                     // device scratch, st_ctot: fill cursors
    int* st_clen;                     // device scratch, st_ctot: rows per centre after sort + dedupe
    int* st_cnt;                      // 0.8.13: device scratch, 1: entries staged by the count pass
    int2* st_stage;                   // 0.8.13: device scratch, st_crow_cap: (centre, row) staged by the count pass
    int* st_crow;                     // device scratch: global neighbour rows, ascending per centre
    long long st_crow_cap;            // entries that fit in st_crow (2 x the neighbor-pair capacity)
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
    float hyd_pre2[kMaxCV];                   // 0.8.17: float prefilter (r_off + kStPreMargin)^2
    const int* hyd_blk_s;                     // 0.8.28: device: the blocks of CVs with at most 32 solute atoms, then the others
    const int* hyd_blk_l;
    const int* row_hyd;                       //         device, n_rows: 1 = every entry of the row is a hydration solvent slot
    int* hyd_hot;                             //         device scratch, n_atoms: solvent atom with a nonzero gradient; zeroed per use
    int n_hyd_blk_s, n_hyd_blk_l;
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
    int any_lse;                      // 0.8.32: some pcv_fn is 4, 5 or 6
    double* pair_shift;               // 0.8.32: device scratch, n_cv: max exponent of those CVs
    int n_match, match_k[kMaxCV];     // 0.8.33: the sum CVs k with pcv_fn 7
    double* match_K;                  // 0.8.33: device scratch, n_pairs: K of each of their pairs
    int* match_buf;                   // 0.8.34: device scratch, zeroed per use: n_atoms flags (in reach of a site), then per CV
    int match_off[kMaxCV];            //   at match_off[c]: the number of movable atoms in reach, their first kMatchAtoms numbers, one flag each
    int match_p0[kMaxCV];             // 0.8.34: the CV's first pair
    float match_pre2[kMaxCV];         // 0.8.34: (r_off + kStPreMargin)^2
};
static_assert(sizeof(PairParams) <= 32764, "PairParams is a kernel parameter: at most 32764 bytes (CUDA >= 12.1)");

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
const int kMatchSites = 32, kMatchAtoms = 128, kMatchThreads = 128;

// One pair's switch: v = x_j - x_i (imaged if the CV uses PBC), f = sw(r2) (x taper), dfdr2 = d f / d r2 (0.3.0 code,
// moved here in 0.8.8 so pairValueKernel and pairSharedKernel run the same arithmetic).
__device__ inline void pairSwitch(const float* __restrict__ pos, const PairParams& q, int i, int j, int c, double v[3],
                                  double& f, double& dfdr2) {
    for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
    if (q.cv_pbc[c]) mic(v, q.box);
    const double r2 = dot3(v, v), r02 = q.cv_r02[c];
    const int m = q.cv_m[c];
    f = 0.0;
    dfdr2 = 0.0;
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
}

// 0.8.8 (CVGraph S2): one thread per unique pair; stores f, df/dr2 and v for the terms that share it.
__global__ void pairSharedKernel(const float* __restrict__ pos, const PairParams q) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= q.n_pu) return;
    double v[3], f, dfdr2;
    pairSwitch(pos, q, q.pu_i[u], q.pu_j[u], q.pu_cv[u], v, f, dfdr2);
    q.pu_f[u] = f;
    q.pu_g[4 * u] = dfdr2;
    for (int k = 0; k < 3; k++) q.pu_g[4 * u + 1 + k] = v[k];
}

// 0.8.32: exponent z(r) of min_distance (fn 4 min, 5 alt_min, 6 max) and dz/dr
__device__ inline double lseExponent(int fn, double b, double r, double& dz) {
    if (fn == 4) { dz = -b / (r * r); return b / r; }
    if (fn == 5) { dz = -b; return -b * r; }
    dz = 1.0 / b;
    return r / b;
}

// 0.8.32: the largest exponent of each min_distance CV: per block into the partials, then one block per pair CV
__global__ void pairShiftKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double part[kReduceThreads];
    const int p = blockIdx.x * kReduceThreads + threadIdx.x, t = threadIdx.x, c = q.pair_cv[p];
    if (q.cv_fn[c] < 4) return;                       // a block belongs to one CV
    double z = -INFINITY;
    if (q.pair_w[p] != 0.0) {
        const int i = q.pair_i[p], j = q.pair_j[p];
        double v[3], dz;
        for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
        if (q.cv_pbc[c]) mic(v, q.box);
        z = lseExponent(q.cv_fn[c], q.cv_r02[c], sqrt(dot3(v, v)), dz);
    }
    part[t] = z;
    __syncthreads();
    for (int h = kReduceThreads / 2; h > 0; h >>= 1) {
        if (t < h) part[t] = fmax(part[t], part[t + h]);
        __syncthreads();
    }
    if (t == 0) q.pair_val[blockIdx.x] = part[0];
}

__global__ void pairShiftReduceKernel(const PairParams q) {
    __shared__ double part[kReduceThreads];
    const int k = blockIdx.x, t = threadIdx.x;
    if (q.cv_fn[q.pcv_index[k]] < 4) return;
    double m = -INFINITY;
    for (int p = q.pcv_first[k] + t; p < q.pcv_first[k + 1]; p += kReduceThreads) m = fmax(m, q.pair_val[p]);
    part[t] = m;
    __syncthreads();
    for (int h = kReduceThreads / 2; h > 0; h >>= 1) {
        if (t < h) part[t] = fmax(part[t], part[t + h]);
        __syncthreads();
    }
    if (t == 0) q.pair_shift[q.pcv_index[k]] = part[0];
}

__global__ void pairValueKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double part[kReduceThreads];
    const int p = blockIdx.x * kReduceThreads + threadIdx.x;   // n_pairs is a multiple of kReduceThreads (padding)
    double v[3], f, dfdr2;
    double w = q.pair_w[p];
    const int c = q.pair_cv[p];
    if (q.cv_fn[c] == 1) {                            // 0.8.20 drmsd: pair_w = d0, term (r - d0)^2, weight 1 / N
        const int i = q.pair_i[p], j = q.pair_j[p];
        for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
        if (q.cv_pbc[c]) mic(v, q.box);
        const double r = sqrt(dot3(v, v)), dd = r - w;
        f = dd * dd;
        dfdr2 = r > 0.0 ? dd / r : 0.0;              // d (r - d0)^2 / d r^2; padding pairs (r = 0, d0 = 0): 0
        w = q.cv_scale[c];
    } else if (q.cv_fn[c] == 7) {                     // 0.8.33 site_match: K = w S(r)
        const int i = q.pair_i[p], j = q.pair_j[p];
        float u[3];                                   // 0.8.34: float test first; same image as mic() except where |v| is far beyond r_off
        for (int k = 0; k < 3; k++) u[k] = pos[3 * j + k] - pos[3 * i + k];
        if (q.cv_pbc[c])
            for (int a = 2; a >= 0; a--) {
                const float n = floorf(u[a] * (float) q.inv_box[a] + 0.5f);
                for (int k = 0; k < 3; k++) u[k] -= (float) q.box[3 * a + k] * n;
            }
        f = dfdr2 = v[0] = v[1] = v[2] = 0.0;
        if (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] < q.match_pre2[c] && w > 0.0) {
            for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
            if (q.cv_pbc[c]) mic(v, q.box);
            const double r2 = dot3(v, v), w2 = q.cv_end2[c] - q.cv_start2[c];
            const double t = r2 <= q.cv_start2[c] ? 0.0 : (r2 >= q.cv_end2[c] ? 1.0 : (r2 - q.cv_start2[c]) / w2), om = 1.0 - t;
            f = om * om * om * (1.0 + 3.0 * t + 6.0 * t * t);
            dfdr2 = -30.0 * t * t * om * om / w2;
            if (f > 0.0) {
                const int nw = static_cast<int>(q.cv_scale[c]) / q.cv_m[c], a = (p - q.match_p0[c]) % nw;
                int* l = q.match_buf + q.match_off[c];
                q.match_buf[i] = q.match_buf[j] = 1;
                if (atomicExch(l + 1 + kMatchAtoms + a, 1) == 0) {   // first site that reaches this atom
                    const int n = atomicAdd(l, 1);
                    if (n < kMatchAtoms) l[1 + n] = a;
                }
            }
        }
        q.match_K[p] = w * f;
    } else if (q.cv_fn[c] >= 2) {                     // 0.8.29: 2 native contacts, 3 screened Coulomb
        const int i = q.pair_i[p], j = q.pair_j[p];
        for (int k = 0; k < 3; k++) v[k] = (double) pos[3 * j + k] - (double) pos[3 * i + k];
        if (q.cv_pbc[c]) mic(v, q.box);
        const double r = sqrt(dot3(v, v)), b = q.cv_r02[c];
        f = dfdr2 = 0.0;
        if (r > 0.0 && w != 0.0) {                    // not a padding pair
            if (q.cv_fn[c] == 2) {
                f = 1.0 / (1.0 + exp(b * (r - w)));
                dfdr2 = -b * f * (1.0 - f) / (2.0 * r);
            } else if (q.cv_fn[c] >= 4) {                 // 0.8.32: min_distance
                double dz;
                f = exp(lseExponent(q.cv_fn[c], b, r, dz) - q.pair_shift[c]);
                dfdr2 = f * dz / (2.0 * r);
            } else {
                f = exp(-b * r) / r;
                dfdr2 = -(b + 1.0 / r) * f / (2.0 * r);
            }
        }
        if (q.cv_fn[c] == 2) w = q.cv_scale[c];
    } else if (q.pair_share) {                        // 0.8.8: the same numbers, read from the shared evaluation
        const int u = q.pair_u[p];
        f = q.pu_f[u];
        dfdr2 = q.pu_g[4 * u];
        for (int k = 0; k < 3; k++) v[k] = q.pu_g[4 * u + 1 + k];
    } else {
        pairSwitch(pos, q, q.pair_i[p], q.pair_j[p], c, v, f, dfdr2);
    }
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

// 0.8.33 site_match. K (M sites x nc atoms), a = the empty part of a site, b = the free part of an atom (backends/torch/match.py)

// x <- h^-1 x, h (M x M, symmetric, diagonally dominant) destroyed: Gauss-Jordan, one thread per row, no pivoting needed
__device__ inline void matchSolve(double h[][kMatchSites], double* x, int M, int t) {
    for (int c = 0; c < M; c++) {
        if (t < M && t != c) {
            const double f = h[t][c] / h[c][c];
            for (int k = c + 1; k < M; k++) h[t][k] -= f * h[c][k];
            x[t] -= f * x[c];
        }
        __syncthreads();
    }
    if (t < M) x[t] /= h[t][t];
    __syncthreads();
}

__global__ void matchKernel(const PairParams q) {
    __shared__ double K[kMatchSites * kMatchAtoms], h[kMatchSites][kMatchSites], a[kMatchSites], b[kMatchAtoms], x[kMatchSites], sum[kMatchSites];
    __shared__ int cand[kMatchAtoms], stop;
    const int k = q.match_k[blockIdx.x], c = q.pcv_index[k], t = threadIdx.x, M = q.cv_m[c];
    const int p0 = q.match_p0[c], nw = static_cast<int>(q.cv_scale[c]) / M;
    const int* l = q.match_buf + q.match_off[c];          // 0.8.34: the atoms in reach, in order of arrival -> ascending
    const int nc = l[0];
    if (nc > static_cast<int>(q.cv_r02[c])) {            // more than max_atoms: value and forces NaN
        if (t == 0) q.pair_s[c] = NAN;
        return;
    }
    if (t < nc) {
        const int j = l[1 + t];
        int r = 0;
        for (int i = 0; i < nc; i++) r += l[1 + i] < j;
        cand[r] = j;
        for (int i = 0; i < M; i++) K[i * kMatchAtoms + r] = q.match_K[p0 + i * nw + j];
    }
    __syncthreads();
    if (t < M) {
        double r = 0.0;
        for (int j = 0; j < nc; j++) r += K[t * kMatchAtoms + j];
        a[t] = 1.0 / (1.0 + r);
    }
    if (t == 0) stop = 0;
    __syncthreads();
    // 10 sweeps, then Newton in log a; the last round (stop = 1) only prepares b and h for the gradient
    for (int it = 0; it < 60; it++) {
        if (t < nc) {
            double r = 1.0;
            for (int i = 0; i < M; i++) r += a[i] * K[i * kMatchAtoms + t];
            b[t] = 1.0 / r;
        }
        __syncthreads();
        if (t < M) {
            double r = 0.0;
            for (int j = 0; j < nc; j++) r += K[t * kMatchAtoms + j] * b[j];
            sum[t] = r;
        }
        __syncthreads();
        if (it < 10) {
            if (t < M) a[t] = 1.0 / (1.0 + sum[t]);
            __syncthreads();
            continue;
        }
        for (int e = t; e < M * M; e += kMatchThreads) {
            const int i = e / M, l = e % M;
            double r = 0.0;
            for (int j = 0; j < nc; j++) r += K[i * kMatchAtoms + j] * K[l * kMatchAtoms + j] * (b[j] * b[j]);
            h[i][l] = (i == l ? a[i] * (1.0 + sum[i]) : 0.0) - a[i] * a[l] * r;
        }
        const int last = stop;
        if (t < M) x[t] = last ? a[t] : a[t] * (1.0 + sum[t]) - 1.0;
        __syncthreads();
        matchSolve(h, x, M, t);
        if (last) break;
        if (t < M) a[t] *= exp(-fmin(fmax(x[t], -2.0), 2.0));
        __syncthreads();
        if (t == 0) {
            double m = 0.0;
            for (int i = 0; i < M; i++) m = fmax(m, fabs(x[i]));
            stop = m < 1e-13 || it == 58;
        }
        __syncthreads();
    }
    // d value / d K_ij = a_i b_j (x_i - b_j sum_l x_l a_l K_lj), x = h^-1 a
    if (t < nc) {
        double r = 0.0;
        for (int l = 0; l < M; l++) r += x[l] * a[l] * K[l * kMatchAtoms + t];
        for (int i = 0; i < M; i++) {
            const double g = a[i] * b[t] * (x[i] - b[t] * r);
            double* d = q.pair_grad + 3 * (static_cast<size_t>(p0) + static_cast<size_t>(i) * nw + cand[t]);
            for (int l = 0; l < 3; l++) d[l] *= g;
        }
    }
    if (t == 0) {
        double r = M;
        for (int i = 0; i < M; i++) r -= a[i];
        q.pair_s[c] = r;
    }
}

__device__ inline double ipow(double x, int n) {
    double r = 1.0;
    for (int k = 0; k < n; k++) r *= x;
    return r;
}

__device__ __forceinline__ void jacobi4(double a[4][4], double w[4], double v[4][4]);
__device__ __forceinline__ bool qcp_q0(const double m[4][4], double q[4]);   // 0.8.12
__device__ __forceinline__ void rotation_q(const double* q, double* R, double dR[4][9]);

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
            double q0[4];
            if (!qcp_q0(m, q0)) {                     // 0.8.12: QCP, jacobi4 only for a near-degenerate lowest pair
                jacobi4(m, wv, V);
                for (int a = 0; a < 4; a++) q0[a] = V[a][0];
            }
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
__device__ __forceinline__ void jacobi4(double a[4][4], double w[4], double v[4][4]) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) v[i][j] = i == j ? 1.0 : 0.0;
    // 0.8.11: the pair loops and the k loops are fully unrolled, so every index is a compile-time constant and a / v stay
    // in registers (up to 0.8.10 the runtime p / q indices put both in local memory: msdKernel 43 us on the RTX 5090, of
    // which ~30 us in jacobi4, experiments/2026-11-22_hyd_path). Same operations in the same order: same numbers.
    constexpr int P[6] = {0, 0, 0, 1, 1, 2}, Q[6] = {1, 2, 3, 2, 3, 3};
    for (int sweep = 0; sweep < kJacobiSweeps; sweep++) {
        double off = 0.0;
#pragma unroll
        for (int r = 0; r < 6; r++) off += fabs(a[P[r]][Q[r]]);
        if (off == 0.0) break;
#pragma unroll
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
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (k == p || k == q) continue;
                const double akp = a[k][p], akq = a[k][q];
                a[k][p] = a[p][k] = c * akp - s * akq;
                a[k][q] = a[q][k] = s * akp + c * akq;
            }
            a[p][p] = c * c * app - 2.0 * c * s * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * c * s * apq + c * c * aqq;
            a[p][q] = a[q][p] = 0.0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const double vkp = v[k][p], vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    // ascending by eigenvalue, stable (= the former insertion sort with <): rank of i = #{j: d_j < d_i} +
    // #{j < i: d_j == d_i}; 0.8.11: ranks and predicated copies with compile-time indices only (the runtime ord[] indices
    // kept a / v in local memory)
    double dg[4], vv[4][4];
    int rank[4];
#pragma unroll
    for (int i = 0; i < 4; i++) dg[i] = a[i][i];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int rk = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) rk += (dg[j] < dg[i]) || (j < i && dg[j] == dg[i]);
        rank[i] = rk;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (rank[j] == i) {
                w[i] = dg[j];
#pragma unroll
                for (int k = 0; k < 4; k++) vv[k][i] = v[k][j];
            }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) v[k][i] = vv[k][i];
}

// 0.8.12 (user J1 2026-11-22 "做"): the lowest eigenvector of the 4x4 RMSD key matrix m (q0 for the optimal rotation) by
// QCP (Theobald 2005): Newton on the characteristic polynomial (Faddeev-LeVerrier coefficients from tr M, tr M^2,
// tr M^3, det M) from the lower bound -|M|_F, where it converges monotonically to the smallest root, then the largest
// column of adj(M - lam I) normalised. For a simple eigenvalue adj(M - lam I) = prod_{j != 0}(lam_j - lam) v v^T, so the
// largest column has |.|^2 >= prod(gaps)^2 / 4; below 1e-4 |M|_F^6 (a near-degenerate lowest pair) it returns false and
// the caller uses jacobi4. The threshold is measured, not derived (experiments/2026-11-22_hyd_path/check_qcp_cpu*.log,
// the same algorithm in numpy vs numpy.linalg.eigh): the accepted eigenvector error grows ~1/gap^2; with 1e-4 the
// accepted cases have |q - v| <= 1.6e-13 (eigh itself 3.3e-14 there) and 99.9 % of random RMSD key matrices are accepted
// (max error 2.4e-14); 1e-6 accepted lowest gaps down to ~0.003 |M| with errors up to 1e-11. Up to 0.8.11 jacobi4 alone: ~30 us of msdKernel's 43 us on the RTX 5090 (serial FP64 sqrt / division,
// experiments/2026-11-22_hyd_path). The sign of q is arbitrary (R(q) = R(-q)); m = 0 gives (1, 0, 0, 0) as jacobi4.
__device__ __forceinline__ double det3(double a, double b, double c, double d, double e, double f, double g, double h,
                                       double i) {
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

__device__ __forceinline__ bool qcp_q0(const double m[4][4], double q[4]) {
    double p1 = 0.0, p2 = 0.0, p3 = 0.0, M2[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        p1 += m[i][i];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            p2 += m[i][j] * m[j][i];
            double t = 0.0;
#pragma unroll
            for (int k = 0; k < 4; k++) t += m[i][k] * m[k][j];
            M2[i][j] = t;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) p3 += M2[i][k] * m[k][i];
    if (!(p2 > 0.0)) {                                // m = 0: jacobi4 would return the identity order -> (1, 0, 0, 0)
        q[0] = 1.0;
        q[1] = q[2] = q[3] = 0.0;
        return true;
    }
    const double det = m[0][0] * det3(m[1][1], m[1][2], m[1][3], m[2][1], m[2][2], m[2][3], m[3][1], m[3][2], m[3][3])
                     - m[0][1] * det3(m[1][0], m[1][2], m[1][3], m[2][0], m[2][2], m[2][3], m[3][0], m[3][2], m[3][3])
                     + m[0][2] * det3(m[1][0], m[1][1], m[1][3], m[2][0], m[2][1], m[2][3], m[3][0], m[3][1], m[3][3])
                     - m[0][3] * det3(m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2], m[3][0], m[3][1], m[3][2]);
    // P(l) = l^4 + c3 l^3 + c2 l^2 + c1 l + c0
    const double c3 = -p1, c2 = 0.5 * (p1 * p1 - p2), c1 = -(p1 * p1 * p1 - 3.0 * p1 * p2 + 2.0 * p3) / 6.0, c0 = det;
    const double fro = sqrt(p2);
    double lam = -fro - fabs(p1);                     // <= every eigenvalue (|lambda| <= |M|_F)
    for (int it = 0; it < 100; it++) {
        const double P = (((lam + c3) * lam + c2) * lam + c1) * lam + c0;
        const double dP = ((4.0 * lam + 3.0 * c3) * lam + 2.0 * c2) * lam + c1;
        if (!(dP != 0.0)) break;
        const double step = P / dP;
        const double nl = lam - step;
        if (nl == lam || fabs(step) <= 1e-15 * fro) {
            lam = nl;
            break;
        }
        lam = nl;
    }
    double A[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) A[i][j] = m[i][j] - (i == j ? lam : 0.0);
    // columns of adj(A) = cofactors; A is symmetric, so column k = row k of the cofactor matrix
    double best = -1.0, v[4] = {1.0, 0.0, 0.0, 0.0};
#pragma unroll
    for (int k = 0; k < 4; k++) {
        double col[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r0 = k == 0 ? 1 : 0, r1 = k <= 1 ? 2 : 1, r2 = k <= 2 ? 3 : 2;   // rows != k
            const int c0i = i == 0 ? 1 : 0, c1i = i <= 1 ? 2 : 1, c2i = i <= 2 ? 3 : 2; // cols != i
            const double dm = det3(A[r0][c0i], A[r0][c1i], A[r0][c2i], A[r1][c0i], A[r1][c1i], A[r1][c2i],
                                   A[r2][c0i], A[r2][c1i], A[r2][c2i]);
            col[i] = ((k + i) & 1) ? -dm : dm;
        }
        const double n2 = col[0] * col[0] + col[1] * col[1] + col[2] * col[2] + col[3] * col[3];
        if (n2 > best) {
            best = n2;
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] = col[i];
        }
    }
    if (!(best >= 1e-4 * p2 * p2 * p2)) return false;   // near-degenerate lowest pair (or NaN): use jacobi4
    const double inv = 1.0 / sqrt(best);
#pragma unroll
    for (int i = 0; i < 4; i++) q[i] = v[i] * inv;
    return true;
}

// PLUMED's rotation (brings the reference onto the positions) from the quaternion q (rmsd.py rotation_from_q), and its
// derivatives dR/dq_k (row-major 3x3 each).
__device__ __forceinline__ void rotation_q(const double* q, double* R, double dR[4][9]) {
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

// Fixed tree, result in red[v][0]. n = the entry's atoms. 0.8.17: every partial starts at +0.0 and is a sum, so it is
// never -0.0; with h >= n every red[t + h] is still +0.0 (thread t + h had no atom), so that level would add +0.0 to
// each red[t] and change nothing: skipped. The levels h < 32 run in warp 0 by shuffles: lane t adds lane t + h's value,
// the same two operands in the same order as red[t] += red[t + h]. Bit for bit the full 256-wide tree. NV is a
// compile-time count so the NV independent add chains interleave (msdKernel section clocks, 5090: the 9-value
// rotation reduce of a 6-atom entry took ~6,400 cycles with the values one after another).
template <int NV>
__device__ inline void block_reduce(double red[][kMsdThreads], int t, int n) {
    for (int h = kMsdThreads / 2; h >= 32; h >>= 1) {
        if (h >= n) continue;                         // uniform over the block
        if (t < h) {
#pragma unroll
            for (int v = 0; v < NV; v++) red[v][t] += red[v][t + h];
        }
        __syncthreads();
    }
    if (t < 32) {
        double x[NV];
#pragma unroll
        for (int v = 0; v < NV; v++) x[v] = red[v][t];
#pragma unroll
        for (int h = 16; h > 0; h >>= 1) {
            if (h >= n) continue;                     // uniform: adds +0.0 only (see above)
#pragma unroll
            for (int v = 0; v < NV; v++) x[v] += __shfl_down_sync(0xffffffffu, x[v], h);
        }
        if (t == 0) {
#pragma unroll
            for (int v = 0; v < NV; v++) red[v][0] = x[v];
        }
    }
    __syncthreads();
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
            // 0.8.17: only the lim = min(n - base, 256) first slots are used (X; the carry only if another chunk
            // follows, i.e. lim = 256). Slots t >= lim feed only slots > t, so they are not updated; levels with
            // off >= lim only add +0.0 to slots t < lim, which can turn -0.0 into +0.0 there, but X = carry + red[t]
            // with carry +0.0 or a non-zero / +0.0 sum gives the same X either way: skipped. Same X as 0.8.16.
            const int lim = n - base < kMsdThreads ? n - base : kMsdThreads;
            for (int off = 1; off < lim; off <<= 1) {     // Hillis-Steele inclusive scan, fixed order
                double v[3] = {0.0, 0.0, 0.0};
                if (t >= off && t < lim)
                    for (int x = 0; x < 3; x++) v[x] = red[x][t - off];
                __syncthreads();
                if (t < lim)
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
        block_reduce<3>(red, t, n);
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
        block_reduce<9>(red, t, n);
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
            double q0[4];
            // 0.8.12: QCP when only q0 is needed; the rotation term (w' != w) needs every eigenpair: jacobi4
            if (f_rot != 0 || !qcp_q0(m, q0)) {
                jacobi4(m, wv, V);
                for (int a = 0; a < 4; a++) q0[a] = V[a][0];
            }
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
#pragma unroll
        for (int v = 0; v < 13; v++)                  // 0.8.11: compile-time indices (acc stays in registers)
            if (v < nv) red[v][t] = acc[v];
        __syncthreads();
        if (rot) block_reduce<13>(red, t, n);
        else block_reduce<4>(red, t, n);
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
    // 0.8.11: one warp per path CV; the per-frame exp and coefficients run on the lanes, the sums stay sequential in
    // frame order on lane 0 (0.8.0-0.8.10: thread 0 alone did everything; fmin is exact and order-free, so every number
    // is the same as before)
    const int lane = threadIdx.x;
    const int r = blockIdx.x, nf = q.path_nf[r];
    const double* d = q.pair_val + q.fent_part0 + (q.path_e0[r] - q.fent0);
    double* co = q.path_coef + q.path_coff[r];
    const double lam = q.path_lam[r];
    double dmin = d[0];
    for (int k = lane; k < nf; k += 32) dmin = fmin(dmin, d[k]);
    for (int h = 16; h > 0; h >>= 1) dmin = fmin(dmin, __shfl_xor_sync(0xffffffffu, dmin, h));
    for (int k = lane; k < nf; k += 32) co[k] = exp(-lam * (d[k] - dmin));
    __syncwarp();
    double den = 0.0, v = 0.0;
    if (lane == 0) {
        double num = 0.0;
        for (int k = 0; k < nf; k++) {
            const double e = co[k];
            den += e;
            num += (k + 1) * e;
        }
        v = q.path_z[r] ? -log(den) / lam + dmin : num / den;
        q.pair_s[q.path_cv[r]] = v;
    }
    den = __shfl_sync(0xffffffffu, den, 0);
    v = __shfl_sync(0xffffffffu, v, 0);
    for (int k = lane; k < nf; k += 32)
        co[k] = q.path_z[r] ? co[k] / den                                     // dz/dd_k = p_k
                            : -lam * (co[k] / den) * ((k + 1) - v);           // ds/dd_k = -lam p_k (k - s)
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

// 0.8.5: the 32-bit LOCAL mask word holding (centre ci, centre cj) of CV k; LOCAL pairs without a list: every bit set.
__device__ inline unsigned stWordL(const PairParams& q, int k, int ci, int cj) {
    if (q.st_llist[k] < 0) return 0xffffffffu;
    return q.st_mask[q.st_lmbase[k] + static_cast<long long>(ci - q.st_cfirst[k]) * q.st_lW[k] + ((cj - q.st_cfirst[k]) >> 5)];
}

// 0.8.9: list mode as a per-centre CSR of neighbour rows (replaces the 0.8.3 centre x neighbour bit mask, whose scan of
// ceil(n_b / 32) words per centre grew as n_a n_b: 220 words per centre for q6 over the 7023 water O of DHFR, ncu 2026-11-20
// latency-bound, experiments/2026-11-20_cvgraph/profile_neighbor/RESULTS.md). Per step: stCsrCountKernel (one thread per
// listed pair, both orientations where they exist, atomicAdd into st_coff[ci + 1]), stCsrScanKernel (inclusive scan),
// stCsrFillKernel (atomic cursors: arbitrary order), stCsrSortKernel (one thread per centre: insertion sort ascending and
// duplicates dropped). The rows of a centre are then exactly the set bits of the old mask row in ascending order, so the
// centre / force kernels gather the same pairs in the same order: values and forces are bit for bit those of 0.8.8, and
// list == all pairs still holds.
// 0.8.13: the count pass also stages the kept (centre, row) entries (warp-aggregated atomic append), so the fill pass
// reads only those instead of the whole neighbor list again (RTX 5090 complex workload: 2 x 21 us -> see
// experiments/2026-11-22_geombias). The entries and their sorted rows are the 0.8.9 ones: same numbers.
// Pairs well beyond the cutoff are dropped (the neighbor list holds many: tile / skin granularity); the radius is the
// kernels' prefilter radius + another kStPreMargin, so every pair either kernel's stNear accepts is kept, in either
// orientation; whether a kept pair contributes is still decided by the exact double test, as before.
__global__ void stCsrCountKernel(const float* __restrict__ pos, const PairParams q, int k) {
    const int l = q.st_list[k];
    const long long off = q.nb_counts[2 * l], n = q.nb_counts[2 * l + 1];
    const float rb = sqrtf(q.st_pre2[k]) + static_cast<float>(kStPreMargin), bpre2 = rb * rb;
    const int* cmap = q.st_map + q.st_mapoff[k];
    const int* nmap = cmap + q.n_atoms;
    const int lane = threadIdx.x & 31;
    const long long stride = (long long) blockDim.x * gridDim.x;
    for (long long base = (long long) blockIdx.x * blockDim.x; base < n; base += stride) {   // warp-uniform loop
        const long long t = base + threadIdx.x;
        const bool valid = t < n && off + t < q.nb_capacity;
        int a = 0, b = 0;
        bool near = false;
        if (valid) {
            a = q.nb_pairs[2 * (off + t)];
            b = q.nb_pairs[2 * (off + t) + 1];
            near = stNearR(pos, q, k, a, b, bpre2);
        }
        for (int o = 0; o < 2; o++) {
            int ci = 0, row = 0;
            bool keep = false;
            if (near) {
                const int c = cmap[o == 0 ? a : b], r = nmap[o == 0 ? b : a];
                keep = c >= 0 && r >= 0;
                ci = q.st_cfirst[k] + c;
                row = q.st_nfirst[k] + r;
            }
            const unsigned bal = __ballot_sync(0xffffffffu, keep);
            if (bal == 0u) continue;
            int b0 = 0;
            if (lane == 0) b0 = atomicAdd(q.st_cnt, __popc(bal));
            b0 = __shfl_sync(0xffffffffu, b0, 0);
            if (keep) {
                atomicAdd(&q.st_coff[ci + 1], 1);
                const long long e = static_cast<long long>(b0) + __popc(bal & ((1u << lane) - 1u));
                if (e < q.st_crow_cap) q.st_stage[e] = make_int2(ci, row);
            }
        }
    }
}

__global__ void stCsrFillKernel(const PairParams q) {
    const long long n = min(static_cast<long long>(*q.st_cnt), q.st_crow_cap);
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) blockDim.x * gridDim.x) {
        const int2 it = q.st_stage[i];
        const long long e = static_cast<long long>(q.st_coff[it.x]) + atomicAdd(&q.st_ccur[it.x], 1);
        if (e < q.st_crow_cap) q.st_crow[e] = it.y;
    }
}

// One block of 1024 threads: inclusive scan of a[0 .. n) in place (thread chunks, then a scan of the chunk sums).
__global__ void stCsrScanKernel(int* a, int n) {
    __shared__ int s[1024];
    const int t = threadIdx.x, per = (n + 1023) / 1024, lo = min(t * per, n), hi = min(lo + per, n);
    int sum = 0;
    for (int i = lo; i < hi; i++) sum += a[i];
    s[t] = sum;
    __syncthreads();
    for (int h = 1; h < 1024; h <<= 1) {
        const int v = t >= h ? s[t - h] : 0;
        __syncthreads();
        s[t] += v;
        __syncthreads();
    }
    int run = t > 0 ? s[t - 1] : 0;
    for (int i = lo; i < hi; i++) {
        run += a[i];
        a[i] = run;
    }
}

// One warp per centre: its rows into shared memory, each lane places its elements by rank (ties by position, so
// duplicates get distinct slots), then the duplicates are dropped by an in-order ballot compaction. Lists longer than
// kCsrCap (not expected after the prefilter) are sorted by lane 0 in global memory: same result, slower.
const int kCsrWarps = 4;
const int kCsrCap = 512;
__global__ void __launch_bounds__(32 * kCsrWarps) stCsrSortKernel(const PairParams q) {
    __shared__ int s_in[kCsrWarps][kCsrCap], s_out[kCsrWarps][kCsrCap];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci = blockIdx.x * kCsrWarps + w;
    if (ci >= q.st_ctot) return;                          // whole warps leave together
    if (q.st_list[q.st_ck[ci]] < 0) {
        if (lane == 0) q.st_clen[ci] = 0;
        return;
    }
    const long long e0 = q.st_coff[ci];
    const long long e1 = min(static_cast<long long>(q.st_coff[ci + 1]), q.st_crow_cap);
    int* r = q.st_crow + e0;
    const int n = e1 > e0 ? static_cast<int>(e1 - e0) : 0;
    if (n > kCsrCap) {
        if (lane == 0) {
            for (int a = 1; a < n; a++) {
                const int v = r[a];
                int b = a - 1;
                while (b >= 0 && r[b] > v) {
                    r[b + 1] = r[b];
                    b--;
                }
                r[b + 1] = v;
            }
            int u = 0;
            for (int a = 0; a < n; a++)
                if (u == 0 || r[a] != r[u - 1]) r[u++] = r[a];
            q.st_clen[ci] = u;
        }
        return;
    }
    int* in = s_in[w];
    int* out = s_out[w];
    for (int a = lane; a < n; a += 32) in[a] = r[a];
    __syncwarp();
    for (int a = lane; a < n; a += 32) {
        const int v = in[a];
        int rank = 0;
        for (int b = 0; b < n; b++) {
            const int x = in[b];
            rank += (x < v) || (x == v && b < a);
        }
        out[rank] = v;
    }
    __syncwarp();
    int u = 0;
    for (int base = 0; base < n; base += 32) {
        const int a = base + lane;
        const bool keep = a < n && (a == 0 || out[a] != out[a - 1]);
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        if (keep) r[u + __popc(bal & ((1u << lane) - 1u))] = out[a];
        u += __popc(bal);
    }
    if (lane == 0) q.st_clen[ci] = u;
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
#define OST_ST_CPW 2   // 0.8.10: 2 (RTX 5090, CSR list mode; 1 was best with the 0.8.3 masks)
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
        const int ci = ci0 + c, k = q.st_ck[ci], i = q.st_centres[ci];
        const bool lst = q.st_list[k] >= 0;                // 0.8.9: list mode walks the centre's ascending CSR rows
        const int e0 = lst ? q.st_coff[ci] : q.st_nfirst[k];
        const int e1 = lst ? e0 + q.st_clen[ci] : q.st_nfirst[k + 1];
        for (int b0 = e0; b0 < e1; b0 += 32 * kStUnroll) {
            bool take[kStUnroll];
            int row[kStUnroll];
#pragma unroll
            for (int u = 0; u < kStUnroll; u++) {          // kStUnroll chunks of 32 entries tested at once (independent loads)
                const int e = b0 + 32 * u + lane;
                take[u] = e < e1;
                row[u] = take[u] ? (lst ? q.st_crow[e] : e) : 0;
                if (take[u]) {
                    const int j = q.st_neigh[row[u]];
                    take[u] = j != i && stNear(pos, q, k, i, j);
                }
            }
#pragma unroll
            for (int u = 0; u < kStUnroll; u++) {          // then appended chunk by chunk, in row order
                const unsigned bal = __ballot_sync(0xffffffffu, take[u]);
                if (bal == 0u) continue;
                if (take[u])
                    ring[(head + cnt + __popc(bal & ((1u << lane) - 1u))) & (kStRing - 1)] = make_int2(c, row[u]);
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
    // 0.8.9 v3 (register pressure; ncu 2026-11-20: 162 registers / thread, 22 % occupancy): stYlmT<L, true>'s loop is
    // fused here and T is accumulated in it, so Y_lm and the centre's q~ (or LOCAL cotangent) are used as they come
    // instead of being held in yr / yi / qr / qi arrays. Every term is the same expression in the same order as before
    // (g inside the m loop, T over m = 0..L), so the numbers are unchanged.
    const double* qc = q.st_q + kStStride * static_cast<size_t>(ci);
    const double Sn = q.st_sum[2 * k], Q = q.st_sum[2 * k + 1], dEdQ = q.pair_dEds[q.st_cv[k]];
    const bool loc = q.st_local[k] != 0;
    const double* lc = q.st_lq + kStStride * static_cast<size_t>(ci);
    const double bl = loc && qc[15] > 0.0 ? Q * lc[14] / qc[15] : 0.0;   // 0.8.4: dQ_loc / dq~(i) (subgradient 0 at 0)
    double sig, ds, g[3] = {0.0, 0.0, 0.0}, T = 0.0;
    stSwitch(q, k, r2, sig, ds);
    const double (*P)[7] = q.st_poly[L == 6 ? 1 : 0];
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
        for (int kk = L; kk >= 0; kk--) {                 // Horner for P and P'
            dp = dp * u + p;
            p = p * u + P[m][kk];
        }
        double qrm = qc[m], qim = qc[7 + m];
        if (loc) {     // 0.8.4: dQ_loc / dq~(i) = 2 (A_i - Q_loc B_i q~(i) / |q~(i)|) / D
            qrm = 2.0 * (lc[m] - bl * qrm) / Sn;
            qim = 2.0 * (lc[7 + m] - bl * qim) / Sn;
        }
        const double yr = p * pr, yi = p * pim;
        const double c = m == 0 ? 1.0 : 2.0;
#pragma unroll
        for (int a = 0; a < 3; a++) {
            const double dWr = m * (ppr * dwr[a] - ppi * dwi[a]), dWi = m * (ppr * dwi[a] + ppi * dwr[a]);
            g[a] += c * (qrm * (dp * du[a] * pr + p * dWr) + qim * (dp * du[a] * pim + p * dWi));
        }
        T += (m == 0 ? 1.0 : 2.0) * (qrm * yr + qim * yi);
        ppr = pr;
        ppi = pim;
        const double nr = pr * ux - pim * uy, ni = pr * uy + pim * ux;
        pr = nr;
        pim = ni;
    }
    if (loc) {     // no n_i term; the cotangent already carries 1 / D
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

// Evaluate the nb (<= 32) gathered pairs at ring[head ..] (entry (ci, t): centre ci; t >= 0: q~ neighbour row t, t < 0:
// LOCAL partner centre -t - 1, only partners after ci, so each LOCAL pair once): + dE/dr to the centre atom and - dE/dr to
// the partner atom, both as 64-bit fixed-point integer atomics (order-free, so the per-atom sums are exact and the result
// does not depend on how pairs are batched; 0.8.9 v4: the centre's sum used to be a warp reduction of lane sums, the
// same integers).
__device__ void stForceBatch(const float* __restrict__ pos, const PairParams& q, const int2* ring, int head, int nb,
                             int lane) {
    if (lane >= nb) return;
    const int2 it = ring[(head + lane) & (kStRing - 1)];
    const int ci = it.x, t = it.y, k = q.st_ck[ci], i = q.st_centres[ci];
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
        const long long g = stFix(G[c]);                              // centre: + dE/dr (r = x_j - x_i)
        atomicAdd(reinterpret_cast<unsigned long long*>(&q.st_facc[3 * i + c]), static_cast<unsigned long long>(g));
        atomicAdd(reinterpret_cast<unsigned long long*>(&q.st_facc[3 * j + c]), static_cast<unsigned long long>(-g));
    }
}

// 0.8.9 v4: kStFPW consecutive centres per warp (v6 gather / compaction over each one's q~ rows and, for LOCAL_Q CVs,
// its LOCAL pairs with later centres); with the CSR a centre has only ~10 candidate pairs, so one centre per warp left
// most lanes idle in the FP64-bound pair evaluation.
#ifndef OST_ST_FPW
#define OST_ST_FPW 2   // 0.8.10: 2 (RTX 5090: 1 / 2 / 4 / 8 -> 170 / 96 / 98 / 99 us)
#endif
const int kStFPW = OST_ST_FPW;
__global__ void __launch_bounds__(32 * kStWarps) stForceKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ int2 s_ring[kStWarps][kStRing];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci0 = (blockIdx.x * kStWarps + w) * kStFPW;
    if (ci0 >= q.st_ctot) return;                         // whole warps leave together
    const int nc = min(kStFPW, q.st_ctot - ci0);
    int2* ring = s_ring[w];
    int head = 0, cnt = 0;
    for (int cc = 0; cc < nc; cc++) {
        const int ci = ci0 + cc, k = q.st_ck[ci];
        if (!(q.st_sum[2 * k] > 0.0)) continue;           // every centre of this CV isolated (LOCAL: D = 0): no force
        const int i = q.st_centres[ci];
        for (int pass = 0; pass < (q.st_local[k] ? 2 : 1); pass++) {
            const bool loc = pass == 1;
            const bool lst = !loc && q.st_list[k] >= 0;   // 0.8.9: q~ pairs in list mode from the centre's CSR rows
            const int a = loc ? q.st_cfirst[k] : (lst ? q.st_coff[ci] : q.st_nfirst[k]);
            const int b = loc ? q.st_cfirst[k + 1] : (lst ? a + q.st_clen[ci] : q.st_nfirst[k + 1]);
            const float pre2 = loc ? q.st_lpre2[k] : q.st_pre2[k];
            for (int base = loc ? a + (((ci + 1) - a) & ~31) : a; base < b; base += 32) {   // LOCAL: from ci's word on
                const unsigned wd = loc ? stWordL(q, k, ci, base) : 0xffffffffu;   // LOCAL: one mask word, warp-uniform
                if (wd == 0u) continue;
                const int e = base + lane;
                bool take = e < b && ((wd >> lane) & 1u) && (!loc || e > ci);
                int t = 0;
                if (take) {
                    t = lst ? q.st_crow[e] : e;
                    const int j = loc ? q.st_centres[t] : q.st_neigh[t];
                    take = j != i && stNearR(pos, q, k, i, j, pre2);
                }
                const unsigned bal = __ballot_sync(0xffffffffu, take);
                if (bal == 0u) continue;
                if (take) ring[(head + cnt + __popc(bal & ((1u << lane) - 1u))) & (kStRing - 1)] = make_int2(ci, loc ? -t - 1 : t);
                cnt += __popc(bal);
                __syncwarp();
                if (cnt >= 32) {
                    stForceBatch(pos, q, ring, head, 32, lane);
                    __syncwarp();
                    head = (head + 32) & (kStRing - 1);
                    cnt -= 32;
                }
            }
        }
    }
    if (cnt > 0) stForceBatch(pos, q, ring, head, cnt, lane);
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

// 0.8.17: float prefilter (performance only), as stNearR: a pair it rejects is beyond r_off + 1e-3 nm in float, i.e.
// beyond r_off exactly, where hyd_q returns q = 1 and dq = 0; so skipping hyd_q there gives the same numbers.
__device__ inline float hydR2(const float* __restrict__ pos, const PairParams& q, int ia, int ja, bool pbc) {
    float d[3];
    for (int a = 0; a < 3; a++) d[a] = pos[3 * ja + a] - pos[3 * ia + a];
    if (pbc) {
        float t = floorf(d[2] * q.finv[2] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[6 + a] * t;
        t = floorf(d[1] * q.finv[1] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[3 + a] * t;
        t = floorf(d[0] * q.finv[0] + 0.5f);
        for (int a = 0; a < 3; a++) d[a] -= q.fbox[a] * t;
    }
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
}

__device__ inline bool hydNear(const float* __restrict__ pos, const PairParams& q, int ia, int ja, bool pbc, float pre2) {
    return hydR2(pos, q, ia, ja, pbc) < pre2;
}

__device__ inline double warp_prod(double v) {        // fixed tree; lane 0's product, broadcast to the warp
    for (int h = 16; h > 0; h >>= 1) v *= __shfl_down_sync(kFull, v, h);
    return __shfl_sync(kFull, v, 0);
}

// Hydration (kind 10, 0.5.0; see the header). Block b belongs to hydration CV k = hyd_blk_k[b] and covers its solvent
// atoms [bl * kHydPerBlock, (bl + 1) * kHydPerBlock), bl = b - hyd_bfirst[k].
template <int NT>                      // 0.8.28: at most NT tiles of 32 solute atoms; blk = the blocks of such CVs
__global__ void hydKernel(const float* __restrict__ pos, const PairParams q, const int* __restrict__ blk) {
    __shared__ double gacc[kHydWarps][32 * NT][3];             // per warp: d(sum over its solvent atoms)/dx_j
    __shared__ double tprod[kHydWarps][NT];
    __shared__ double vacc[kHydWarps];
    const int b = blk[blockIdx.x], k = q.hyd_blk_k[b], c = q.hyd_cv[k];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w0 = q.hyd_wfirst[k], nw = q.hyd_wfirst[k + 1] - w0;
    const int l0 = q.hyd_lfirst[k], nl = q.hyd_lfirst[k + 1] - l0, nt = (nl + 31) >> 5;
    const int bl = b - q.hyd_bfirst[k];
    const bool pbc = q.cv_pbc[c] != 0;
    const double on2 = q.hyd_on2[k], iw = q.hyd_iw[k];
    const float pre2 = q.hyd_pre2[k];                 // 0.8.17
    const int* L = q.hyd_solute + l0;
    const bool listm = q.hyd_list[k] >= 0;
    for (int t = 0; t < nt; t++)
        for (int x = 0; x < 3; x++) gacc[wp][32 * t + lane][x] = 0.0;
    double vsum = 0.0;                                // lane 0: sum of (1 - prod) over this warp's solvent atoms
    const int i0 = bl * kHydPerBlock + wp * kHydPerWarp;
    unsigned inside = 0xffffffffu;                    // 0.8.28: bit r = solvent atom i0 + r may have a solute atom within r_off
    if (!listm) {
        float R2 = 0.0f;                              // the solute group's radius about its first atom
        for (int t = 0; t < nt; t++)
            if (32 * t + lane < nl) R2 = fmaxf(R2, hydR2(pos, q, L[0], L[32 * t + lane], pbc));
        for (int h = 16; h > 0; h >>= 1) R2 = fmaxf(R2, __shfl_down_sync(kFull, R2, h));
        const float lim = sqrtf(__shfl_sync(kFull, R2, 0)) + sqrtf(pre2) + static_cast<float>(kStPreMargin);
        if (!pbc || lim < 0.5f * fminf(q.fbox[0], fminf(q.fbox[4], q.fbox[8]))) {
            const bool mine = lane < kHydPerWarp && i0 + lane < nw;
            const bool in = mine && hydR2(pos, q, L[0], q.hyd_solvent[w0 + i0 + lane], pbc) < lim * lim;
            if (mine && !in) {                        // value 0, gradient exactly 0
                const size_t slot = static_cast<size_t>(q.hyd_slot0) + w0 + i0 + lane;
                for (int x = 0; x < 3; x++) q.pair_grad[3 * slot + x] = 0.0;
            }
            inside = __ballot_sync(kFull, in);
        }
    }
    for (int r = 0; r < kHydPerWarp; r++) {
        const int i = i0 + r;                         // uniform across the warp
        if (i >= nw) break;
        if (!((inside >> r) & 1u)) continue;
        const int ia = q.hyd_solvent[w0 + i];
        unsigned m[NT];                               // 0.7.0 list mode: solute j is listed with this solvent atom
        for (int t = 0; t < NT; t++) m[t] = 0xffffffffu;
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
            if (j < nl && ((m[t] >> lane) & 1u) && hydNear(pos, q, ia, L[j], pbc, pre2))   // 0.8.17: prefilter
                qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
            window = window || dq != 0.0;
            // 0.8.17: a tile whose q are all exactly 1 has product exactly 1: skip the shuffle tree
            const double tp = __all_sync(kFull, qv == 1.0) ? 1.0 : warp_prod(qv);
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
        if (lane == 0) q.hyd_hot[ia] = 1;             // 0.8.28
        double gi[3] = {0.0, 0.0, 0.0};
        for (int t = 0; t < nt; t++) {
            const int j = 32 * t + lane;
            double d[3] = {0.0, 0.0, 0.0}, dq = 0.0, qv = 1.0;
            if (j < nl && ((m[t] >> lane) & 1u) && hydNear(pos, q, ia, L[j], pbc, pre2))   // 0.8.17: prefilter
                qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
            // 0.8.17: no lane of this tile in the window (every dq = 0): its terms are +-0 and add nothing, skip them
            if (!__any_sync(kFull, dq != 0.0)) continue;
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

// 0.8.17: rows with exactly one entry (at PTP1B C5: the 14,659 solvent atoms of the hydration CV), one thread each.
// Same expressions as pairForceKernel; there the other lanes add +0.0 through the shuffle tree, which changes nothing
// (acc starts at +0.0 and acc -= d * g never yields -0.0), so the forces are bit for bit the same.
// 0.8.28: rows of hydration solvent slots only (row_hyd 1); 0.8.34: of site_match pairs only (2): nothing in reach, every term is zero
__device__ inline bool rowIsZero(const PairParams& q, int r) {
    if (q.n_hyd == 0 && q.n_match == 0) return false;
    const int h = q.row_hyd[r];
    return (h == 1 && !q.hyd_hot[q.row_atom[r]]) || (h == 2 && !q.match_buf[q.row_atom[r]]);
}

__global__ void pairForceRow1Kernel(const PairParams q, float* __restrict__ forces) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q.n_row1) return;
    const int r = q.row1[i];
    if (rowIsZero(q, r)) return;
    double acc[3] = {0.0, 0.0, 0.0};
    const int e = q.row_start[r];
    const int p = q.ent_pair[e];
    const double d = q.pair_dEds[q.ent_cv[e]] * q.ent_sign[e];
    for (int k = 0; k < 3; k++) acc[k] -= d * q.pair_grad[3 * p + k];
    const int a = q.row_atom[r];
    for (int k = 0; k < 3; k++) forces[3 * a + k] += (float) acc[k];
}

__global__ void pairForceKernel(const PairParams q, float* __restrict__ forces) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;   // one warp per row
    if (w >= q.n_rowM) return;                        // whole warps leave together (blockDim is a multiple of 32)
    const int r = q.rowM[w];                          // 0.8.17: the rows with more than one entry
    if (rowIsZero(q, r)) return;                      // the whole warp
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

// 0.8.13: pow for the exponents COMBINE rows and walls use most (FP64 pow costs thousands of cycles on consumer GPUs and
// geomBiasKernel runs on one thread: 40 -> 16 us on the RTX 5090 complex workload). n = 0: exactly 1 (C / IEEE pow(x, 0));
// n = 1: x (CUDA's pow(x, 1) measured bit for bit equal, experiments/2026-11-22_geombias); n = 2: x * x (correctly
// rounded; pow(x, 2) may differ by an ulp); other n: pow.
__device__ __forceinline__ double powi_fast(double x, double n) {
    if (n == 1.0) return x;
    if (n == 0.0) return 1.0;
    if (n == 2.0) return x * x;
    return pow(x, n);
}

// 0.8.32: torsion P0-P1-P2-P3 with its gradient (the expressions of geomBiasKernel's torsion tasks)
__device__ inline double torsionGrad(const double* P0, const double* P1, const double* P2, const double* P3, double dt[4][3]) {
    double F[3], G[3], H[3], A[3], B[3];
    for (int i = 0; i < 3; i++) {
        F[i] = P0[i] - P1[i];
        G[i] = P1[i] - P2[i];
        H[i] = P3[i] - P2[i];
    }
    cross3(F, G, A);
    cross3(H, G, B);
    const double A2 = dot3(A, A), B2 = dot3(B, B), Gn = sqrt(dot3(G, G)), fg = dot3(F, G), hg = dot3(H, G);
    for (int i = 0; i < 3; i++) {
        dt[0][i] = -Gn / A2 * A[i];
        dt[3][i] = Gn / B2 * B[i];
        dt[1][i] = Gn / A2 * A[i] + fg / (A2 * Gn) * A[i] - hg / (B2 * Gn) * B[i];
        dt[2][i] = -Gn / B2 * B[i] - fg / (A2 * Gn) * A[i] + hg / (B2 * Gn) * B[i];
    }
    // n1 = b0 x b1 = F x G, n2 = b1 x b2 = H x G, b0 = -F, b1 = -G
    return atan2(-Gn * dot3(F, B), dot3(A, B));
}

// 0.8.32: puckering of the ring r (atoms in ring order, already chained): value and gradient. comp as kinds 34 .. 43.
__device__ __noinline__ double puckerValue(const double r[6][3], int comp, double gr[6][3]) {
    for (int a = 0; a < 6; a++)
        for (int i = 0; i < 3; i++) gr[a][i] = 0.0;
    if (comp < 4) {                                       // 5-ring (PLUMED calculate5m): torsions 1-2-3-4 and 3-4-0-1
        double d1[4][3], d3[4][3];
        const double v1 = torsionGrad(r[1], r[2], r[3], r[4], d1), v3 = torsionGrad(r[3], r[4], r[0], r[1], d3);
        const double cx = 1.0 / (2.0 * -0.80901699437494742410), cy = 1.0 / (2.0 * 0.58778525229247312917);   // cos, sin (4 pi / 5)
        const double zx = (v1 + v3) * cx, zy = (v1 - v3) * cy, q2 = zx * zx + zy * zy, q = sqrt(q2);
        double val, fx, fy;
        if (comp == 0) { val = atan2(zy, zx); fx = -zy / q2; fy = zx / q2; }
        else if (comp == 1) { val = q; fx = zx / q; fy = zy / q; }
        else if (comp == 2) { val = zx; fx = 1.0; fy = 0.0; }
        else { val = zy; fx = 0.0; fy = 1.0; }
        const double w1 = fx * cx + fy * cy, w3 = fx * cx - fy * cy;
        for (int i = 0; i < 3; i++) {
            gr[0][i] = w3 * d3[2][i];
            gr[1][i] = w1 * d1[0][i] + w3 * d3[3][i];
            gr[2][i] = w1 * d1[1][i];
            gr[3][i] = w1 * d1[2][i] + w3 * d3[0][i];
            gr[4][i] = w1 * d1[3][i] + w3 * d3[1][i];
        }
        return val;
    }
    // 6-ring (Cremer-Pople): with R' = sum sin(2 pi j / 6) r_j, R'' = sum cos(2 pi j / 6) r_j, u = R' x R'' / |R' x R''|:
    // A = u . sum sin(4 pi j / 6) r_j, B = u . sum cos(4 pi j / 6) r_j, C = u . sum (-1)^j r_j (every sum of coefficients is 0)
    const double h3 = 0.86602540378443864676;
    const double s2[6] = {0.0, h3, h3, 0.0, -h3, -h3}, c2[6] = {1.0, 0.5, -0.5, -1.0, -0.5, 0.5};
    const double s4[6] = {0.0, h3, -h3, 0.0, h3, -h3}, c4[6] = {1.0, -0.5, -0.5, 1.0, -0.5, -0.5};
    double Rp[3], Rq[3], VA[3], VB[3], VC[3], n[3], u[3], W[3], h[3], ga[3], gb[3];
    for (int i = 0; i < 3; i++) {
        Rp[i] = Rq[i] = VA[i] = VB[i] = VC[i] = 0.0;
        for (int j = 1; j < 6; j++) {
            const double d = r[j][i] - r[0][i];
            Rp[i] += s2[j] * d;
            Rq[i] += c2[j] * d;
            VA[i] += s4[j] * d;
            VB[i] += c4[j] * d;
            VC[i] += (j & 1) ? -d : d;
        }
    }
    cross3(Rp, Rq, n);
    const double L = sqrt(dot3(n, n));
    for (int i = 0; i < 3; i++) u[i] = n[i] / L;
    const double A = dot3(VA, u), B = dot3(VB, u), C = dot3(VC, u), p2 = A * A + B * B, q2 = 2.0 * p2, q = sqrt(q2);
    double val, fA = 0.0, fB = 0.0, fC = 0.0;
    if (comp == 4) { fA = -1.0 / sqrt(3.0); val = fA * A; }
    else if (comp == 5) { fB = 1.0 / sqrt(3.0); val = fB * B; }
    else if (comp == 6) { fC = 1.0 / sqrt(6.0); val = fC * C; }
    else if (comp == 7) { val = atan2(-A, B); fA = -B / p2; fB = A / p2; }
    else if (comp == 8) {
        const double t = q2 + C * C;
        val = atan2(q, C);
        fA = C / t * 2.0 * A / q;
        fB = C / t * 2.0 * B / q;
        fC = -q / t;
    } else {
        val = sqrt((q2 + C * C) / 6.0);
        fA = A / (3.0 * val);
        fB = B / (3.0 * val);
        fC = C / (6.0 * val);
    }
    for (int i = 0; i < 3; i++) W[i] = fA * VA[i] + fB * VB[i] + fC * VC[i];
    const double wu = dot3(W, u);
    for (int i = 0; i < 3; i++) h[i] = (W[i] - wu * u[i]) / L;     // d val / d n through u
    cross3(Rq, h, ga);
    cross3(h, Rp, gb);
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < 3; i++)
            gr[j][i] = (fA * s4[j] + fB * c4[j] + ((j & 1) ? -fC : fC)) * u[i] + s2[j] * ga[i] + c2[j] * gb[i];
    return val;
}

__global__ void geomBiasKernel(const float* __restrict__ pos, const GeomParams p, float* __restrict__ forces,
                               double* __restrict__ energy, double* __restrict__ cv_out) {
    if (p.ok_pass ? !(p.table[0] > p.ok_split) : blockIdx.x != 0) return;
    // 0.8.15: one block of kGeomThreads threads; independent work (atoms, CVs, row functions, CVPATH frames, forces
    // per atom) is spread over the threads, every sum and every chain-rule accumulation stays on thread 0 (or on one
    // thread per output) in the 0.8.14 order, so the results are bit for bit those of 0.8.14
    const int tid = threadIdx.x, nth = blockDim.x;
    // shared, not local: a 19.6 KB per-thread stack made CUDA reserve stack x max resident threads of local memory
    // per Context (1.37 GB on a 2080 Ti); one thread runs this kernel, so shared memory is enough (0.3.0)
    // atoms at 0 .. n_unique - 1, group points (0.6.0) at kMaxUnique + g
    __shared__ double x[kMaxUnique + kMaxGroups][3], f[kMaxUnique + kMaxGroups][3];
    for (int u = tid; u < p.n_unique; u += nth)
        for (int i = 0; i < 3; i++) {
            x[u][i] = (double) pos[3 * p.unique[u] + i];
            f[u][i] = 0.0;
        }
    for (int g = tid; g < p.n_grp; g += nth)
        for (int i = 0; i < 3; i++) {
            x[kMaxUnique + g][i] = p.grp_x[3 * g + i];
            f[kMaxUnique + g][i] = 0.0;
        }
    __syncthreads();
    __shared__ double s[kMaxCV], g[kMaxCV][4][3];
    // 0.8.16: warp 0 evaluates every CV (a torsion: its angle only), warp 1 the torsions' gradients, one torsion per
    // lane (the gradient does not depend on the angle, so the atan2 chain and the gradient divisions run in different
    // warps, without divergence inside a warp); same expressions as 0.8.15. kGeomThreads >= 64.
    const int nlane0 = 32;
    for (int t = tid; t < (tid < nlane0 ? p.n_cv : nlane0 + p.n_tors); t += (tid < nlane0 ? nlane0 : nth - nlane0)) {
      if (tid >= nlane0) {
        const int c = p.tors_cv[t - nlane0];
        const int* U = p.cv_u[c];
        const bool pbc = p.cv_pbc[c] != 0;
        double F[3], G[3], H[3], A[3], B[3];
        vec(x, U[1], U[0], pbc, p.box, F);            // F = P0 - P1
        vec(x, U[2], U[1], pbc, p.box, G);            // G = P1 - P2
        vec(x, U[2], U[3], pbc, p.box, H);            // H = P3 - P2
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
        continue;
      }
      const int c = t;

        const int* U = p.cv_u[c];
        const bool pbc = p.cv_pbc[c] != 0;
        const int k = p.cv_kind[c];
        if (k != 2)                                       // 0.8.16: a torsion's 4 points are written by its gradient tasks
            for (int a = 0; a < 4; a++)
                for (int i = 0; i < 3; i++) g[c][a][i] = 0.0;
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
            double F[3], G[3], H[3], b0[3], b1[3], b2[3], n1[3], n2[3];   // 0.8.17: A, B only in the gradient tasks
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
            s[c] = atan2(sqrt(dot3(b1, b1)) * dot3(b0, n2), dot3(n1, n2));   // gradient: the tasks above
        } else if ((k >= 7 && k <= 10) || k == 12 || k == 13) {   // sum / path / Steinhardt CVs: s precomputed
            s[c] = p.pair_s[c];
            if (p.cv_sqrt[c] == 1) s[c] = s[c] > 0.0 ? sqrt(s[c]) : 0.0;   // 0.8.20 drmsd: DRMSD = sqrt(MSD)
            else if (p.cv_sqrt[c]) {                      // 0.8.32 min_distance
                const double lse = p.pair_shift[c] + log(p.pair_s[c]), b = p.cv_par[c][0];
                s[c] = p.cv_sqrt[c] == 2 ? b / lse : (p.cv_sqrt[c] == 3 ? -lse / b : b * lse);
            }
        } else if (k == 11) {                             // COMBINE: after every other CV (below)
            s[c] = 0.0;
            continue;
        } else if (k == 6) {                              // xdiff: x(P1) - x(P0), no PBC
            s[c] = x[U[1]][0] - x[U[0]][0];
            g[c][1][0] = 1.0;
            g[c][0][0] = -1.0;
        } else if (k >= 14 && k <= 16) {                  // 0.8.29: displacement component k - 14
            double d[3];
            vec(x, U[0], U[1], pbc, p.box, d);
            s[c] = d[k - 14];
            g[c][1][k - 14] = 1.0;
            g[c][0][k - 14] = -1.0;
        } else if (k == 17 || k == 18) {                  // 0.8.29: axis_projection proj / ext
            double u[3], w[3], e[3];
            vec(x, U[0], U[1], pbc, p.box, u);
            vec(x, U[0], U[2], pbc, p.box, w);
            const double n = sqrt(dot3(u, u)), pr = dot3(w, u) / n;
            for (int i = 0; i < 3; i++) e[i] = w[i] - pr * u[i] / n;
            const double ext = sqrt(dot3(e, e));
            s[c] = k == 17 ? pr : ext;
            for (int i = 0; i < 3; i++) {                 // e is normal to u: d proj / du = e / n, d ext / du = -(proj / n) e / ext
                const double eh = ext > 0.0 ? e[i] / ext : 0.0;
                const double dw = k == 17 ? u[i] / n : eh, du = k == 17 ? e[i] / n : -pr / n * eh;
                g[c][2][i] = dw;
                g[c][1][i] = du;
                g[c][0][i] = -dw - du;
            }
        } else if (k == 19) {                             // 0.8.29: vector_angle, as the angle with two free origins
            double r1[3], r2[3], cr[3];
            vec(x, U[0], U[1], pbc, p.box, r1);
            vec(x, U[2], U[3], pbc, p.box, r2);
            cross3(r1, r2, cr);
            const double cn = sqrt(dot3(cr, cr)), cs = dot3(r1, r2);
            const double n1 = dot3(r1, r1), n2 = dot3(r2, r2);
            s[c] = atan2(cn, cs);
            for (int i = 0; i < 3; i++) {
                const double d1 = -(r2[i] - cs * r1[i] / n1) / cn;
                const double d2 = -(r1[i] - cs * r2[i] / n2) / cn;
                g[c][1][i] = d1;
                g[c][0][i] = -d1;
                g[c][3][i] = d2;
                g[c][2][i] = -d2;
            }
        } else if (k == 20 || k == 21) {                  // 0.8.29: plane_distance signed / abs
            double r0[3], r1[3], r2[3], nv[3], h[3], g1[3], g2[3];
            vec(x, U[0], U[1], pbc, p.box, r0);
            vec(x, U[0], U[2], pbc, p.box, r1);
            vec(x, U[0], U[3], pbc, p.box, r2);
            cross3(r0, r1, nv);
            const double L = sqrt(dot3(nv, nv)), v = dot3(r2, nv) / L;
            const double sg = k == 20 ? 1.0 : (v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0));
            s[c] = k == 20 ? v : fabs(v);
            for (int i = 0; i < 3; i++) h[i] = (r2[i] - v * nv[i] / L) / L;   // dv / d(r0 x r1)
            cross3(r1, h, g1);
            cross3(h, r0, g2);
            for (int i = 0; i < 3; i++) {
                const double g3 = nv[i] / L;
                g[c][1][i] = sg * g1[i];
                g[c][2][i] = sg * g2[i];
                g[c][3][i] = sg * g3;
                g[c][0][i] = -sg * (g1[i] + g2[i] + g3);
            }
        } else if (k >= 22 && k <= 25) {                  // 0.8.32: par0 (P1 - P0), not imaged: norm / x / y / z
            double d[3];
            vec(x, U[0], U[1], false, p.box, d);
            const double q = p.cv_par[c][0], r = sqrt(dot3(d, d));
            s[c] = k == 22 ? q * r : q * d[k - 23];
            for (int i = 0; i < 3; i++) {
                const double v = k == 22 ? (r > 0.0 ? q * d[i] / r : 0.0) : (i == k - 23 ? q : 0.0);
                g[c][1][i] = v;
                g[c][0][i] = -v;
            }
        } else if (k >= 26 && k <= 29) {                  // 0.8.32: P0 - a fixed point: norm / x / y / z
            double d[3];
            for (int i = 0; i < 3; i++) d[i] = x[U[0]][i] - p.cv_par[c][i];
            if (pbc) mic(d, p.box);
            const double r = sqrt(dot3(d, d));
            s[c] = k == 26 ? r : d[k - 27];
            for (int i = 0; i < 3; i++) g[c][0][i] = k == 26 ? (r > 0.0 ? d[i] / r : 0.0) : (i == k - 27 ? 1.0 : 0.0);
        } else if (k >= 30) {                             // 0.8.32: CVs of 5-6 points on two rows
            const int m = (k == 32 || k == 33) ? p.cv_mate[c] : c, w = p.cv_mate[m], km = p.cv_kind[m], a0 = m == c ? 0 : 3;
            const int *U1 = p.cv_u[m], *U2 = p.cv_u[w];
            if (km <= 31) {                               // plane_angle: as kind 19 with the normals
                double r1[3], r2[3], r3[3], r4[3], n1[3], n2[3], cr[3], h[3], g1[3], g2[3];
                vec(x, U1[0], U1[1], pbc, p.box, r1);
                vec(x, U1[0], U1[2], pbc, p.box, r2);
                vec(x, U2[0], U2[1], pbc, p.box, r3);
                vec(x, U2[0], U2[2], pbc, p.box, r4);
                cross3(r1, r2, n1);
                cross3(r3, r4, n2);
                cross3(n1, n2, cr);
                const double cn = sqrt(dot3(cr, cr)), cs = dot3(n1, n2), ang = atan2(cn, cs);
                const bool flip = km == 31 && M_PI - ang < ang;
                s[c] = m == c ? (flip ? M_PI - ang : ang) : 0.0;
                const double *na = a0 ? n2 : n1, *nb = a0 ? n1 : n2, *ra = a0 ? r3 : r1, *rb = a0 ? r4 : r2;
                const double nn = dot3(na, na);
                for (int i = 0; i < 3; i++) h[i] = (flip ? 1.0 : -1.0) * (nb[i] - cs * na[i] / nn) / cn;   // d value / d n
                cross3(rb, h, g1);
                cross3(h, ra, g2);
                for (int i = 0; i < 3; i++) {
                    g[c][1][i] = g1[i];
                    g[c][2][i] = g2[i];
                    g[c][0][i] = -g1[i] - g2[i];
                }
            } else {                                      // puckering
                const int n = km <= 37 ? 5 : 6;
                double r[6][3], gr[6][3];
                for (int i = 0; i < 3; i++) r[0][i] = x[U1[0]][i];
                for (int a = 1; a < n; a++) {
                    double d[3];
                    vec(x, a <= 3 ? U1[a - 1] : U2[a - 4], a < 3 ? U1[a] : U2[a - 3], pbc, p.box, d);
                    for (int i = 0; i < 3; i++) r[a][i] = r[a - 1][i] + d[i];
                }
                for (int i = 0; i < 3 && n == 5; i++) r[5][i] = 0.0;
                const double v = puckerValue(r, km - 34, gr);
                s[c] = m == c ? v : 0.0;
                for (int a = a0; a < (a0 ? n : 3); a++)
                    for (int i = 0; i < 3; i++) g[c][a - a0][i] = gr[a][i];
            }
        } else {                                          // position component k - 3
            double q[3] = {x[U[0]][0], x[U[0]][1], x[U[0]][2]};
            if (pbc) mic(q, p.box);
            s[c] = q[k - 3];
            g[c][0][k - 3] = 1.0;
        }
        if (cv_out != nullptr) cv_out[c] = s[c];
    }
    __syncthreads();
    __shared__ double cd[kMaxTerms];                      // COMBINE rows: wrapped argument
    __shared__ double ct[kMaxTerms];                      // 0.8.15: row term (power / trig) or CVPATH value
    __shared__ double tr[kMaxTerms];                      // 0.8.15: the row function's derivative factor (backward)
    __shared__ double cpg[kMaxCvPaths][kMaxCvPathArgs];   // 0.8.14: CVPATH d value / d argument
    __shared__ double cpw[kGeomThreads / 32][kMaxCvPathFrames];                   // 0.8.15: per warp: D_i, then w_i
    __shared__ double cpc[kGeomThreads / 32][kMaxCvPathFrames][kMaxCvPathArgs];  // 0.8.15: per-frame gradient terms
    const int lane = tid & 31, warp = tid >> 5, nwarp = (nth + 31) >> 5;
    for (int L = 0; L < p.n_comb_layers; L++) {           // 0.8.15: layer by layer (a layer reads earlier layers only)
        for (int r = tid; r < p.n_comb; r += nth) {      // (1) every row of the layer, one thread per row
            if (p.comb_layer[r] != L) continue;
            double d = s[p.comb_arg[r]] - p.comb_off[r];
            const double per = p.comb_period[r];
            if (per > 0) {
                const double y = d + 0.5 * per;
                d = y - floor(y / per) * per - 0.5 * per;
            }
            cd[r] = d;
            if (p.any_comb_func && p.comb_func[r] == 3) continue;          // CVPATH: (2)
            if (p.any_comb_func && p.comb_func[r] != 0) { // 0.8.14: trig row
                // 0.8.16: one sincos for the value and the backward factor (sincos == sin, cos bit for bit: 0 mismatches
                // in 1e7 FP64 arguments on sm_75, experiments/2026-11-23_c2_torsion_perf/sincos)
                double sn, cs;
                sincos(p.comb_pow[r] * d, &sn, &cs);
                ct[r] = p.comb_coef[r] * (p.comb_func[r] == 1 ? cs : sn);
                tr[r] = p.comb_func[r] == 1 ? -sn : cs;
            } else
                ct[r] = p.comb_coef[r] * powi_fast(d, p.comb_pow[r]);
        }
        if (p.any_comb_func) {                            // (2) CVPATH rows of the layer: one warp per path
            int kp = 0;
            for (int r = 0; r < p.n_comb; r++) {
                if (p.comb_layer[r] != L || p.comb_func[r] != 3) continue;
                if ((kp++ % nwarp) != warp) continue;     // warp-uniform
                const int q = static_cast<int>(p.comb_pow[r]), m = p.cp_m[q], K = p.cp_k[q];
                const double* F = p.cp_frames + p.cp_f0[q];
                double* W = cpw[warp];
                // 0.8.19: the wrapped differences d_ij once, lanes over (frame, argument), kept in cpc[warp] for the
                // second pass (0.8.18: every lane wrapped its frame's m arguments in turn, twice); same expressions
                for (int e = lane; e < K * m; e += 32) {
                    const int i = e / m, j = e - (e / m) * m;
                    double dj = s[p.cp_arg[q][j]] - F[i * m + j];
                    const double pj = p.cp_period[q][j];
                    if (pj > 0) { const double y = dj + 0.5 * pj; dj = y - floor(y / pj) * pj - 0.5 * pj; }
                    cpc[warp][i][j] = dj;
                }
                __syncwarp();
                for (int i = lane; i < K; i += 32) {      // D_i (lanes over frames; the sum over j as 0.8.14)
                    double Di = 0.0;
                    for (int j = 0; j < m; j++) {
                        const double dj = cpc[warp][i][j];
                        Di += p.cp_c2[q][j] * dj * dj;
                    }
                    W[i] = Di;
                }
                __syncwarp();
                double dmin = INFINITY;
                for (int i = 0; i < K; i++) dmin = fmin(dmin, W[i]);
                __syncwarp();
                for (int i = lane; i < K; i += 32) W[i] = exp(-p.cp_lambda[q] * (W[i] - dmin));
                __syncwarp();
                double Z = 0.0, num = 0.0;                // frame order, as 0.8.14
                for (int i = 0; i < K; i++) {
                    Z += W[i];
                    num += (i + 1) * W[i];
                }
                const double sv = num / Z;
                for (int i = lane; i < K; i += 32) {
                    const double aa = p.cp_comp[q] == 0 ? p.cp_lambda[q] * W[i] * (sv - (i + 1)) / Z : W[i] / Z;
                    for (int j = 0; j < m; j++) {               // in place: d_ij -> its gradient term (0.8.19)
                        const double dj = cpc[warp][i][j];
                        cpc[warp][i][j] = aa * 2.0 * p.cp_c2[q][j] * dj;
                    }
                }
                __syncwarp();
                if (lane < m) {                           // d value / d s_arg_j: frame order, as 0.8.14
                    double gj = 0.0;
                    for (int i = 0; i < K; i++) gj += cpc[warp][i][lane];
                    cpg[q][lane] = gj;
                }
                if (lane == 0) ct[r] = p.cp_comp[q] == 0 ? sv : dmin - log(Z) / p.cp_lambda[q];
                __syncwarp();
            }
        }
        __syncthreads();
        // (3) the sums, rows in order (as 0.8.14); 0.8.19: one thread per combine CV, its rows in row order (a layer
        // writes only its own combine CVs and reads ct, so the per-CV order is the 0.8.18 order)
        for (int c = tid; c < p.n_cv; c += nth) {
            double acc = s[c];
            bool hit = false;
            for (int r = 0; r < p.n_comb; r++)
                if (p.comb_layer[r] == L && p.comb_cv[r] == c) { acc += ct[r]; hit = true; }
            if (hit) s[c] = acc;
        }
        __syncthreads();
    }
    for (int r = tid; r < p.n_comb; r += nth) {          // backward factors of the row functions, one thread per row
        if (p.any_comb_func && p.comb_func[r] != 0) continue;   // CVPATH; trig: tr set with the value (0.8.16)
        else
            tr[r] = powi_fast(cd[r], p.comb_pow[r] - 1.0);
    }
    if (cv_out != nullptr && tid == 0)
        for (int c = 0; c < p.n_cv; c++)
            if (p.cv_kind[c] == 11) cv_out[c] = s[c];
    __syncthreads();
    __shared__ double dEds[kMaxCV];
    // 0.8.16: each energy term's arithmetic on its own thread; thread 0 then accumulates in term order. Stored are the
    // operands of the 0.8.15 updates e += A * B and dEds += C * D (D = 1 where 0.8.15 added a quotient), so thread 0
    // performs the same final multiply-add as 0.8.15 did.
    __shared__ double tA[kMaxTerms], tB[kMaxTerms], tC[kMaxTerms], tD[kMaxTerms];
    __shared__ unsigned char tOn[kMaxTerms];
    for (int t = tid; t < p.n_terms; t += nth) {
        const int c = p.term_cv[t];
        double d = s[c] - p.term_at[t];
        const double per = p.term_period[t];
        if (per > 0) {
            const double y = d + 0.5 * per;
            d = y - floor(y / per) * per - 0.5 * per;
        }
        const double kap = p.term_kappa[t];
        tOn[t] = 0;
        if (p.term_kind[t] == 0) {
            tA[t] = 0.5 * kap * d; tB[t] = d; tC[t] = kap; tD[t] = d; tOn[t] = 1;
        } else if (p.term_kind[t] == 3) {
            tA[t] = kap; tB[t] = d; tC[t] = kap; tD[t] = 1.0; tOn[t] = 1;
        } else if (p.term_kind[t] == 1) {
            const double v = (d + p.term_offset[t]) / p.term_eps[t];
            if (v > 0) {
                tA[t] = kap; tB[t] = powi_fast(v, p.term_exp[t]);
                tC[t] = kap * p.term_exp[t] * powi_fast(v, p.term_exp[t] - 1.0) / p.term_eps[t]; tD[t] = 1.0;
                tOn[t] = 1;
            }
        } else {
            const double l = (d - p.term_offset[t]) / p.term_eps[t];
            if (l < 0) {
                tA[t] = kap; tB[t] = powi_fast(-l, p.term_exp[t]);
                tC[t] = -kap * p.term_exp[t] * powi_fast(-l, p.term_exp[t] - 1.0) / p.term_eps[t]; tD[t] = 1.0;
                tOn[t] = 1;
            }
        }
    }
    // 0.8.23: lowrank_opes factors g_rj(z) and dg_rj/dz, one thread per (r, j)
    __shared__ double lrG[kMaxLR], lrD[kMaxLR], lrP[kMaxLRRank], lrE[kMaxCV], lrQv;
    if (p.n_lr > 0) {
        const int d = p.lr_nf, R = p.lr_R, dn = p.lr_dn, dz = p.lr_dz, NB = p.lr_nb, per_k = p.lr_R / p.lr_K;
        const double* mu = p.table + 2 + R;
        const double* Q = mu + p.lr_K * dn;
        const double* W = Q + p.lr_K * dn * dz;
        const double PI = 3.141592653589793, TWO_PI = 6.283185307179586;
        for (int q = tid; q < R * d; q += nth) {
            const int r = q / d, j = q - r * d, k = r / per_k, jj = p.lr_jj[j];
            const double* w = W + (size_t) q * NB;
            double g = 0.0, dg = 0.0;
            if (jj < 0) {
                const double y = s[p.lr_cv[p.lr_fcv[j]]] + PI;
                const double z = y - floor(y / TWO_PI) * TWO_PI - PI;
                // centre b, image m <-> unwrapped index u = b - m NB in [-NB, 2 NB); only |x| <= kLrCut
                const double hp = TWO_PI / NB, nrm = 1.0 / (hp * 2.5066282746310002), t = (z + PI) / hp;
                int u0 = (int) ceil(t - kLrCut), u1 = (int) floor(t + kLrCut);
                u0 = u0 < -NB ? -NB : u0;
                u1 = u1 > 2 * NB - 1 ? 2 * NB - 1 : u1;
                for (int uu = u0; uu <= u1; uu++) {
                    const int b = uu < 0 ? uu + NB : (uu >= NB ? uu - NB : uu);
                    const int m = (b - uu) / NB;
                    const double cb = -PI + TWO_PI * b / NB;
                    const double x = (z + TWO_PI * m - cb) / hp, e = exp(-0.5 * x * x) * nrm;
                    g += w[b] * e;
                    dg -= w[b] * x / hp * e;
                }
            } else {
                double z = 0.0;
                for (int ii = 0; ii < dn; ii++) {
                    const int i = p.lr_ni[ii];
                    z += Q[(k * dn + ii) * dz + jj] * (s[p.lr_cv[i]] / p.lr_scale[i] - mu[k * dn + ii]);
                }
                const double h = p.lr_h, nrm = 1.0 / (h * 2.5066282746310002);
                int b0 = (int) ceil((z - kLrCut * h - p.lr_lo) / p.lr_dc), b1 = (int) floor((z + kLrCut * h - p.lr_lo) / p.lr_dc);
                b0 = b0 < 0 ? 0 : b0;
                b1 = b1 > NB - 1 ? NB - 1 : b1;
                for (int b = b0; b <= b1; b++) {
                    const double x = (z - (p.lr_lo + b * p.lr_dc)) / h, e = exp(-0.5 * x * x) * nrm;
                    g += w[b] * e;
                    dg -= w[b] * x / h * e;
                }
            }
            lrG[q] = g > 1e-300 ? g : 1e-300;
            lrD[q] = dg;
        }
        __syncthreads();                                  // n_lr is uniform over the block
        for (int r = tid; r < R; r += nth) {              // pi_r prod_j g_rj, one thread per component
            double lp = 0.0;
            for (int j = 0; j < d; j++) lp += log(lrG[r * d + j]);
            lrP[r] = p.table[2 + r] * exp(lp);
        }
        __syncthreads();
        // 0.8.24: dV/ds per CV slot on its own thread (was thread 0 over R x factors x dn, ~170 us with 40 readouts)
        double psum = 0.0;
        for (int r = 0; r < R; r++) psum += lrP[r];
        const double on = p.table[0], zed = p.table[1], qv = psum / zed + p.lr_eps;
        const double dvdp = on * p.lr_kp / (qv * zed);
        if (tid == 0) lrQv = qv;
        for (int j = tid; j < p.n_lr; j += nth) {
            double acc = 0.0;
            const int ii = p.lr_cvii[j], fa = p.lr_cvf[j];
            for (int r = 0; r < R; r++) {
                const double pr = dvdp * lrP[r];
                const int k = r / per_k;
                if (fa >= 0) {
                    acc += pr * lrD[r * d + fa] / lrG[r * d + fa];
                } else if (ii >= 0) {
                    for (int f = 0; f < d; f++) {
                        const int jj = p.lr_jj[f];
                        if (jj >= 0) acc += pr * lrD[r * d + f] / lrG[r * d + f] * Q[(k * dn + ii) * dz + jj];
                    }
                }
            }
            lrE[j] = ii >= 0 ? acc / p.lr_scale[j] : acc;
        }
    }
    // 0.8.25: kernel-sum OPES. Per thread an online log-sum-exp over kernels tid, tid + nth, ... (max m, sum S of
    // exp(a - m), G_j = sum exp(a - m) da/dy_j); thread 0 merges the threads in order. lrG / lrD are free (no lr_*).
    __shared__ double okB, okG[8];
    if (p.n_ok > 0) {
        const int d = p.ok_d, stride = 2 * d + 1, nin = p.n_ok;
        int n = (int) p.table[0];
        n = n < 0 ? 0 : (n > p.ok_cap ? p.ok_cap : n);
        const double* ker = p.table + 4 + (p.ok_proj ? d * nin + d : 0);
        double y[8], G[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // 0.8.26: d up to 8
        if (p.ok_proj) {                                  // y = A r + b (A row-major d x n, then b)
            const double* A = p.table + 4;
            for (int j = 0; j < d; j++) {
                double acc = A[d * nin + j];
                for (int i = 0; i < nin; i++) acc += A[j * nin + i] * s[p.ok_cv[i]];
                y[j] = acc;
            }
        } else {
            for (int j = 0; j < d; j++) y[j] = s[p.ok_cv[j]];
        }
        double m = -INFINITY, S = 0.0;
        // 0.8.31: the stripe of this thread: k0, k0 + dk, ...; the second pass takes a block's partial sum instead
        const bool two = p.ok_part != nullptr && n > p.ok_split;
        const int k0 = p.ok_pass ? blockIdx.x * nth + tid : (two ? n : tid), dk = p.ok_pass ? nth * kOkBlocks : nth;
        if (two && !p.ok_pass) {
            const double* q = p.ok_part + 10 * tid;
            m = q[0];
            S = q[1];
            for (int j = 0; j < d; j++) G[j] = q[2 + j];
        }
        // 0.8.27: with angles its own loop, so that the loop below stays the 0.8.26 one (same contraction, same bits)
        for (int k = p.ok_anyper ? k0 : n; k < n; k += dk) {
            const double* c = ker + (size_t) k * stride;
            double a = c[2 * d], g[8];
            for (int j = 0; j < d; j++) {
                const double dj = y[j] - c[j];
                if (p.ok_per[j]) {
                    double sh, ch;
                    sincos(0.5 * dj, &sh, &ch);
                    a -= 2.0 * c[d + j] * sh * sh;
                    g[j] = -2.0 * c[d + j] * sh * ch;
                } else {
                    a -= 0.5 * c[d + j] * dj * dj;
                    g[j] = -c[d + j] * dj;
                }
            }
            const bool top = a > m;
            const double f = top ? exp(m - a) : exp(a - m);
            S = top ? S * f + 1.0 : S + f;
            for (int j = 0; j < d; j++) G[j] = top ? G[j] * f + g[j] : G[j] + f * g[j];
            m = top ? a : m;
        }
        for (int k = p.ok_anyper ? n : k0; k < n; k += dk) {
            const double* c = ker + (size_t) k * stride;
            double a = c[2 * d], g[8];
            for (int j = 0; j < d; j++) {
                const double dj = y[j] - c[j];
                a -= 0.5 * c[d + j] * dj * dj;
                g[j] = -c[d + j] * dj;
            }
            if (a > m) {
                const double f = exp(m - a);
                S = S * f + 1.0;
                for (int j = 0; j < d; j++) G[j] = G[j] * f + g[j];
                m = a;
            } else {
                const double w = exp(a - m);
                S += w;
                for (int j = 0; j < d; j++) G[j] += w * g[j];
            }
        }
        lrG[tid] = m;
        lrG[kGeomThreads + tid] = S;
        for (int j = 0; j < 4; j++) lrD[4 * tid + j] = j < d ? G[j] : 0.0;
        __syncthreads();                                  // n_ok is uniform over the block
        double M = -INFINITY, St = 0.0, Gt[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // thread 0's merge
        for (int t = 0; t < nth; t++) M = lrG[t] > M ? lrG[t] : M;   // 0.8.30: every thread; then lrG[t] = its factor
        __syncthreads();
        lrG[tid] = S > 0.0 ? exp(m - M) : 0.0;
        __syncthreads();
        if (tid == 0) {
            if (M > -INFINITY)
                for (int t = 0; t < nth; t++) {
                    if (!(lrG[kGeomThreads + t] > 0.0)) continue;
                    const double f = lrG[t];
                    St += lrG[kGeomThreads + t] * f;
                    for (int j = 0; j < d && j < 4; j++) Gt[j] += lrD[4 * t + j] * f;
                }
        }
        if (d > 4) {                                      // 0.8.26: G_4..7 through lrD after thread 0 read G_0..3
            __syncthreads();
            for (int j = 0; j < 4; j++) lrD[4 * tid + j] = 4 + j < d ? G[4 + j] : 0.0;
            __syncthreads();
            if (tid == 0 && M > -INFINITY)
                for (int t = 0; t < nth; t++) {
                    if (!(lrG[kGeomThreads + t] > 0.0)) continue;
                    const double f = lrG[t];
                    for (int j = 4; j < d; j++) Gt[j] += lrD[4 * t + j - 4] * f;
                }
        }
        if (p.ok_pass) {                                  // 0.8.31: first pass: this block's partial sum, nothing else
            if (tid == 0) {
                double* q = p.ok_part + 10 * blockIdx.x;
                q[0] = M;
                q[1] = St;
                for (int j = 0; j < 8; j++) q[2 + j] = Gt[j];
            }
            return;
        }
        if (tid == 0) {
            const double logz = p.table[1], logeps = p.table[2], pref = p.table[3];
            if (St > 0.0) {
                const double x = M + log(St) - logz, hi = x > logeps ? x : logeps;
                okB = pref * (hi + log(exp(x - hi) + exp(logeps - hi)));
                const double dbdl = pref / (1.0 + exp(logeps - x));   // dB / d log p
                for (int j = 0; j < d; j++) okG[j] = dbdl * Gt[j] / St;
            } else {                                      // no kernel: B = pref log eps, flat
                okB = pref * logeps;
                for (int j = 0; j < d; j++) okG[j] = 0.0;
            }
        }
    }
    __syncthreads();
    __shared__ double e_sh;
    // 0.8.19: dE/ds of each CV from its terms on its own thread of warp 0 (term order, the 0.8.18 per-CV order), the
    // energy sum over the terms on warp 1's lane 0 at the same time (term order); then thread 0 adds springs / table /
    // PBMetaD after them, as 0.8.18
    __shared__ double e_terms;
    if (tid < 32) {
        for (int c = tid; c < p.n_cv; c += 32) {
            double acc = 0.0;
            for (int t = 0; t < p.n_terms; t++)
                if (tOn[t] && p.term_cv[t] == c) acc += tC[t] * tD[t];
            dEds[c] = acc;
        }
    } else if (tid == 32) {
        double et = 0.0;
        for (int t = 0; t < p.n_terms; t++)
            if (tOn[t]) et += tA[t] * tB[t];
        e_terms = et;
    }
    __syncthreads();
    if (tid == 0) {                                       // energy terms: thread 0, 0.8.14 order
    double e = e_terms;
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
    if (p.n_lr > 0) {                                     // 0.8.23: lowrank_opes (factors from the threads above)
        e += p.table[0] * p.lr_kp * log(lrQv);
        for (int j = 0; j < p.n_lr; j++) dEds[p.lr_cv[j]] += lrE[j];
    }
    if (p.n_ok > 0) {                                     // 0.8.25: kernel-sum OPES (merged above)
        e += okB;
        if (p.ok_proj) {
            const double* A = p.table + 4;
            for (int i = 0; i < p.n_ok; i++) {
                double acc = 0.0;
                for (int j = 0; j < p.ok_d; j++) acc += okG[j] * A[j * p.n_ok + i];
                dEds[p.ok_cv[i]] += acc;
            }
        } else {
            for (int j = 0; j < p.n_ok; j++) dEds[p.ok_cv[j]] += okG[j];
        }
    }
    e_sh = e;
    }
    __syncthreads();
    // COMBINE: chain rule to the arguments, outermost layer first (0.8.8 nested combine: an inner combine's dE/ds is
    // complete before its own rows pass it on); one layer (no nesting) = rows in order, as up to 0.8.7.
    // 0.8.16: per layer, each row's product dE/ds_cv * coef * pow on its own thread (a row's cv is complete: it only
    // receives from outer layers), then thread 0 adds product * tr in row order (the 0.8.15 multiply-add)
    __shared__ double cA[kMaxTerms];
    for (int L = p.n_comb_layers - 1; L >= 0; L--) {
        for (int r = tid; r < p.n_comb; r += nth)
            if (p.comb_layer[r] == L && !(p.any_comb_func && p.comb_func[r] == 3))
                cA[r] = dEds[p.comb_cv[r]] * p.comb_coef[r] * p.comb_pow[r];
        __syncthreads();
        // 0.8.19: one thread per receiving CV, the layer's rows in row order (0.8.18: thread 0 over all rows). A row of
        // layer L sends to CVs of earlier layers and reads dE/ds of its own combine CV, which no row of layer L
        // writes, so each receiver gets the 0.8.18 updates in the 0.8.18 order
        for (int c = tid; c < p.n_cv; c += nth) {
            double acc = dEds[c];
            bool hit = false;
            for (int r = 0; r < p.n_comb; r++)
                if (p.comb_layer[r] == L) {
                    if (p.any_comb_func && p.comb_func[r] == 3) {   // 0.8.14: CVPATH: dE/ds_arg_j += dE/ds_path dpath/ds_j
                        const int q = static_cast<int>(p.comb_pow[r]);
                        for (int j = 0; j < p.cp_m[q]; j++)
                            if (p.cp_arg[q][j] == c) { acc += dEds[p.comb_cv[r]] * cpg[q][j]; hit = true; }
                    } else if (p.comb_arg[r] == c) {    // power / trig (0.8.14: d/dx c cos(n x) = -c n sin(n x))
                        acc += cA[r] * tr[r];
                        hit = true;
                    }
                }
            if (hit) dEds[c] = acc;
        }
        __syncthreads();
    }
    if (tid == 0) {
    if (p.n_mate > 0)                                     // 0.8.32: a mate row passes its CV's dE/ds to its own points
        for (int c = 0; c < p.n_cv; c++)
            if (p.cv_kind[c] == 32 || p.cv_kind[c] == 33) dEds[c] = dEds[p.cv_mate[c]];
    if (p.pair_dEds != nullptr)
        for (int c = 0; c < p.n_cv; c++)
            if ((p.cv_kind[c] >= 7 && p.cv_kind[c] <= 10) || p.cv_kind[c] == 12 || p.cv_kind[c] == 13)
                if (p.cv_sqrt[c] < 2)
                p.pair_dEds[c] = !p.cv_sqrt[c] ? dEds[c] : (s[c] > 0.0 ? dEds[c] / (2.0 * s[c]) : 0.0);   // 0.8.20
                else {                                    // 0.8.32 min_distance: ds/dS, S = sum exp(z - m)
                    const double b = p.cv_par[c][0];
                    p.pair_dEds[c] = dEds[c] * (p.cv_sqrt[c] == 2 ? -s[c] * s[c] / b : (p.cv_sqrt[c] == 3 ? -1.0 / b : b)) / p.pair_s[c];
                }
        *energy = e_sh;
    }
    __syncthreads();
    // forces: one thread per atom / group point, its contributions in the 0.8.14 (CV, point) order
    for (int k = tid; k < p.n_unique + p.n_grp; k += nth) {
        const int u = k < p.n_unique ? k : kMaxUnique + (k - p.n_unique);
        for (int e = p.fa_off[k]; e < p.fa_off[k + 1]; e++) {   // 0.8.16: this point's (CV, slot) entries, 0.8.15 order
            const int c = p.fa_ca[e] >> 2, a = p.fa_ca[e] & 3;
            for (int i = 0; i < 3; i++) f[u][i] -= dEds[c] * g[c][a][i];
        }
        if (k < p.n_unique)
            for (int i = 0; i < 3; i++) forces[3 * p.unique[u] + i] = (float) f[u][i];
        else                                              // forces on group points, spread by groupForceKernel
            for (int i = 0; i < 3; i++) p.grp_f[3 * (k - p.n_unique) + i] = f[u][i];
    }
}

thread_local std::string g_create_error;

// ---- 0.8.21: 2D table fitted on the device (table_fit 1; docs/design_gpu_spline.md, user "走起" 2026-11-27) ----------
// ost_spline2d_mt (ost_spline_host.cpp, non-periodic) on the GPU with the same operations on the same operands in the same
// order: every add / subtract / multiply is an explicit round-to-nearest intrinsic (no FMA contraction, whatever the
// compiler flags of the rest of this module), divisions are __ddiv_rn (IEEE). The axis-only quantities come from the same
// Axis1D code (ost_spline_axis.h) on the host. One thread per line for the three derivative passes (a line's sweep is
// sequential, as on the host; lines are independent; build_v2 splits rhs / sweep / node derivatives), one thread per
// cell for the 16 coefficients.
struct SplineAxisDev {                // device pointers; non-periodic axis (m = n)
    int n;
    const double *x, *a, *beta_i, *g;           // nodes; Axis1D's a, beta_i, g (n each)
    const double *dx, *dadx, *wl, *wu;          // per node: Axis1D::Node dx, dadx, weight_lower, weight_upper
    const int *lower, *upper;
};

__constant__ int kSplineWt[256] = {   // OpenMM's create2DSpline weights (ost_spline_host.cpp, same order)
    1, 0, -3, 2, 0, 0, 0, 0, -3, 0, 9, -6, 2, 0, -6, 4,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, -9, 6, -2, 0, 6, -4,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, -6, 0, 0, -6, 4,
    0, 0, 3, -2, 0, 0, 0, 0, 0, 0, -9, 6, 0, 0, 6, -4,
    0, 0, 0, 0, 1, 0, -3, 2, -2, 0, 6, -4, 1, 0, -3, 2,
    0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 3, -2, 1, 0, -3, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 2, 0, 0, 3, -2,
    0, 0, 0, 0, 0, 0, 3, -2, 0, 0, -6, 4, 0, 0, 3, -2,
    0, 1, -2, 1, 0, 0, 0, 0, 0, -3, 6, -3, 0, 2, -4, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 3, -6, 3, 0, -2, 4, -2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 3, 0, 0, 2, -2,
    0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 3, -3, 0, 0, -2, 2,
    0, 0, 0, 0, 0, 1, -2, 1, 0, -2, 4, -2, 0, 1, -2, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2, -1, 0, 1, -2, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, -1, 1,
    0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 2, -2, 0, 0, -1, 1
};

// Axis1D::node_derivatives (non-periodic), split into three kernels (build_v2): the rhs w and the node derivatives are
// independent per node (one thread per (line, node)); only the tridiagonal sweep is sequential (one thread per line).
// Same operations on the same operands as the host. Lines: t < n0 read y0 + t * y_line and write o0 + t * o_line, the
// rest read y1 / write o1 (lets the x-rows of the values and of d2 run in one launch). Element k of a line at
// y[k * y_elem] / o[k * o_elem]; scratch w / d thread-interleaved: element k of line t at k * nlines + t.
struct SplineLines {
    const double* y0;
    const double* y1;
    double* o0;
    double* o1;
    long long y_line, y_elem, o_line, o_elem;
    int n0, nlines;
};

__device__ __forceinline__ const double* lineY(const SplineLines& L, int t) {
    return t < L.n0 ? L.y0 + t * L.y_line : L.y1 + (t - L.n0) * L.y_line;
}

__global__ void splineRhsKernel(const SplineAxisDev A, const SplineLines L, double* __restrict__ w) {
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<long long>(L.nlines) * A.n) return;
    const int t = static_cast<int>(g % L.nlines), i = static_cast<int>(g / L.nlines);
    if (i == 0 || i == A.n - 1) {
        w[g] = 0.0;
        return;
    }
    const double* y = lineY(L, t);
    const double* x = A.x;
    const long long e = L.y_elem;
    w[g] = __dmul_rn(6.0, __dsub_rn(__ddiv_rn(__dsub_rn(y[(i + 1) * e], y[i * e]), __dsub_rn(x[i + 1], x[i])),
                                    __ddiv_rn(__dsub_rn(y[i * e], y[(i - 1) * e]), __dsub_rn(x[i], x[i - 1]))));
}

__global__ void splineSweepKernel(const SplineAxisDev A, int nlines, const double* __restrict__ w, double* __restrict__ d) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nlines) return;
    const long long ld = nlines;
    const int n = A.n;
    double prev = __ddiv_rn(w[t], A.beta_i[0]);
    d[t] = prev;
    for (int i = 1; i < n; i++) {
        prev = __ddiv_rn(__dsub_rn(w[i * ld + t], __dmul_rn(A.a[i], prev)), A.beta_i[i]);
        d[i * ld + t] = prev;
    }
    for (int i = n - 2; i >= 0; i--) {
        prev = __dsub_rn(d[i * ld + t], __dmul_rn(A.g[i + 1], prev));
        d[i * ld + t] = prev;
    }
}

__global__ void splineNodeKernel(const SplineAxisDev A, const SplineLines L, const double* __restrict__ d) {
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<long long>(L.nlines) * A.n) return;
    const int t = static_cast<int>(g % L.nlines), j = static_cast<int>(g / L.nlines);
    const double* y = lineY(L, t);
    double* out = t < L.n0 ? L.o0 + t * L.o_line : L.o1 + (t - L.n0) * L.o_line;
    const long long ld = L.nlines, e = L.y_elem;
    const int lo = A.lower[j], up = A.upper[j];
    const double t1 = __dsub_rn(__dmul_rn(A.dadx[j], y[lo * e]), __dmul_rn(A.dadx[j], y[up * e]));
    const double t2 = __dadd_rn(__dmul_rn(A.wl[j], d[lo * ld + t]), __dmul_rn(A.wu[j], d[up * ld + t]));
    out[j * L.o_elem] = __dadd_rn(t1, __ddiv_rn(__dmul_rn(t2, A.dx[j]), 6.0));
}

// one direction: rhs, sweep, node derivatives for every line of L (scratch 2 * nlines * A.n doubles)
inline void splineLines(const SplineAxisDev& A, const SplineLines& L, double* scratch, cudaStream_t cs) {
    const long long nn = static_cast<long long>(L.nlines) * A.n;
    double* w = scratch;
    double* d = scratch + nn;
    const unsigned nb = static_cast<unsigned>((nn + 255) / 256);
    splineRhsKernel<<<nb, 256, 0, cs>>>(A, L, w);
    splineSweepKernel<<<(L.nlines + 31) / 32, 32, 0, cs>>>(A, L.nlines, w, d);
    splineNodeKernel<<<nb, 256, 0, cs>>>(A, L, d);
}

// ost_spline2d_mt's coefficient loop, one thread per cell (i, j) at i + (nx - 1) j
__global__ void splineCoefKernel(const double* __restrict__ v, const double* __restrict__ d1,
                                 const double* __restrict__ d2, const double* __restrict__ d12,
                                 const double* __restrict__ X, const double* __restrict__ Y, int nx, int ny,
                                 double* __restrict__ c_out) {
    const long long cell = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cell >= static_cast<long long>(nx - 1) * (ny - 1)) return;
    const int i = static_cast<int>(cell % (nx - 1)), j = static_cast<int>(cell / (nx - 1));
    const int ni = i + 1, nj = j + 1;
    const double deltax = __dsub_rn(X[ni], X[i]), deltay = __dsub_rn(Y[nj], Y[j]);
    const long long k0 = i + static_cast<long long>(j) * nx, k1 = ni + static_cast<long long>(j) * nx,
                    k2 = ni + static_cast<long long>(nj) * nx, k3 = i + static_cast<long long>(nj) * nx;
    const long long kk[4] = {k0, k1, k2, k3};
    double rhs[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        rhs[k] = v[kk[k]];
        rhs[k + 4] = __dmul_rn(d1[kk[k]], deltax);
        rhs[k + 8] = __dmul_rn(d2[kk[k]], deltay);
        rhs[k + 12] = __dmul_rn(__dmul_rn(d12[kk[k]], deltax), deltay);
    }
    double* c = c_out + 16 * cell;
#pragma unroll
    for (int k = 0; k < 16; k++) {
        double sum = 0.0;
#pragma unroll
        for (int m = 0; m < 16; m++) sum = __dadd_rn(sum, __dmul_rn(static_cast<double>(kSplineWt[k + 16 * m]), rhs[m]));
        c[k] = sum;
    }
}

// Host side of the fit: the axis quantities (Axis1D, non-periodic) packed for the device, and the launch sequence.
struct SplineFitHost {
    int nx = 0, ny = 0;
    std::vector<double> dbl;              // per axis: x, a, beta_i, g, dx, dadx, wl, wu (8 n)
    std::vector<int> ints;                // per axis: lower, upper (2 n)
    size_t ax_dbl_off[2] = {0, 0}, ax_int_off[2] = {0, 0};
    // device: one double block = [axis dbl | coefficients 16 cells | d1 | d2 | d12 | scratch 2 nx ny], one int block
    double* d_dbl = nullptr;
    int* d_int = nullptr;
    size_t coef_off = 0, d1_off = 0, d2_off = 0, d12_off = 0, scr_off = 0, total = 0;

    void prepare(const std::vector<double>& X, const std::vector<double>& Y) {
        nx = static_cast<int>(X.size());
        ny = static_cast<int>(Y.size());
        dbl.clear();
        ints.clear();
        const std::vector<double>* axes[2] = {&X, &Y};
        for (int a = 0; a < 2; a++) {
            const Axis1D ax(*axes[a], false);
            ax_dbl_off[a] = dbl.size();
            ax_int_off[a] = ints.size();
            dbl.insert(dbl.end(), ax.x.begin(), ax.x.end());
            dbl.insert(dbl.end(), ax.a.begin(), ax.a.end());
            dbl.insert(dbl.end(), ax.beta_i.begin(), ax.beta_i.end());
            dbl.insert(dbl.end(), ax.g.begin(), ax.g.end());
            for (const auto& nd : ax.nodes) dbl.push_back(nd.dx);
            for (const auto& nd : ax.nodes) dbl.push_back(nd.dadx);
            for (const auto& nd : ax.nodes) dbl.push_back(nd.weight_lower);
            for (const auto& nd : ax.nodes) dbl.push_back(nd.weight_upper);
            for (const auto& nd : ax.nodes) ints.push_back(nd.lower);
            for (const auto& nd : ax.nodes) ints.push_back(nd.upper);
        }
        const size_t nn = static_cast<size_t>(nx) * ny, cells = static_cast<size_t>(nx - 1) * (ny - 1);
        coef_off = dbl.size();
        d1_off = coef_off + 16 * cells;
        d2_off = d1_off + nn;
        d12_off = d2_off + nn;
        scr_off = d12_off + nn;
        total = scr_off + 4 * nn;      // w and d of the merged x-row pass (2 ny lines)
    }
    SplineAxisDev axis(int a) const {
        const int n = a == 0 ? nx : ny;
        const double* b = d_dbl + ax_dbl_off[a];
        const int* bi = d_int + ax_int_off[a];
        return SplineAxisDev{n, b, b + n, b + 2 * n, b + 3 * n, b + 4 * n, b + 5 * n, b + 6 * n, b + 7 * n, bi, bi + n};
    }
    const double* coefficients() const { return d_dbl + coef_off; }
    // allocate once (in the current CUDA context) and upload the axis quantities on `cs`
    cudaError_t ensure(cudaStream_t cs) {
        if (d_dbl) return cudaSuccess;
        cudaError_t e = cudaMalloc(&d_dbl, total * sizeof(double));
        if (e == cudaSuccess) e = cudaMalloc(&d_int, ints.size() * sizeof(int));
        if (e == cudaSuccess) e = cudaMemcpyAsync(d_dbl, dbl.data(), dbl.size() * sizeof(double), cudaMemcpyHostToDevice, cs);
        if (e == cudaSuccess) e = cudaMemcpyAsync(d_int, ints.data(), ints.size() * sizeof(int), cudaMemcpyHostToDevice, cs);
        if (e != cudaSuccess) release();
        return e;
    }
    // node values v (device, nx * ny, x fastest) -> coefficients(): rows (d1), columns (d2), rows of d2 (d12), cells
    cudaError_t fit(const double* v, cudaStream_t cs) const {
        const SplineAxisDev ax = axis(0), ay = axis(1);
        double* d1 = d_dbl + d1_off;
        double* d2 = d_dbl + d2_off;
        double* d12 = d_dbl + d12_off;
        double* scr = d_dbl + scr_off;
        // y-columns of the values -> d2 (line = column i, elements strided by nx)
        splineLines(ay, SplineLines{v, v, d2, d2, 1, nx, 1, nx, nx, nx}, scr, cs);
        // x-rows of the values -> d1 and x-rows of d2 -> d12 in one launch (2 ny lines; independent, as on the host)
        splineLines(ax, SplineLines{v, d2, d1, d12, nx, 1, nx, 1, ny, 2 * ny}, scr, cs);
        const long long cells = static_cast<long long>(nx - 1) * (ny - 1);
        splineCoefKernel<<<static_cast<unsigned>((cells + 127) / 128), 128, 0, cs>>>(v, d1, d2, d12, ax.x, ay.x, nx, ny,
                                                                                      d_dbl + coef_off);
        return cudaGetLastError();
    }
    void release() {
        if (d_dbl) cudaFree(d_dbl);
        if (d_int) cudaFree(d_int);
        d_dbl = nullptr;
        d_int = nullptr;
    }
};

// ---- 0.8.22: OPES table from the kernels on the device (table_src 1; docs/design_opes_gpu_table.md, user "可" 2026-11-27)
// `tables` = [n_kernels, zed, kdenorm, kernel rows x capacity]; the kernel count also comes in globals[opes_n_slot]
// (host-visible: launch sizes; -1 = the all-zero table before the first commit, as the host path's initial table). A row =
// [height, centre (2), sigma (2)] in the Sidecar's (PLUMED's) kernel order. V at node (i0, i1) (i0 fastest) =
// scale log(P / kdenorm / zed + eps), P = sum of h (exp(-norm2 / 2) - val_at_cutoff) over the kernels with norm2 < cut2,
// norm2 = sum_i ((x_i - c_i) / s_i)^2 (non-periodic axes; x = the Sidecar grid's nodes, opes_x). As OPESMethod.grid_values
// up to rounding: the kernels are grouped by coarse cells (stable radix sort by cell, so by index inside a cell) and
// each node sums the 3 x 3 neighbouring cells in a fixed order (deterministic; another grouping than the CPU's blocks,
// and the device's exp / log). The node values then go through the 0.8.21 fit (SplineFitHost).
struct OpesTableParams {
    int nx, ny, cap, n;           // n: kernels in use (-1: the all-zero table)
    double scale, eps, cut2, vac;
    double dx[2], xmin[2];
    const double* x;              // device: nx node coordinates of axis 0, then ny of axis 1
    const double* tab;            // device: the `tables` buffer
    double* nodes;                // device: nx * ny node values (output)
    int* cell;                    // device, cap: coarse cell of each kernel
    int* order;                   // device, cap: kernel indices sorted by cell (stable)
    int* cell_key_sorted;         // device, cap
    int* idx_in;                  // device, cap: 0 .. n-1
    int* cstart;                  // device, nx * ny: first position of a coarse cell in `order` (-1: empty)
    int* cend;                    // device, nx * ny
    int* geo;                     // device, 4: coarse size and count per axis
};

__device__ __forceinline__ int floordiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// one block: n kernels, max sigma per axis -> coarse cell size = ceil(cut * max sigma / dx) per axis (>= 1)
__global__ void opesGeoKernel(const OpesTableParams q) {
    __shared__ double m0[256], m1[256];
    const int n = q.n;
    double a = 0.0, b = 0.0;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        const double* r = q.tab + 3 + 5 * static_cast<long long>(k);
        a = fmax(a, r[3]);
        b = fmax(b, r[4]);
    }
    m0[threadIdx.x] = a;
    m1[threadIdx.x] = b;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            m0[threadIdx.x] = fmax(m0[threadIdx.x], m0[threadIdx.x + s]);
            m1[threadIdx.x] = fmax(m1[threadIdx.x], m1[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double cut = sqrt(q.cut2);
        const double ms[2] = {m0[0], m1[0]};
        const int nn[2] = {q.nx, q.ny};
        for (int i = 0; i < 2; i++) {
            int c = static_cast<int>(ceil(cut * ms[i] / q.dx[i]));
            c = c < 1 ? 1 : (c > nn[i] ? nn[i] : c);
            q.geo[i] = c;
            q.geo[2 + i] = (nn[i] + c - 1) / c;
        }
    }
}

__global__ void opesCellKernel(const OpesTableParams q) {
    const int n = q.n;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double* r = q.tab + 3 + 5 * static_cast<long long>(k);
    int cc[2];
    for (int i = 0; i < 2; i++) {
        const int ci = static_cast<int>(floor((r[1 + i] - q.xmin[i]) / q.dx[i]));
        int c = floordiv(ci, q.geo[i]);
        c = c < 0 ? 0 : (c >= q.geo[2 + i] ? q.geo[2 + i] - 1 : c);
        cc[i] = c;
    }
    q.cell[k] = cc[0] + q.geo[2] * cc[1];
    q.idx_in[k] = k;
}

__global__ void opesCellRangeKernel(const OpesTableParams q) {
    const int n = q.n;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int c = q.cell_key_sorted[p];
    if (p == 0 || q.cell_key_sorted[p - 1] != c) q.cstart[c] = p;
    if (p == n - 1 || q.cell_key_sorted[p + 1] != c) q.cend[c] = p + 1;
}

__global__ void opesNodeKernel(const OpesTableParams q) {
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<long long>(q.nx) * q.ny) return;
    const int n = q.n;
    if (n < 0) {                  // before the first commit: the all-zero table (as the host path's initial table)
        q.nodes[g] = 0.0;
        return;
    }
    const double zed = q.tab[1], kdenorm = q.tab[2];
    const int i0 = static_cast<int>(g % q.nx), i1 = static_cast<int>(g / q.nx);
    const double x0 = q.x[i0], x1 = q.x[q.nx + i1];
    const int C0 = q.geo[0], C1 = q.geo[1], N0 = q.geo[2], N1 = q.geo[3];
    const int I0 = i0 / C0, I1 = i1 / C1;
    double p = 0.0;
    if (n > 0) {
        for (int d1 = -1; d1 <= 1; d1++) {
            const int J1 = I1 + d1;
            if (J1 < 0 || J1 >= N1) continue;
            for (int d0 = -1; d0 <= 1; d0++) {
                const int J0 = I0 + d0;
                if (J0 < 0 || J0 >= N0) continue;
                const int c = J0 + N0 * J1;
                const int s = q.cstart[c];
                if (s < 0) continue;
                const int e = q.cend[c];
                for (int t = s; t < e; t++) {
                    const double* r = q.tab + 3 + 5 * static_cast<long long>(q.order[t]);
                    const double a = (x0 - r[1]) / r[3], b = (x1 - r[2]) / r[4];
                    const double norm2 = a * a + b * b;
                    if (norm2 < q.cut2) p += r[0] * (exp(-0.5 * norm2) - q.vac);
                }
            }
        }
    }
    q.nodes[g] = q.scale * log(p / kdenorm / zed + q.eps);
}

struct OpesTableHost {
    OpesTableParams q{};
    std::vector<double> x;        // nx + ny node coordinates (opes_x)
    void* d_dbl = nullptr;        // x, nodes
    void* d_int = nullptr;        // cell, order, cell_key_sorted, idx_in, cstart, cend, geo
    void* d_tmp = nullptr;        // CUB temporary storage
    size_t tmp_bytes = 0;

    cudaError_t ensure(cudaStream_t cs) {
        if (d_dbl) return cudaSuccess;
        const size_t nn = static_cast<size_t>(q.nx) * q.ny, cap = static_cast<size_t>(q.cap);
        cudaError_t e = cudaMalloc(&d_dbl, (x.size() + nn) * sizeof(double));
        if (e == cudaSuccess) e = cudaMalloc(&d_int, (4 * cap + 2 * nn + 4) * sizeof(int));
        if (e == cudaSuccess) {
            double* dd = static_cast<double*>(d_dbl);
            int* di = static_cast<int*>(d_int);
            q.x = dd;
            q.nodes = dd + x.size();
            q.cell = di;
            q.order = di + cap;
            q.cell_key_sorted = di + 2 * cap;
            q.idx_in = di + 3 * cap;
            q.cstart = di + 4 * cap;
            q.cend = di + 4 * cap + nn;
            q.geo = di + 4 * cap + 2 * nn;
            e = cudaMemcpyAsync(dd, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice, cs);
        }
        if (e == cudaSuccess)
            e = cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, q.cell, q.cell_key_sorted, q.idx_in, q.order, q.cap);
        if (e == cudaSuccess) e = cudaMalloc(&d_tmp, tmp_bytes > 0 ? tmp_bytes : 1);
        if (e != cudaSuccess) release();
        return e;
    }
    // tab: the device `tables` buffer; n_host: the kernel count from globals[opes_n_slot]
    cudaError_t compute(const double* tab, int n_host, cudaStream_t cs) {
        q.tab = tab;
        q.n = n_host;
        const long long nn = static_cast<long long>(q.nx) * q.ny;
        opesGeoKernel<<<1, 256, 0, cs>>>(q);
        cudaError_t e = cudaMemsetAsync(q.cstart, 0xff, nn * sizeof(int), cs);    // -1: empty cell
        if (e == cudaSuccess && n_host > 0) {
            opesCellKernel<<<(n_host + 255) / 256, 256, 0, cs>>>(q);
            size_t tb = tmp_bytes;
            e = cub::DeviceRadixSort::SortPairs(d_tmp, tb, q.cell, q.cell_key_sorted, q.idx_in, q.order, n_host, 0,
                                                32, cs);
            if (e == cudaSuccess) opesCellRangeKernel<<<(n_host + 255) / 256, 256, 0, cs>>>(q);
        }
        if (e == cudaSuccess) opesNodeKernel<<<static_cast<unsigned>((nn + 127) / 128), 128, 0, cs>>>(q);
        return e == cudaSuccess ? cudaGetLastError() : e;
    }
    void release() {
        if (d_dbl) cudaFree(d_dbl);
        if (d_int) cudaFree(d_int);
        if (d_tmp) cudaFree(d_tmp);
        d_dbl = d_int = d_tmp = nullptr;
    }
};

struct Slot {
    void* ptr = nullptr;
    size_t nbytes = 0;
};

struct GeomModule {
    std::mutex mu;
    int n_atoms = 0;
    GeomParams p;                         // static part filled at create; kappa / at filled at enqueue
    std::vector<int> term_kappa_slot, term_at_slot, spring_kappa_slot;
    double* ok_part = nullptr;            // 0.8.31: in d_dbl
    size_t table_len = 0;                 // doubles expected in `tables` (0: no table)
    // 0.8.21: table_fit 1 = `tables` holds the 2D node values, the coefficients are fitted on the device (SplineFitHost)
    // whenever globals[table_seq_slot] differs from the value of the last fit (and at the first enqueue)
    int table_fit = 0, table_seq_slot = -1;
    bool fit_valid = false;
    double fit_seq = 0.0;
    SplineFitHost fit;
    // 0.8.22: table_src 1 = the node values come from OPES kernels in `tables` (OpesTableHost), kernel count in
    // globals[opes_n_slot]
    int table_src = 0, opes_n_slot = -1;
    OpesTableHost opes;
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
    void* d_hhot = nullptr;                   // 0.8.28: hyd_hot
    void* d_match = nullptr;                  // 0.8.34: match_buf, match_len ints
    size_t match_len = 0;
    std::vector<int> match_cv, match_first;   // 0.8.34: module CV of match_k[m]; pcv_first (value blocks) of every sum CV
    // pair CVs (kind 7): host arrays built at create, copied to the device once at the first enqueue
    PairParams q;                         // static part; device pointers set by ensure_device
    std::vector<int> h_int;               // pair_i, pair_j, pair_cv, row_atom, row_start, ent_pair, ent_sign, pcv_first, pcv_index
    std::vector<double> h_pair_w;
    std::vector<double> h_ss_ref;
    std::vector<double> h_msd;            // RMSD CVs: centred reference (3 per atom), align weights, displace weights
    int n_msd_atoms = 0;
    size_t hyd_gpart_len = 0;             // doubles of PairParams::hyd_gpart (0.5.0)
    size_t off_int[43] = {0};
    int n_st_list = 0;                    // Steinhardt CVs in list mode (0.8.3)
    long long st_mask_words = 0;
    void* d_smask = nullptr;
    void* d_sfacc = nullptr;                // 0.8.5: Steinhardt fixed-point forces
    void* d_scsr = nullptr;                 // 0.8.9: Steinhardt CSR offsets / cursors / lengths
    void* d_scrow = nullptr;                // 0.8.9: Steinhardt CSR rows, grown with the neighbor-pair capacity
    void* d_sstage = nullptr;               // 0.8.13: staged (centre, row) entries, same capacity
    long long scrow_cap = 0;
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
    std::vector<double> cp_frames_host;   // 0.8.14: CV-space path frames, copied once at the first enqueue
    void* d_cpf = nullptr;
    // 0.8.17: branch streams (0 msd, 1 hydration, 2 Steinhardt) and events (fork, then one join per branch)
    cudaStream_t br[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_fork = nullptr, ev_br[3] = {nullptr, nullptr, nullptr};
    ~GeomModule() {                       // module lifetime = the Context's; errors here have nowhere to go
        for (int b = 0; b < 3; b++) {
            if (br[b]) cudaStreamDestroy(br[b]);
            if (ev_br[b]) cudaEventDestroy(ev_br[b]);
        }
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (d_cpf) cudaFree(d_cpf);
        if (d_int) cudaFree(d_int);
        if (d_dbl) cudaFree(d_dbl);
        if (d_gint) cudaFree(d_gint);
        if (d_gdbl) cudaFree(d_gdbl);
        if (d_hmask) cudaFree(d_hmask);
        if (d_hhot) cudaFree(d_hhot);
        if (d_match) cudaFree(d_match);
        if (d_smask) cudaFree(d_smask);
        if (d_sfacc) cudaFree(d_sfacc);
        if (d_scsr) cudaFree(d_scsr);
        if (d_scrow) cudaFree(d_scrow);
        if (d_sstage) cudaFree(d_sstage);
        fit.release();
        opes.release();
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
    std::vector<double> pi, pj, pc, pw, qcv, qr0, qnn, qcs, qce, pshare;   // pshare: 0.8.8 pair_share
    std::vector<double> qfn, qsqrt;                                          // 0.8.20: pcv_fn, pcv_sqrt (drmsd)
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
                          "st_lnn", "st_lstart", "st_lend", "pair_share", "pcv_fn", "pcv_sqrt"};
    std::vector<double>* lists[] = {&pi, &pj, &pc, &pw, &qcv, &qr0, &qnn, &qcs, &qce, &scv, &salpha, &sr0, &sd0,
                                    &snn, &smm, &sbond, &scut, &sref, &sgcv, &sgat, &mcv, &mopt, &msq, &mwhole, &mn,
                                    &mat, &mref, &mal, &mdi, &hcv, &hon, &hoff, &hnw, &hnl, &hsolv, &hsolu, &hlist,
                                    &tcv, &tblk, &tlam, &tz, &bn, &bnf, &bwhole, &bat, &bref, &bal, &bdi, &stype,
                                    &qcv_, &ql, &qr0_, &qnn_, &qst, &qen, &qna, &qnb, &qcen, &qnei, &qlist,
                                    &qloc, &qlr0, &qlnn, &qlst, &qlen, &pshare, &qfn, &qsqrt};
    static_assert(sizeof(keys) / sizeof(keys[0]) == sizeof(lists) / sizeof(lists[0]), "keys / lists");
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const std::string pr = optional_list(config, keys[i], *lists[i]);
        if (!pr.empty()) return pr;
    }
    for (auto* l : {&pj, &pc, &pw})
        if (l->size() != pi.size()) return "every pair_* list must hold one entry per pair";
    for (auto* l : {&qr0, &qnn, &qcs, &qce})
        if (l->size() != qcv.size()) return "every pcv_* list must hold one entry per pair CV";
    if (qfn.empty()) qfn.assign(qcv.size(), 0.0);                 // 0.8.20: absent = all switch CVs
    if (qsqrt.empty()) qsqrt.assign(qcv.size(), 0.0);
    if (qfn.size() != qcv.size() || qsqrt.size() != qcv.size())
        return "pcv_fn / pcv_sqrt must hold one entry per pair CV";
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
        if (!(qfn[k] == 0 || qfn[k] == 1 || qfn[k] == 2 || qfn[k] == 3 || qfn[k] == 4 || qfn[k] == 5 || qfn[k] == 6 || qfn[k] == 7))
            return where + "pcv_fn must be 0 (switch), 1 (drmsd), 2 (native contacts), 3 (screened Coulomb), 4 / 5 / 6 (min_distance) or 7 (site_match)";
        if (!(qsqrt[k] == 0 || qsqrt[k] == 1) || (qsqrt[k] == 1 && qfn[k] != 1))
            return where + "pcv_sqrt must be 0 or 1, and 1 only with pcv_fn 1";
        Q.cv_fn[c] = static_cast<int>(qfn[k]);
        P.cv_sqrt[c] = static_cast<unsigned char>(qsqrt[k]);
        Q.cv_pbc[c] = P.cv_pbc[c];
        if (qfn[k] == 7) {                            // 0.8.33 site_match
            if (!(qnn[k] >= 1 && qnn[k] <= kMatchSites && qnn[k] == std::floor(qnn[k])))
                return where + "pcv_fn 7 needs pcv_nn = the number of sites, 1 .. " + std::to_string(kMatchSites);
            if (!(qr0[k] >= 1 && qr0[k] <= kMatchAtoms && qr0[k] == std::floor(qr0[k])))
                return where + "pcv_fn 7 needs pcv_r0 = max_atoms, 1 .. " + std::to_string(kMatchAtoms);
            if (!(std::isfinite(qce[k]) && qcs[k] > 0 && qce[k] > qcs[k])) return where + "pcv_fn 7 needs 0 < pcv_cut_start < pcv_cut_end";
            Q.cv_m[c] = static_cast<int>(qnn[k]);
            Q.cv_r02[c] = qr0[k];
            Q.cv_start2[c] = qcs[k] * qcs[k];
            Q.cv_end2[c] = qce[k] * qce[k];
            Q.match_pre2[c] = static_cast<float>((qce[k] + kStPreMargin) * (qce[k] + kStPreMargin));   // 0.8.34
            Q.match_k[Q.n_match++] = k;
            continue;
        }
        if (qfn[k] != 0) {                            // 0.8.20 drmsd: no switch parameters; scale set from the pairs
            if (qcs[k] != 0 || qce[k] != 0) return where + "pcv_fn 1 .. 6 take no cutoff (pcv_cut_start / end 0)";
            if (qfn[k] >= 2) {                        // 0.8.29: beta / kappa
                if (!(std::isfinite(qr0[k]) && (qr0[k] > 0 || (qfn[k] == 3 && qr0[k] == 0))))
                    return where + "pcv_fn 2, 4, 5, 6 need pcv_r0 = beta > 0, pcv_fn 3 pcv_r0 = kappa >= 0";
                Q.cv_r02[c] = qr0[k];
                if (qfn[k] >= 4) {                    // 0.8.32
                    P.cv_sqrt[c] = static_cast<unsigned char>(qfn[k] - 2);
                    P.cv_par[c][0] = qr0[k];
                    Q.any_lse = 1;
                }
            }
            continue;
        }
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
            Q.st_list[k] = l;                             // 0.8.9: q~ pairs as a per-centre CSR, no mask words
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
        Q.hyd_pre2[k] = static_cast<float>((hoff[k] + kStPreMargin) * (hoff[k] + kStPreMargin));   // 0.8.17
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
        if ((Q.cv_fn[c] == 1 || Q.cv_fn[c] == 2) && !(pw[p] > 0)) return where + "drmsd reference distance (pair_w) must be > 0";
        if (Q.cv_fn[c] == 7 && !(pw[p] > 0)) return where + "pair_w (strength) must be > 0 for site_match (pcv_fn 7)";
        if (Q.cv_fn[c] == 7) Q.cv_scale[c] += 1.0;                      // 0.8.33: number of pairs
        if (Q.cv_fn[c] >= 4 && Q.cv_fn[c] <= 6 && pw[p] != 1) return where + "pair_w must be 1 for min_distance (pcv_fn 4, 5, 6)";
        if (Q.cv_fn[c] == 1 || Q.cv_fn[c] == 2) Q.cv_scale[c] += 1.0;   // count; inverted below
        prs.push_back({static_cast<int>(std::min(a, b)), static_cast<int>(std::max(a, b)), c, pw[p]});
    }
    for (int c = 0; c < n_cv; c++)                     // 0.8.20: drmsd weight 1 / N
        if (Q.cv_fn[c] == 1 || Q.cv_fn[c] == 2) {
            if (Q.cv_scale[c] == 0) return "drmsd CV " + std::to_string(c) + " has no pairs";
            Q.cv_scale[c] = 1.0 / Q.cv_scale[c];
        }
    for (int m = 0; m < Q.n_match; m++) {              // 0.8.33
        const int c = static_cast<int>(qcv[Q.match_k[m]]);
        if (Q.cv_scale[c] == 0 || std::fmod(Q.cv_scale[c], Q.cv_m[c]) != 0) return "site_match CV " + std::to_string(c) + ": the pairs must be sites x atoms";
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
    std::vector<int> row1, rowM;                      // 0.8.17: rows by entry count (pairForce kernels)
    for (size_t r = 0; r + 1 < row_start.size(); r++)
        (row_start[r + 1] - row_start[r] == 1 ? row1 : rowM).push_back(static_cast<int>(r));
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
    // 0.8.8 (CVGraph S2): pair_share = [1] groups the terms (padding included) by (i, j, PBC flag, switch parameters);
    // each group is evaluated once by pairSharedKernel and every term reads it (same arithmetic: same numbers)
    if (pshare.size() > 1 || (pshare.size() == 1 && pshare[0] != 0 && pshare[0] != 1))
        return "pair_share must be [0] or [1]";
    Q.pair_share = (pshare.size() == 1 && pshare[0] == 1 && np > 0) ? 1 : 0;
    for (int c = 0; c < n_cv; c++)
        if (Q.pair_share && Q.cv_fn[c] != 0) return "pair_share cannot be used with a drmsd pair CV (pcv_fn 1 .. 6)";
    {
        std::vector<int> a_u, u_i, u_j, u_c;
        if (Q.pair_share) {
            std::map<std::tuple<int, int, int, double, int, int, double, double>, int> uid;
            a_u.resize(np);
            for (int p = 0; p < np; p++) {
                const int c = prs[p].c;
                const auto key = std::make_tuple(prs[p].i, prs[p].j, Q.cv_pbc[c], Q.cv_r02[c], Q.cv_m[c], Q.cv_cut[c],
                                                 Q.cv_cut[c] ? Q.cv_start2[c] : 0.0, Q.cv_cut[c] ? Q.cv_end2[c] : 0.0);
                auto it = uid.find(key);
                if (it == uid.end()) {
                    it = uid.emplace(key, static_cast<int>(u_i.size())).first;
                    u_i.push_back(prs[p].i);
                    u_j.push_back(prs[p].j);
                    u_c.push_back(c);
                }
                a_u[p] = it->second;
            }
        }
        Q.n_pu = static_cast<int>(u_i.size());
        put(34, a_u);
        put(35, u_i);
        put(36, u_j);
        put(37, u_c);
    }
    put(38, row1);                                    // 0.8.17
    put(39, rowM);
    {                                                 // 0.8.28
        std::vector<int> bs, bl, rh(row_atom.size(), 1);
        for (int b = 0; b < h_nblk; b++)
            (Q.hyd_lfirst[h_blk_k[b] + 1] - Q.hyd_lfirst[h_blk_k[b]] <= 32 ? bs : bl).push_back(b);
        for (size_t r = 0; r + 1 < row_start.size(); r++)
            for (int e = row_start[r]; e < row_start[r + 1]; e++)
                if (ent[e].slot < hyd_slot0 || ent[e].slot >= hyd_slot0 + h_wpos) rh[r] = 0;
        for (size_t r = 0; Q.n_match > 0 && r + 1 < row_start.size(); r++) {   // 0.8.34
            bool all = true;
            for (int e = row_start[r]; e < row_start[r + 1]; e++) all = all && ent[e].slot < np && Q.cv_fn[prs[ent[e].slot].c] == 7;
            if (all) rh[r] = 2;
        }
        put(40, bs);
        put(41, bl);
        put(42, rh);
        Q.n_hyd_blk_s = static_cast<int>(bs.size());
        Q.n_hyd_blk_l = static_cast<int>(bl.size());
    }
    Q.n_row1 = static_cast<int>(row1.size());
    Q.n_rowM = static_cast<int>(rowM.size());
    s->h_ss_ref = ss_ref;
    s->h_msd.clear();                                 // msd_ref (3 per atom), msd_wa, msd_wd
    s->h_msd.insert(s->h_msd.end(), m_ref.begin(), m_ref.end());
    s->h_msd.insert(s->h_msd.end(), m_wa.begin(), m_wa.end());
    s->h_msd.insert(s->h_msd.end(), m_wd.begin(), m_wd.end());
    for (int m = 0; m < Q.n_match; m++) s->match_cv.push_back(static_cast<int>(qcv[Q.match_k[m]]));   // 0.8.34
    if (Q.n_match > 0) s->match_first = first;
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
    const size_t npu = static_cast<size_t>(Q.n_pu);  // 0.8.8 (S2): pu_f (1) + pu_g (4) per unique pair
    const size_t nd = np + nr + nm + npart + 3 * nslot + nc + nc + nfe + 3 * nma + s->hyd_gpart_len + s->path_coef_len +
                      s->st_len + 5 * npu +           // + st_q, st_sum (0.8.2)
                      (Q.n_match > 0 ? np : 0) +      // + match_K (0.8.33)
                      (Q.any_lse ? nc : 0) +          // + pair_shift (0.8.32)
                      (s->p.n_ok > 0 ? 10 * kOkBlocks : 0);   // + ok_part (0.8.31), last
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
    s->ok_part = s->p.n_ok > 0 ? D + nd - 10 * kOkBlocks : nullptr;   // 0.8.31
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
    Q.row1 = I + s->off_int[38];                      // 0.8.17
    Q.rowM = I + s->off_int[39];
    Q.hyd_blk_s = I + s->off_int[40];                 // 0.8.28
    Q.hyd_blk_l = I + s->off_int[41];
    Q.row_hyd = I + s->off_int[42];
    if (Q.n_hyd > 0) {
        cudaError_t e6 = cudaMalloc(&s->d_hhot, static_cast<size_t>(s->n_atoms) * sizeof(int));
        if (e6 != cudaSuccess) return std::string("CUDA allocation of the hydration atom flags: ") + cudaGetErrorString(e6);
        Q.hyd_hot = static_cast<int*>(s->d_hhot);
    }
    if (Q.n_match > 0) {                              // 0.8.34
        size_t n = static_cast<size_t>(s->n_atoms);
        for (int m = 0; m < Q.n_match; m++) {
            const int k = Q.match_k[m], c = s->match_cv[m];
            Q.match_p0[c] = s->match_first[k] * kReduceThreads;
            Q.match_off[c] = static_cast<int>(n);
            n += 1 + kMatchAtoms + static_cast<size_t>(Q.cv_scale[c]) / Q.cv_m[c];
        }
        cudaError_t e7 = cudaMalloc(&s->d_match, n * sizeof(int));
        if (e7 != cudaSuccess) return std::string("CUDA allocation of the site_match lists: ") + cudaGetErrorString(e7);
        Q.match_buf = static_cast<int*>(s->d_match);
        s->match_len = n;
    }
    Q.pair_u = I + s->off_int[34];                    // 0.8.8 (S2)
    Q.pu_i = I + s->off_int[35];
    Q.pu_j = I + s->off_int[36];
    Q.pu_cv = I + s->off_int[37];
    if (s->st_mask_words > 0) {                       // 0.8.5 LOCAL masks (0.8.3 q~ masks: CSR since 0.8.9), zeroed before every use
        cudaError_t e3 = cudaMalloc(&s->d_smask, static_cast<size_t>(s->st_mask_words) * sizeof(unsigned));
        if (e3 != cudaSuccess) return std::string("CUDA allocation of the Steinhardt masks: ") + cudaGetErrorString(e3);
        Q.st_mask = static_cast<unsigned*>(s->d_smask);
    }
    if (s->n_st_list > 0) {                           // 0.8.9: CSR offsets, cursors, lengths (rows: per enqueue, by capacity)
        cudaError_t e5 = cudaMalloc(&s->d_scsr, (3 * static_cast<size_t>(Q.st_ctot) + 2) * sizeof(int));
        if (e5 != cudaSuccess) return std::string("CUDA allocation of the Steinhardt CSR: ") + cudaGetErrorString(e5);
        Q.st_coff = static_cast<int*>(s->d_scsr);
        Q.st_ccur = Q.st_coff + Q.st_ctot + 1;
        Q.st_cnt = Q.st_ccur + Q.st_ctot;                 // 0.8.13: zeroed with the offsets and cursors
        Q.st_clen = Q.st_cnt + 1;
    }
    if (Q.n_st > 0) {                                 // 0.8.5: fixed-point Steinhardt forces, zeroed here and after use
        const size_t nf = 3 * static_cast<size_t>(s->n_atoms) * sizeof(long long);
        cudaError_t e4 = cudaMalloc(&s->d_sfacc, nf);
        if (e4 == cudaSuccess) e4 = cudaMemsetAsync(s->d_sfacc, 0, nf, cs);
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
    Q.pu_f = Q.st_q + s->st_len;                      // 0.8.8 (S2): after st_q / st_sum / st_lq
    Q.pu_g = Q.pu_f + npu;
    Q.match_K = Q.n_match > 0 ? D + nd - (s->p.n_ok > 0 ? 10 * kOkBlocks : 0) - (Q.any_lse ? nc : 0) - np : nullptr;   // 0.8.33
    Q.pair_shift = Q.any_lse ? D + nd - (s->p.n_ok > 0 ? 10 * kOkBlocks : 0) - nc : nullptr;   // 0.8.32
    s->p.pair_shift = Q.pair_shift;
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
    std::vector<double> tbfit, tbseq, tbx;                                  // 0.8.21 device fit of a 2D table
    std::vector<double> tbsrc, oscale, oeps, ocut2, ovac, ocap, ox, odx, on; // 0.8.22 OPES table from kernels
    std::vector<double> lrcv, lrper, lrscale, lrrank, lrcl, lrbasis, lrkp, lreps;   // 0.8.23 lowrank_opes
    std::vector<double> lrdz;                                                        // 0.8.24 subspace mode
    std::vector<double> okcv, okcap, okdz, okper, oksplit;                                           // 0.8.25 kernel-sum OPES
    const char* keys[] = {"cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                          "term_offset", "term_period", "term_kappa", "term_at", "spring_a", "spring_b",
                          "spring_kappa", "spring_period", "table_cv", "table_min", "table_max", "table_n",
                          "table_periodic", "table_lo", "table_hi", "pb_cv", "pb_n", "pb_min", "pb_max",
                          "pb_periodic", "pb_lo", "pb_hi", "pb_kbt", "table_fit", "table_seq", "table_x",
                          "table_src", "opes_scale", "opes_eps", "opes_cut2", "opes_vac", "opes_cap", "opes_x",
                          "opes_dx", "opes_n", "lr_cv", "lr_per", "lr_scale", "lr_rank", "lr_clusters", "lr_basis",
                          "lr_kp", "lr_eps", "lr_dz", "ok_cv", "ok_cap", "ok_dz", "ok_per", "ok_split"};
    std::vector<double>* lists[] = {&kind, &atoms, &pbc, &tcv, &tkind, &texp, &teps, &toff, &tper, &tk, &ta,
                                    &sa, &sb, &sk, &sper, &tbcv, &tbmin, &tbmax, &tbn, &tbper, &tblo, &tbhi,
                                    &pbcv, &pbn, &pbmin, &pbmax, &pbper, &pblo, &pbhi, &pbkbt, &tbfit, &tbseq, &tbx,
                                    &tbsrc, &oscale, &oeps, &ocut2, &ovac, &ocap, &ox, &odx, &on, &lrcv, &lrper,
                                    &lrscale, &lrrank, &lrcl, &lrbasis, &lrkp, &lreps, &lrdz, &okcv, &okcap, &okdz, &okper, &oksplit};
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
    const int n_lr = static_cast<int>(lrcv.size());   // 0.8.23
    if (n_lr > 0 && (n_tb > 0 || n_pb > 0)) return "lr_* (lowrank_opes) cannot be used together with table_* or pb_*";
    const int n_ok = static_cast<int>(okcv.size());   // 0.8.25
    if (n_ok > 0 && (n_tb > 0 || n_pb > 0 || n_lr > 0))
        return "ok_* (kernel-sum OPES) cannot be used together with table_*, pb_* or lr_*";
    if (n_t + n_s + n_tb + n_pb + n_lr + n_ok == 0)
        return "nothing to compute: no term, spring, table, PBMetaD family, lowrank or kernel-sum OPES";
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
    const int need[44] = {2, 3, 4, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 4, 4, 4,
                          2, 2, 2, 2, 1, 1, 1, 1, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3};     // 22-43: 0.8.32
    std::vector<double> cpar, cmate;                      // 0.8.32
    {
        std::string pr = optional_list(config, "cv_par", cpar);
        if (pr.empty()) pr = optional_list(config, "cv_mate", cmate);
        if (!pr.empty()) return pr;
        if (!cpar.empty() && static_cast<int>(cpar.size()) != 3 * n_cv) return "cv_par must hold 3 entries per CV or be absent";
        if (!cmate.empty() && static_cast<int>(cmate.size()) != n_cv) return "cv_mate must hold one entry per CV (-1 = none) or be absent";
    }
    for (int c = 0; c < n_cv; c++) {
        const int k = static_cast<int>(kind[c]);
        if (kind[c] != k || k < 0 || k > 43)
            return "cv_kind must be 0..43 (distance, angle, torsion, position x/y/z, xdiff, pair sum, secondary structure, "
                   "rmsd, hydration, combine, pathmsd, steinhardt, displacement x/y/z, axis projection proj/ext, vector angle, "
                   "plane distance signed/abs, scaled difference norm/x/y/z, point distance norm/x/y/z, plane angle, acute, "
                   "mate rows of 3 / 2 points, puckering of a 5-ring, of a 6-ring)";
        P.cv_kind[c] = k;
        for (int i = 0; i < 3; i++) {                     // 0.8.32
            P.cv_par[c][i] = cpar.empty() ? 0.0 : cpar[3 * c + i];
            if (!std::isfinite(P.cv_par[c][i])) return "CV " + std::to_string(c) + ": cv_par must be finite";
        }
        if (k >= 22 && k <= 29 && cpar.empty()) return "CV " + std::to_string(c) + ": kinds 22-29 need cv_par";
        P.cv_mate[c] = -1;
        if (k >= 30) {
            const double mv = cmate.empty() ? -1.0 : cmate[c];
            const int m = static_cast<int>(mv), km = mv == m && m >= 0 && m < n_cv ? static_cast<int>(kind[m]) : -1;
            const bool mate = k == 32 || k == 33;
            const int main_kind = mate ? km : k, mate_kind = mate ? k : km;
            if (km < 0 || cmate[m] != c || !(main_kind >= 30 && main_kind != 32 && main_kind != 33) ||
                mate_kind != (main_kind >= 34 && main_kind <= 37 ? 33 : 32) || (pbc[c] != 0) != (pbc[m] != 0))
                return "CV " + std::to_string(c) + ": kinds 30-43 come in pairs of rows linked by cv_mate (32 / 33: the second row), with the same cv_pbc";
            P.cv_mate[c] = static_cast<signed char>(m);
            P.n_mate += mate ? 1 : 0;
        } else if (!cmate.empty() && cmate[c] != -1) return "CV " + std::to_string(c) + ": cv_mate must be -1 for this kind";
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
                if ((k > 5 && k < 14) || k > 32) return "CV " + std::to_string(c) + ": group points only for distance / angle / torsion / position and kinds 14-32";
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
    {                                                     // 0.8.16: per-point (CV, slot) lists for the force loop
        int n = 0;
        for (int k = 0; k < P.n_unique + P.n_grp; k++) {
            const int u = k < P.n_unique ? k : kMaxUnique + (k - P.n_unique);
            P.fa_off[k] = static_cast<short>(n);
            for (int c = 0; c < n_cv; c++)
                for (int a = 0; a < 4; a++)
                    if (P.cv_u[c][a] == u) P.fa_ca[n++] = static_cast<unsigned char>(4 * c + a);
        }
        P.fa_off[P.n_unique + P.n_grp] = static_cast<short>(n);
        P.n_tors = 0;
        for (int c = 0; c < n_cv; c++)
            if (P.cv_kind[c] == 2) P.tors_cv[P.n_tors++] = static_cast<unsigned char>(c);
    }
    const int G = static_cast<int>(s->global_names.size());
    for (int t = 0; t < n_t; t++) {
        const int c = static_cast<int>(tcv[t]), k = static_cast<int>(tkind[t]);
        if (tcv[t] != c || c < 0 || c >= n_cv) return "term " + std::to_string(t) + ": term_cv out of range";
        if (tkind[t] != k || k < 0 || k > 3) return "term " + std::to_string(t) + ": term_kind must be 0..3";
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
        std::vector<double> cfn;                            // 0.8.14: optional row functions (trig / CVPATH rows)
        {
            const std::string pf = optional_list(config, "comb_func", cfn);
            if (!pf.empty()) return pf;
        }
        if (!cfn.empty() && cfn.size() != ccv.size()) return "comb_func must hold one entry per COMBINE row";
        P.any_comb_func = 0;
        for (int r = 0; r < P.n_comb; r++) {
            const int fn = cfn.empty() ? 0 : static_cast<int>(cfn[r]);
            if (!cfn.empty() && (cfn[r] != fn || fn < 0 || fn > 3))
                return "COMBINE row " + std::to_string(r) + ": comb_func must be 0 (power), 1 (cos), 2 (sin) or 3 (CVPATH)";
            P.comb_func[r] = fn;
            if (fn != 0) P.any_comb_func = 1;
        }
        {                                                   // 0.8.14: CV-space path tables
            std::vector<double> lam, comp, nargs, nfr, args, coef, per, frames;
            const char* pk[] = {"cp_lambda", "cp_comp", "cp_nargs", "cp_nframes", "cp_args", "cp_coef", "cp_period",
                                "cp_frames"};
            std::vector<double>* pl[] = {&lam, &comp, &nargs, &nfr, &args, &coef, &per, &frames};
            for (int i = 0; i < 8; i++) {
                const std::string pr = optional_list(config, pk[i], *pl[i]);
                if (!pr.empty()) return pr;
            }
            const int n_cp = static_cast<int>(lam.size());
            if (n_cp > kMaxCvPaths) return "at most " + std::to_string(kMaxCvPaths) + " CV-space paths, got " + std::to_string(n_cp);
            if (comp.size() != lam.size() || nargs.size() != lam.size() || nfr.size() != lam.size())
                return "cp_lambda, cp_comp, cp_nargs and cp_nframes must hold one entry per CV-space path";
            P.n_cp = n_cp;
            size_t a0 = 0, f0 = 0;
            for (int q = 0; q < n_cp; q++) {
                const std::string where = "CV-space path " + std::to_string(q) + ": ";
                const int m = static_cast<int>(nargs[q]), K = static_cast<int>(nfr[q]);
                if (nargs[q] != m || m < 1 || m > kMaxCvPathArgs)
                    return where + "cp_nargs must be 1.." + std::to_string(kMaxCvPathArgs);
                if (nfr[q] != K || K < 2 || K > kMaxCvPathFrames)
                    return where + "cp_nframes must be 2.." + std::to_string(kMaxCvPathFrames);
                if (!(std::isfinite(lam[q]) && lam[q] > 0)) return where + "cp_lambda must be finite > 0";
                if (comp[q] != 0 && comp[q] != 1) return where + "cp_comp must be 0 (s) or 1 (z)";
                if (args.size() < a0 + m || coef.size() < a0 + m || per.size() < a0 + m || frames.size() < f0 + K * m)
                    return where + "cp_args / cp_coef / cp_period / cp_frames are too short";
                P.cp_m[q] = m;
                P.cp_k[q] = K;
                P.cp_f0[q] = static_cast<int>(f0);
                P.cp_comp[q] = static_cast<int>(comp[q]);
                P.cp_lambda[q] = lam[q];
                for (int j = 0; j < m; j++) {
                    const int a = static_cast<int>(args[a0 + j]);
                    if (args[a0 + j] != a || a < 0 || a >= n_cv) return where + "cp_args must index CVs of the module";
                    if (!std::isfinite(coef[a0 + j]) || !std::isfinite(per[a0 + j]) || per[a0 + j] < 0)
                        return where + "cp_coef must be finite and cp_period finite >= 0";
                    P.cp_arg[q][j] = a;
                    P.cp_c2[q][j] = coef[a0 + j] * coef[a0 + j];
                    P.cp_period[q][j] = per[a0 + j];
                }
                for (size_t k = f0; k < f0 + K * m; k++)
                    if (!std::isfinite(frames[k])) return where + "cp_frames must be finite";
                a0 += m;
                f0 += static_cast<size_t>(K) * m;
            }
            if (args.size() != a0 || coef.size() != a0 || per.size() != a0 || frames.size() != f0)
                return "cp_args / cp_coef / cp_period / cp_frames hold more entries than the paths use";
            s->cp_frames_host = frames;
        }
        std::vector<int> cp_row(P.n_cp, -1);
        for (int r = 0; r < P.n_comb; r++)
            if (P.comb_func[r] == 3) {
                const int q = static_cast<int>(cpow[r]);
                if (cpow[r] != q || q < 0 || q >= P.n_cp)
                    return "COMBINE row " + std::to_string(r) + ": a CVPATH row needs comb_pow = a CV-space path index";
                if (cp_row[q] >= 0) return "CV-space path " + std::to_string(q) + " is used by two COMBINE rows";
                cp_row[q] = r;
            }
        for (int q = 0; q < P.n_cp; q++)
            if (cp_row[q] < 0) return "CV-space path " + std::to_string(q) + " has no COMBINE row (comb_func 3)";
        std::vector<int> rows_of(n_cv, 0), first_row(n_cv, -1), last_row(n_cv, -1), depth(n_cv, 0);
        for (int r = 0; r < P.n_comb; r++) {                // pre-pass: where each combine's rows are
            const int c = static_cast<int>(ccv[r]);
            if (ccv[r] == c && c >= 0 && c < n_cv) {
                if (first_row[c] < 0) first_row[c] = r;
                last_row[c] = r;
            }
        }
        for (int r = 0; r < P.n_comb; r++) {
            const int c = static_cast<int>(ccv[r]), a = static_cast<int>(carg[r]);
            const std::string where = "COMBINE row " + std::to_string(r) + ": ";
            if (ccv[r] != c || c < 0 || c >= n_cv || P.cv_kind[c] != 11) return where + "comb_cv must index a CV of kind 11";
            if (carg[r] != a || a < 0 || a >= n_cv) return where + "comb_arg must index a CV of the module";
            if (P.cv_kind[a] == 11) {                       // 0.8.8: nested combine (docs/design_cvgraph.md S6)
                if (a == c) return where + "a COMBINE cannot use itself as an argument";
                if (first_row[a] < 0 || last_row[a] >= first_row[c])
                    return where + "comb_arg " + std::to_string(a) + " is a COMBINE whose rows must all come before the "
                           "rows of CV " + std::to_string(c) + " (rows in topological order)";
                depth[c] = std::max(depth[c], depth[a] + 1);
            }
            if (P.comb_func[r] == 3) {                     // 0.8.14: every argument of the path, as comb_arg above
                const int q = static_cast<int>(cpow[r]);
                if (P.cp_m[q] > 0 && P.cp_arg[q][0] != a) return where + "comb_arg of a CVPATH row must be its first argument";
                for (int j = 0; j < P.cp_m[q]; j++) {
                    const int b = P.cp_arg[q][j];
                    if (P.cv_kind[b] != 11) continue;
                    if (b == c) return where + "a COMBINE cannot use itself as an argument";
                    if (first_row[b] < 0 || last_row[b] >= first_row[c])
                        return where + "cp_args " + std::to_string(b) + " is a COMBINE whose rows must all come before "
                               "the rows of CV " + std::to_string(c) + " (rows in topological order)";
                    depth[c] = std::max(depth[c], depth[b] + 1);
                }
            }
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
        for (int c = 0; c < n_cv; c++) {
            if (P.cv_kind[c] == 11 && rows_of[c] == 0) return "CV " + std::to_string(c) + " (kind 11) has no comb_* row";
            if (rows_of[c] > 0 && last_row[c] - first_row[c] + 1 != rows_of[c])
                return "the comb_* rows of CV " + std::to_string(c) + " must be contiguous";
        }
        P.n_comb_layers = 0;                                // 0.8.8: a row's layer = its combine's depth
        for (int r = 0; r < P.n_comb; r++) {
            P.comb_layer[r] = depth[P.comb_cv[r]];
            P.n_comb_layers = std::max(P.n_comb_layers, P.comb_layer[r] + 1);
        }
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
    if (!tbfit.empty() || !tbseq.empty() || !tbx.empty()) {   // 0.8.21 (docs/design_gpu_spline.md)
        if (tbfit.size() != 1 || (tbfit[0] != 0 && tbfit[0] != 1)) return "table_fit must hold one flag (0 or 1)";
        if (tbfit[0] == 1) {
            if (n_tb != 2) return "table_fit 1 needs a 2D table (table_cv with two axes)";
            if (P.table_periodic) return "table_fit 1 needs a non-periodic table (periodic 2D tables are fitted on the host)";
            const int nx = P.table_n[0], ny = P.table_n[1];
            if (tbseq.size() != 1 || tbseq[0] != static_cast<int>(tbseq[0]) || tbseq[0] < 0 ||
                tbseq[0] >= static_cast<double>(s->global_names.size()))
                return "table_fit 1 needs table_seq: one index into \"globals\" (the table's version)";
            if (static_cast<int>(tbx.size()) != nx + ny) return "table_fit 1 needs table_x: the nodes of both axes (nx + ny)";
            std::vector<double> X(tbx.begin(), tbx.begin() + nx), Y(tbx.begin() + nx, tbx.end());
            const std::vector<double>* ax[2] = {&X, &Y};
            for (int a = 0; a < 2; a++) {
                const std::vector<double>& v = *ax[a];
                if (v.front() != P.table_min[a] || v.back() != P.table_max[a])
                    return "table axis " + std::to_string(a) + ": table_x must start at table_min and end at table_max";
                for (size_t k = 1; k < v.size(); k++)
                    if (!(v[k] > v[k - 1])) return "table axis " + std::to_string(a) + ": table_x must increase";
            }
            s->table_fit = 1;
            s->table_seq_slot = static_cast<int>(tbseq[0]);
            s->table_len = static_cast<size_t>(nx) * ny;
            s->fit.prepare(X, Y);
        } else if (!tbseq.empty() || !tbx.empty()) {
            return "table_seq / table_x are only used with table_fit 1";
        }
    }
    if (!tbsrc.empty()) {                                     // 0.8.22 (docs/design_opes_gpu_table.md)
        if (tbsrc.size() != 1 || (tbsrc[0] != 0 && tbsrc[0] != 1)) return "table_src must hold one flag (0 or 1)";
        if (tbsrc[0] == 1) {
            if (s->table_fit != 1) return "table_src 1 needs table_fit 1 (a 2D non-periodic table fitted on the device)";
            for (auto* l : {&oscale, &oeps, &ocut2, &ovac, &ocap, &on})
                if (l->size() != 1) return "table_src 1 needs one value each of opes_scale, opes_eps, opes_cut2, opes_vac, "
                                           "opes_cap, opes_n";
            const int nx = P.table_n[0], ny = P.table_n[1];
            if (static_cast<int>(ox.size()) != nx + ny) return "table_src 1 needs opes_x: the Sidecar grid nodes of both axes";
            if (odx.size() != 2 || !(odx[0] > 0) || !(odx[1] > 0)) return "table_src 1 needs opes_dx: two grid spacings > 0";
            const int cap = static_cast<int>(ocap[0]), ns = static_cast<int>(on[0]);
            if (ocap[0] != cap || cap < 1) return "opes_cap must be an integer >= 1";
            if (on[0] != ns || ns < 0 || ns >= static_cast<double>(s->global_names.size()))
                return "opes_n must index \"globals\" (the kernel count)";
            if (!(ocut2[0] > 0) || !(oscale[0] == oscale[0]) || !(oeps[0] > 0)) return "bad OPES constants";
            s->table_src = 1;
            s->opes_n_slot = ns;
            OpesTableParams& q = s->opes.q;
            q.nx = nx;
            q.ny = ny;
            q.cap = cap;
            q.n = -1;
            q.scale = oscale[0];
            q.eps = oeps[0];
            q.cut2 = ocut2[0];
            q.vac = ovac[0];
            q.dx[0] = odx[0];
            q.dx[1] = odx[1];
            q.xmin[0] = ox[0];
            q.xmin[1] = ox[nx];
            s->opes.x = ox;
            s->table_len = 3 + 5 * static_cast<size_t>(cap);
        }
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
    P.n_lr = n_lr;                                        // 0.8.23: lowrank_opes density
    if (n_lr > 0) {
        if (n_lr > kMaxCV) return "lr_cv: at most " + std::to_string(kMaxCV) + " CVs";
        if (static_cast<int>(lrper.size()) != n_lr || static_cast<int>(lrscale.size()) != n_lr)
            return "lr_per and lr_scale must hold one entry per lr_cv";
        if (lrrank.size() != 1 || lrcl.size() != 1 || lrbasis.size() != 4 || lrkp.size() != 1 || lreps.size() != 1)
            return "lr_rank, lr_clusters, lr_kp, lr_eps need one value each, lr_basis four (NB, lo, hi, h)";
        const int R = static_cast<int>(lrrank[0]), K = static_cast<int>(lrcl[0]), NB = static_cast<int>(lrbasis[0]);
        if (lrrank[0] != R || lrcl[0] != K || R < 1 || K < 1 || R % K != 0) return "lr_rank must be a multiple of lr_clusters";
        if (lrbasis[0] != NB || NB < 2 || !(lrbasis[2] > lrbasis[1]) || !(lrbasis[3] > 0))
            return "lr_basis: NB >= 2, hi > lo, h > 0";
        int dn = 0, np_ = 0;
        for (int j = 0; j < n_lr; j++) {
            const int c = static_cast<int>(lrcv[j]);
            if (lrcv[j] != c || c < 0 || c >= n_cv) return "lr_cv out of range";
            P.lr_cv[j] = c;
            P.lr_scale[j] = lrscale[j];
            if (lrper[j] != 0) {
                np_++;
            } else {
                if (!(lrscale[j] > 0)) return "lr_scale must be > 0 for non-periodic CVs";
                P.lr_ni[dn++] = j;
            }
        }
        // factors: without lr_dz one per CV in CV order (angle -> wrapped angle, non-periodic -> its column of Q_k,
        // dz = dn: 0.8.23); with lr_dz (0.8.24, subspace mode) dz projections of the non-periodic CVs, no angles
        int nf = 0, dz = dn;
        if (lrdz.empty()) {
            int col = 0;
            for (int j = 0; j < n_lr; j++) {
                P.lr_fcv[nf] = j;
                P.lr_jj[nf++] = lrper[j] != 0 ? -1 : col++;
            }
        } else {
            dz = static_cast<int>(lrdz[0]);
            if (lrdz.size() != 1 || lrdz[0] != dz || dz < 1 || dz > dn) return "lr_dz: one integer in 1 .. non-periodic CVs";
            if (np_ > 0) return "lr_dz (subspace mode) needs non-periodic CVs only";
            for (int f = 0; f < dz; f++) {
                P.lr_fcv[nf] = -1;
                P.lr_jj[nf++] = f;
            }
        }
        for (int j = 0; j < n_lr; j++) {
            P.lr_cvii[j] = -1;
            P.lr_cvf[j] = -1;
        }
        for (int ii = 0; ii < dn; ii++) P.lr_cvii[P.lr_ni[ii]] = ii;
        for (int f = 0; f < nf; f++)
            if (P.lr_jj[f] < 0) P.lr_cvf[P.lr_fcv[f]] = f;
        if (R * nf > kMaxLR || R > kMaxLRRank)
            return "lowrank: rank <= " + std::to_string(kMaxLRRank) + " and rank x factors <= " + std::to_string(kMaxLR);
        P.lr_nf = nf;
        P.lr_dz = dz;
        P.lr_R = R;
        P.lr_K = K;
        P.lr_dn = dn;
        P.lr_nb = NB;
        P.lr_lo = lrbasis[1];
        P.lr_dc = (lrbasis[2] - lrbasis[1]) / (NB - 1);
        P.lr_h = lrbasis[3];
        P.lr_kp = lrkp[0];
        P.lr_eps = lreps[0];
        s->table_len = 2 + static_cast<size_t>(R) + static_cast<size_t>(K) * dn * (1 + dz) +
                       static_cast<size_t>(R) * nf * NB;
    }
    P.n_ok = n_ok;                                        // 0.8.25: kernel-sum OPES
    if (n_ok > 0) {
        int d = n_ok;
        P.ok_proj = 0;
        if (!okdz.empty()) {                              // y = A r + b from the table
            d = static_cast<int>(okdz[0]);
            if (okdz.size() != 1 || okdz[0] != d || d < 1 || d > 8) return "ok_dz: one integer in 1 .. 8";   // 0.8.26
            P.ok_proj = 1;
        } else if (n_ok > 8) {
            return "ok_cv: 1-8 CVs without ok_dz, got " + std::to_string(n_ok);
        }
        if (n_ok > kMaxCV) return "ok_cv: at most " + std::to_string(kMaxCV) + " CVs";
        P.ok_d = d;
        if (!okper.empty() && (P.ok_proj || static_cast<int>(okper.size()) != d))
            return "ok_per: one flag per kernel dimension, not together with ok_dz";
        for (int j = 0; j < 8; j++) P.ok_per[j] = j < static_cast<int>(okper.size()) && okper[j] != 0.0 ? 1 : 0;
        P.ok_anyper = 0;
        for (int j = 0; j < 8; j++) P.ok_anyper |= P.ok_per[j];
        for (int j = 0; j < n_ok; j++) {
            const int c = static_cast<int>(okcv[j]);
            if (okcv[j] != c || c < 0 || c >= n_cv) return "ok_cv out of range";
            P.ok_cv[j] = c;
        }
        const int cap = okcap.size() == 1 ? static_cast<int>(okcap[0]) : 0;
        if (okcap.size() != 1 || okcap[0] != cap || cap < 1 || cap > (1 << 22))
            return "ok_cap: one integer in 1 .. 4194304 (kernel capacity)";
        P.ok_cap = cap;
        P.ok_split = oksplit.empty() ? kOkSplit : static_cast<int>(oksplit[0]);
        P.ok_pass = 0;
        P.ok_part = nullptr;
        s->table_len = 4 + (P.ok_proj ? static_cast<size_t>(d) * n_ok + d : 0) + static_cast<size_t>(cap) * (2 * d + 1);
    } else if (!okcap.empty() || !okdz.empty() || !okper.empty() || !oksplit.empty()) {
        return "ok_cap / ok_dz / ok_per / ok_split without ok_cv";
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
    s->describe_json = "{\"name\":\"ost_geom_bias\",\"version\":\"0.8.35\",\"variant\":\"native_cuda\",\"abi\":\"0.1\","
                       "\"n_atoms\":" + std::to_string(s->n_atoms) + ",\"n_cv\":" + std::to_string(s->p.n_cv) +
                       ",\"n_terms\":" + std::to_string(s->p.n_terms) + ",\"n_globals\":" +
                       std::to_string(s->global_names.size()) + ",\"pbc\":" + (s->any_pbc ? "true" : "false") + ",\"n_springs\":" +
                       std::to_string(s->p.n_springs) + ",\"table_dim\":" + std::to_string(s->p.table_dim) +
                       ",\"n_pb\":" + std::to_string(s->p.n_pb) + ",\"n_lr\":" + std::to_string(s->p.n_lr) + ",\"n_ok\":" + std::to_string(s->p.n_ok) + ",\"table_fit\":" + std::to_string(s->table_fit) + ",\"table_src\":" + std::to_string(s->table_src) + ",\"table_len\":" + std::to_string(s->table_len) + ",\"n_pair_cv\":" +
                       std::to_string(s->q.n_pcv) + ",\"n_pairs\":" + std::to_string(s->q.n_pairs) + ",\"n_unique_pairs\":" + std::to_string(s->q.n_pu) + ",\"n_rmsd\":" +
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
              (s->table_fit ? " doubles (the table's node values, table_fit 1)" : " doubles (the table's spline coefficients)");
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
        if (s->q.n_pcv > 0 || s->q.n_path > 0 || s->q.n_st > 0 || (s->p.n_ok > 0 && s->p.ok_cap > s->p.ok_split)) dev = ensure_device(s, cs);
        if (dev.empty() && s->gq.n_grp > 0) dev = ensure_groups(s, cs);
        if (dev.empty() && s->p.n_cp > 0 && !s->d_cpf) {   // 0.8.14: CV-space path frames, once
            const size_t nb = s->cp_frames_host.size() * sizeof(double);
            cudaError_t e = cudaMalloc(&s->d_cpf, nb);
            if (e == cudaSuccess) e = cudaMemcpyAsync(s->d_cpf, s->cp_frames_host.data(), nb, cudaMemcpyHostToDevice, cs);
            if (e != cudaSuccess) {
                if (s->d_cpf) cudaFree(s->d_cpf);
                s->d_cpf = nullptr;
                dev = std::string("CUDA allocation / upload of the CV-space path frames: ") + cudaGetErrorString(e);
            }
        }
        P.cp_frames = static_cast<const double*>(s->d_cpf);
        if (!dev.empty()) {
            s->last_error = dev;
            status = MOLINK_ERR_DEVICE;
        } else {
            P.pair_s = s->p.pair_s;
            P.pair_shift = s->p.pair_shift;                // 0.8.32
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
            // 0.8.18: the force buffer is cleared on cs right after the fork (below), not before it: the branches do not
            // touch it and nothing before geomBiasKernel writes it, and a clear in front delayed the fork (5090 C5 async:
            // 1-27 us under contention). v7 put it after the branch launches, which placed it right before pairReduce,
            // on the critical path (C5 async: 143 -> 151 us). Same stream order for every writer of frc: same results.
            cudaError_t err = cudaSuccess, frc_err = cudaSuccess;
            bool frc_cleared = false;
            cudaError_t csr_err = cudaSuccess;            // 0.8.9: allocation of the Steinhardt CSR rows
            if (err == cudaSuccess && (Q.n_pcv > 0 || Q.n_path > 0 || Q.n_st > 0)) {
                // 0.8.17: branch b runs on br[b] when it has work, forked from cs; join events recorded at its end
                const bool use[3] = {Q.n_msd > 0, Q.n_hyd > 0, Q.n_st > 0};
                cudaStream_t sb[3] = {cs, cs, cs};
                if (use[0] || use[1] || use[2]) {
                    if (!s->ev_fork) {                         // once per module (lazily: the Context's device is current)
                        err = cudaEventCreateWithFlags(&s->ev_fork, cudaEventDisableTiming);
                        // 0.8.18: branch streams at the device's greatest priority, so that their blocks are scheduled
                        // ahead of OpenMM's nonbonded / PME when they overlap (MOLINK async execution, PTP1B C5
                        // timeline: the MOLINK chain is the critical path there). Scheduling only: same results.
                        int prio_lo = 0, prio_hi = 0;
                        if (cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) != cudaSuccess) {
                            prio_hi = 0;
                            (void) cudaGetLastError();
                        }
                        for (int b = 0; b < 3 && err == cudaSuccess; b++) {
                            err = cudaStreamCreateWithPriority(&s->br[b], cudaStreamNonBlocking, prio_hi);
                            if (err == cudaSuccess) err = cudaEventCreateWithFlags(&s->ev_br[b], cudaEventDisableTiming);
                        }
                    }
                    if (err == cudaSuccess) err = cudaEventRecord(s->ev_fork, cs);
                    for (int b = 0; b < 3 && err == cudaSuccess; b++)
                        if (use[b]) {
                            err = cudaStreamWaitEvent(s->br[b], s->ev_fork, 0);
                            sb[b] = s->br[b];
                        }
                }
                if (err == cudaSuccess) {                      // 0.8.18 (see above): after the fork, before pair / ss
                    frc_err = cudaMemsetAsync(s->forces.ptr, 0, s->forces.nbytes, cs);
                    frc_cleared = true;
                }
                if (err == cudaSuccess) {
                if (Q.pair_share && Q.n_pu > 0) pairSharedKernel<<<(Q.n_pu + 255) / 256, 256, 0, cs>>>(pos, Q);   // 0.8.8
                if (Q.any_lse) {                           // 0.8.32: min_distance: the largest exponents first
                    pairShiftKernel<<<Q.n_pairs / kReduceThreads, kReduceThreads, 0, cs>>>(pos, Q);
                    pairShiftReduceKernel<<<Q.n_pcv, kReduceThreads, 0, cs>>>(Q);
                }
                if (Q.n_match > 0) cudaMemsetAsync(Q.match_buf, 0, s->match_len * sizeof(int), cs);   // 0.8.34
                if (Q.n_pairs > 0) pairValueKernel<<<Q.n_pairs / kReduceThreads, kReduceThreads, 0, cs>>>(pos, Q);
                if (Q.n_seg > 0 && Q.ss_any_drmsd) ssKernel<<<Q.n_seg, 128, 0, cs>>>(pos, Q);
                if (Q.n_seg > 0 && Q.ss_any_rmsd) ssRmsdKernel<<<Q.n_seg, 32, 0, cs>>>(pos, Q);   // 0.8.1
                if (Q.n_msd > 0) msdKernel<<<Q.n_msd, kMsdThreads, 0, sb[0]>>>(pos, Q);
                if (Q.n_hyd > 0 && s->n_list_cv > 0) {     // 0.7.0: masks from the neighbor lists
                    cudaMemsetAsync(Q.hyd_mask, 0, static_cast<size_t>(Q.hyd_wtot) * kHydMaxTiles * sizeof(unsigned), sb[1]);
                    const int grid = static_cast<int>(std::min<long long>((Q.nb_capacity + 255) / 256, 65535));
                    for (int k = 0; k < Q.n_hyd; k++)
                        if (Q.hyd_list[k] >= 0) hydMaskKernel<<<grid > 0 ? grid : 1, 256, 0, sb[1]>>>(Q, k);
                }
                if (Q.n_hyd > 0) {
                    cudaMemsetAsync(Q.hyd_hot, 0, static_cast<size_t>(Q.n_atoms) * sizeof(int), sb[1]);      // 0.8.28
                    if (Q.n_hyd_blk_s > 0) hydKernel<1><<<Q.n_hyd_blk_s, 32 * kHydWarps, 0, sb[1]>>>(pos, Q, Q.hyd_blk_s);
                    if (Q.n_hyd_blk_l > 0) hydKernel<kHydMaxTiles><<<Q.n_hyd_blk_l, 32 * kHydWarps, 0, sb[1]>>>(pos, Q, Q.hyd_blk_l);
                    hydSoluteKernel<<<(Q.hyd_ltot + 3) / 4, 128, 0, sb[1]>>>(Q);   // 4 warps = 4 solute atoms per block
                }
                const cudaStream_t cs_main = cs;               // 0.8.17: the Steinhardt chain below runs on sb[2]
                {
                const cudaStream_t cs = sb[2];
                if (Q.n_st > 0 && s->n_st_list > 0) {          // 0.8.9: per-centre CSR (q~) + 0.8.5 LOCAL masks
                    const long long need = 2 * Q.nb_capacity;  // each listed pair: at most two (centre, row) entries
                    if (need > s->scrow_cap) {                 // grows with the neighbor buffer (rare)
                        if (s->d_scrow) cudaFree(s->d_scrow);
                        if (s->d_sstage) cudaFree(s->d_sstage);
                        s->d_scrow = s->d_sstage = nullptr;
                        s->scrow_cap = 0;
                        const size_t nn = static_cast<size_t>(need > 0 ? need : 1);
                        err = cudaMalloc(&s->d_scrow, nn * sizeof(int));
                        if (err == cudaSuccess) err = cudaMalloc(&s->d_sstage, nn * sizeof(int2));   // 0.8.13
                        if (err == cudaSuccess) s->scrow_cap = need;
                    }
                    csr_err = err;                             // sticky: the kernels below see capacity 0 and add nothing
                    Q.st_crow = static_cast<int*>(s->d_scrow);
                    Q.st_stage = static_cast<int2*>(s->d_sstage);
                    Q.st_crow_cap = s->scrow_cap;
                    if (s->st_mask_words > 0)
                        cudaMemsetAsync(Q.st_mask, 0, static_cast<size_t>(s->st_mask_words) * sizeof(unsigned), cs);
                    cudaMemsetAsync(Q.st_coff, 0, (2 * static_cast<size_t>(Q.st_ctot) + 2) * sizeof(int), cs);   // + cursors, counter
                    const int grid = static_cast<int>(std::min<long long>((Q.nb_capacity + 255) / 256, 65535));
                    for (int k = 0; k < Q.n_st; k++)
                        if (Q.st_list[k] >= 0) stCsrCountKernel<<<grid > 0 ? grid : 1, 256, 0, cs>>>(pos, Q, k);
                    stCsrScanKernel<<<1, 1024, 0, cs>>>(Q.st_coff, Q.st_ctot + 1);
                    stCsrFillKernel<<<1024, 256, 0, cs>>>(Q);   // 0.8.13: the staged entries only (grid-stride; their count is on the device)
                    for (int k = 0; k < Q.n_st; k++)
                        if (Q.st_list[k] >= 0 && Q.st_llist[k] >= 0) stLMaskKernel<<<grid > 0 ? grid : 1, 256, 0, cs>>>(Q, k);   // 0.8.5
                    stCsrSortKernel<<<(Q.st_ctot + kCsrWarps - 1) / kCsrWarps, 32 * kCsrWarps, 0, cs>>>(Q);
                }
                if (Q.n_st > 0) {                              // 0.8.3 v5: kStCPW centres per warp
                    stCentreKernel<<<(Q.st_ctot + kStWarps * kStCPW - 1) / (kStWarps * kStCPW), 32 * kStWarps, 0, cs>>>(pos, Q);
                    if (Q.n_st_local > 0)                  // 0.8.4: A_i, B_i of the LOCAL_Q centres
                        stLocalKernel<<<(Q.st_ctot + kStWarps - 1) / kStWarps, 32 * kStWarps, 0, cs>>>(pos, Q);
                    stSumKernel<<<Q.n_st, 256, 0, cs>>>(Q);
                }
                }
                // 0.8.17: joins. pairReduce reads the partials of pair / ss (cs), msd and hydration; path the msd ones;
                // geomBias (below) the Steinhardt values
                for (int b = 0; b < 3; b++)
                    if (use[b] && sb[b] != cs_main) cudaEventRecord(s->ev_br[b], sb[b]);
                for (int b = 0; b < 2; b++)
                    if (use[b] && sb[b] != cs_main) cudaStreamWaitEvent(cs_main, s->ev_br[b], 0);
                if (Q.n_pcv > 0) pairReduceKernel<<<Q.n_pcv, kReduceThreads, 0, cs_main>>>(Q);
                if (Q.n_match > 0) matchKernel<<<Q.n_match, kMatchThreads, 0, cs_main>>>(Q);   // 0.8.33
                if (Q.n_path > 0) pathKernel<<<Q.n_path, 32, 0, cs_main>>>(Q);   // 0.8.0
                if (use[2] && sb[2] != cs_main) cudaStreamWaitEvent(cs_main, s->ev_br[2], 0);
                err = cudaGetLastError();
                if (err == cudaSuccess) err = csr_err;
                if (err == cudaSuccess) err = frc_err;
                }
            }
            if (err == cudaSuccess && !frc_cleared) err = cudaMemsetAsync(s->forces.ptr, 0, s->forces.nbytes, cs);
            if (err == cudaSuccess && G.n_grp > 0) {
                groupKernel<<<G.n_grp, kReduceThreads, 0, cs>>>(pos, G);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && s->table_fit) {     // 0.8.21: refit the 2D table on cs if its version changed
                const double seq = gl[s->table_seq_slot];
                if (!s->fit_valid || seq != s->fit_seq) {
                    err = s->fit.ensure(cs);
                    const double* v = static_cast<const double*>(s->tables.ptr);
                    if (err == cudaSuccess && s->table_src == 1) {   // 0.8.22: node values from the OPES kernels
                        const double nk = gl[s->opes_n_slot];
                        if (!(nk >= -1 && nk <= s->opes.q.cap)) {
                            err = cudaErrorInvalidValue;
                            s->last_error = "OPES kernel count " + std::to_string(nk) + " outside [-1, opes_cap]";
                        }
                        if (err == cudaSuccess) err = s->opes.ensure(cs);
                        if (err == cudaSuccess) err = s->opes.compute(v, static_cast<int>(nk), cs);
                        v = s->opes.q.nodes;
                    }
                    if (err == cudaSuccess) err = s->fit.fit(v, cs);
                    if (err == cudaSuccess) {
                        s->fit_valid = true;
                        s->fit_seq = seq;
                    }
                }
                P.table = s->fit.coefficients();
            }
            if (err == cudaSuccess && P.n_ok > 0 && P.ok_cap > P.ok_split) {   // 0.8.31: returns at once if few kernels are in use
                P.ok_part = s->ok_part;
                P.ok_pass = 1;
                geomBiasKernel<<<kOkBlocks, kGeomThreads, 0, cs>>>(pos, P, frc, static_cast<double*>(s->energy.ptr), static_cast<double*>(s->cv.ptr));
                P.ok_pass = 0;
                err = cudaGetLastError();
            }
            if (err == cudaSuccess) {
                geomBiasKernel<<<1, kGeomThreads, 0, cs>>>(pos, P, frc, static_cast<double*>(s->energy.ptr), static_cast<double*>(s->cv.ptr));
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_st > 0) {        // 0.8.2: Steinhardt forces (after geomBiasKernel's dE/dQ)
                stForceKernel<<<(Q.st_ctot + kStWarps * kStFPW - 1) / (kStWarps * kStFPW), 32 * kStWarps, 0, cs>>>(pos, Q);   // 0.8.5: per centre
                stApplyKernel<<<(Q.st_nrows + 255) / 256, 256, 0, cs>>>(Q, frc);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_fent > 0) {      // 0.8.0: dE/dd of the path frames
                pathGradKernel<<<(Q.n_fent + 127) / 128, 128, 0, cs>>>(Q);
                err = cudaGetLastError();
            }
            if (err == cudaSuccess && Q.n_rows > 0) {
                if (Q.n_row1 > 0) pairForceRow1Kernel<<<(Q.n_row1 + 127) / 128, 128, 0, cs>>>(Q, frc);   // 0.8.17
                if (Q.n_rowM > 0) pairForceKernel<<<(Q.n_rowM + 3) / 4, 128, 0, cs>>>(Q, frc);   // 4 warps = 4 rows per block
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

// 0.8.22, tests only (docs/design_opes_gpu_table.md): the OPES node table of n kernels (rows of 5) on the default
// stream, copied back (nx * ny, axis 0 fastest). Returns 0; -1 bad arguments; -4 CUDA error.
int ost_opes_table_gpu(int nx, int ny, const double* x, const double* dx, const double* kernels, int n, double zed,
                       double kdenorm, double scale, double eps, double cut2, double vac, double* out) {
    if (nx < 2 || ny < 2 || n < -1 || !x || !dx || !out || (n > 0 && !kernels)) return -1;
    OpesTableHost h;
    OpesTableParams& q = h.q;
    q.nx = nx; q.ny = ny; q.cap = n > 0 ? n : 1;
    q.scale = scale; q.eps = eps; q.cut2 = cut2; q.vac = vac;
    q.dx[0] = dx[0]; q.dx[1] = dx[1]; q.xmin[0] = x[0]; q.xmin[1] = x[nx];
    h.x.assign(x, x + nx + ny);
    std::vector<double> tab(3 + 5 * static_cast<size_t>(q.cap), 0.0);
    tab[0] = n; tab[1] = zed; tab[2] = kdenorm;
    if (n > 0) std::memcpy(tab.data() + 3, kernels, 5 * static_cast<size_t>(n) * sizeof(double));
    double* dt = nullptr;
    cudaError_t e = cudaMalloc(&dt, tab.size() * sizeof(double));
    if (e == cudaSuccess) e = cudaMemcpy(dt, tab.data(), tab.size() * sizeof(double), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = h.ensure(0);
    if (e == cudaSuccess) e = h.compute(dt, n, 0);
    if (e == cudaSuccess) e = cudaMemcpy(out, h.q.nodes, static_cast<size_t>(nx) * ny * sizeof(double), cudaMemcpyDeviceToHost);
    if (dt) cudaFree(dt);
    h.release();
    return e == cudaSuccess ? 0 : -4;
}

// 0.8.21, tests only (docs/design_gpu_spline.md V1): the device fit of a non-periodic 2D table on the default stream,
// coefficients copied back (layout of ost_spline2d_mt). Returns 0; -1 bad arguments; -3 periodic (not fitted on the
// device); -4 CUDA error.
int ost_spline2d_gpu(int nx, int ny, const double* x, const double* y, const double* values, int periodic, double* c_out) {
    if (nx < 3 || ny < 3 || !x || !y || !values || !c_out) return -1;
    if (periodic) return -3;
    SplineFitHost f;
    f.prepare(std::vector<double>(x, x + nx), std::vector<double>(y, y + ny));
    double* dv = nullptr;
    const size_t nn = static_cast<size_t>(nx) * ny, nc = 16 * static_cast<size_t>(nx - 1) * (ny - 1);
    cudaError_t e = cudaMalloc(&dv, nn * sizeof(double));
    if (e == cudaSuccess) e = cudaMemcpy(dv, values, nn * sizeof(double), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = f.ensure(0);
    if (e == cudaSuccess) e = f.fit(dv, 0);
    if (e == cudaSuccess) e = cudaMemcpy(c_out, f.coefficients(), nc * sizeof(double), cudaMemcpyDeviceToHost);
    if (dv) cudaFree(dv);
    f.release();
    return e == cudaSuccess ? 0 : -4;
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
