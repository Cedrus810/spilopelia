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
};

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
    double ss_r0[kMaxCV], ss_d0[kMaxCV], ss_cut2[kMaxCV];
    // RMSD CVs (kind 9, 0.4.0): partials start at pair_val[msd_part0], gradient slots at msd_slot0 (one per atom)
    int n_msd, msd_part0, msd_slot0;
    const int* msd_cv;                // device, n_msd: module CV index of RMSD CV k
    const int* msd_first;             // device, n_msd + 1: atoms of RMSD CV k = msd_atoms[first[k] .. first[k+1])
    const int* msd_atoms;             // device: system indices, chaining order
    const double* msd_ref;            // device: 3 per atom, centred with the align weights (nm)
    const double* msd_wa;             // device: normalised align weights
    const double* msd_wd;             // device: normalised displace weights
    double* msd_X;                    // device scratch: 3 per atom (the atoms made whole)
    int msd_opt[kMaxCV], msd_sq[kMaxCV], msd_whole[kMaxCV], msd_rot[kMaxCV];   // msd_rot: OPTIMAL and w' != w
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
    if (t == 0) {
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
        coef = zero ? 1.0 : 0.0;          // flag until the reduction is done
    }
    __syncthreads();
    if (coef != 0.0) {                    // beyond the strands cutoff: value and gradient are exactly 0 (PLUMED skips
        if (t == 0) q.pair_val[q.seg_part0 + g] = 0.0;   // these segments too); the whole block leaves together
        if (t < 30) {
            const size_t slot = static_cast<size_t>(q.seg_slot0) + 30 * static_cast<size_t>(g) + t;
            for (int k = 0; k < 3; k++) q.pair_grad[3 * slot + k] = 0.0;
        }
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
        const double qq = (D - q.ss_d0[c]) / q.ss_r0[c], x1 = qq - 1.0;
        const double n = q.ss_nn[c], m = q.ss_mm[c];
        double sw, dsdq;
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

// One block per RMSD CV (kind 9, contract §1.2; see the 0.4.0 header). Writes s into pair_val[msd_part0 + k] and ds/dx
// of its atoms into gradient slots msd_slot0 + first[k] + i.
__global__ void msdKernel(const float* __restrict__ pos, const PairParams q) {
    __shared__ double red[kMsdRed][kMsdThreads];
    __shared__ double carry[3], cen[3], R[9], Grr[9], Se[3], dsd;
    const int k = blockIdx.x, t = threadIdx.x, c = q.msd_cv[k];
    const int a0 = q.msd_first[k], n = q.msd_first[k + 1] - a0;
    const int* A = q.msd_atoms + a0;
    const double* Y = q.msd_ref + 3 * a0;
    const double* wa = q.msd_wa + a0;
    const double* wd = q.msd_wd + a0;
    double* X = q.msd_X + 3 * static_cast<size_t>(a0);
    // positions, made whole by chaining (PLUMED makeWhole): X_i = X_0 + sum_{j <= i} mic(x_j - x_{j-1}) by a block scan
    if (q.msd_whole[c] == 2) {                        // against the first atom: X_i = x_0 + mic(x_i - x_0) (gyrate)
        for (int i = t; i < n; i += kMsdThreads) {
            double d[3];
            for (int x = 0; x < 3; x++) d[x] = (double) pos[3 * A[i] + x] - (double) pos[3 * A[0] + x];
            if (i > 0) mic(d, q.box);
            for (int x = 0; x < 3; x++) X[3 * i + x] = (double) pos[3 * A[0] + x] + d[x];
        }
        __syncthreads();
    } else if (q.msd_whole[c]) {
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
    if (q.msd_opt[c]) {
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
    const bool rot = q.msd_rot[c] != 0;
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
        if (q.msd_sq[c]) {
            s = msd;
            ds = 1.0;
        } else {
            s = msd > 0.0 ? sqrt(msd) : 0.0;
            ds = msd > 0.0 ? 0.5 / s : 0.0;               // singular at d = 0, as PLUMED
        }
        q.pair_val[q.msd_part0 + k] = s;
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
    for (int t = 0; t < nt; t++)
        for (int x = 0; x < 3; x++) gacc[wp][32 * t + lane][x] = 0.0;
    double vsum = 0.0;                                // lane 0: sum of (1 - prod) over this warp's solvent atoms
    for (int r = 0; r < kHydPerWarp; r++) {
        const int i = bl * kHydPerBlock + wp * kHydPerWarp + r;   // uniform across the warp
        if (i >= nw) break;
        const int ia = q.hyd_solvent[w0 + i];
        double xi[3];
        for (int x = 0; x < 3; x++) xi[x] = (double) pos[3 * ia + x];
        double total = 1.0;                           // prod_j q_ij, tile products in tile order
        bool window = false;                          // some pair of this lane inside (r_on, r_off): dq != 0
        for (int t = 0; t < nt; t++) {
            const int j = 32 * t + lane;
            double d[3], dq = 0.0, qv = 1.0;
            if (j < nl) qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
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
            if (j < nl) qv = hyd_q(pos, xi, L[j], pbc, q.box, q.inv_box, on2, iw, d, &dq);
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

// One block per group point (0.6.0): centre sum_i w~_i X_i, X unwrapped against the first atom if whole; fixed tree.
__global__ void groupKernel(const float* __restrict__ pos, const GroupParams g) {
    __shared__ double red[3][kReduceThreads];
    const int k = blockIdx.x, t = threadIdx.x;
    const int a0 = g.first[k], n = g.first[k + 1] - a0;
    const int* A = g.atoms + a0;
    const double* W = g.w + a0;
    double x0[3], acc[3] = {0.0, 0.0, 0.0};
    for (int x = 0; x < 3; x++) x0[x] = (double) pos[3 * A[0] + x];
    for (int i = t; i < n; i += kReduceThreads) {
        double d[3];
        for (int x = 0; x < 3; x++) d[x] = (double) pos[3 * A[i] + x] - x0[x];
        if (g.whole[k] && i > 0) mic(d, g.box);
        for (int x = 0; x < 3; x++) acc[x] += W[i] * (x0[x] + d[x]);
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
        } else if (k >= 7 && k <= 10) {                   // sum CVs: s from pairReduceKernel, forces by pairForceKernel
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
    for (int r = 0; r < p.n_comb; r++)                    // COMBINE: chain rule to the arguments
        dEds[p.comb_arg[r]] += dEds[p.comb_cv[r]] * p.comb_coef[r] * p.comb_pow[r] * pow(cd[r], p.comb_pow[r] - 1.0);
    if (p.pair_dEds != nullptr)
        for (int c = 0; c < p.n_cv; c++)
            if (p.cv_kind[c] >= 7 && p.cv_kind[c] <= 10) p.pair_dEds[c] = dEds[c];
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
    Slot pos, forces, energy, globals, box, cv, tables;
    // pair CVs (kind 7): host arrays built at create, copied to the device once at the first enqueue
    PairParams q;                         // static part; device pointers set by ensure_device
    std::vector<int> h_int;               // pair_i, pair_j, pair_cv, row_atom, row_start, ent_pair, ent_sign, pcv_first, pcv_index
    std::vector<double> h_pair_w;
    std::vector<double> h_ss_ref;
    std::vector<double> h_msd;            // RMSD CVs: centred reference (3 per atom), align weights, displace weights
    int n_msd_atoms = 0;
    size_t hyd_gpart_len = 0;             // doubles of PairParams::hyd_gpart (0.5.0)
    size_t off_int[24] = {0};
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
    std::vector<double> scv, salpha, sr0, sd0, snn, smm, sbond, scut, sref, sgcv, sgat;
    std::vector<double> mcv, mopt, msq, mwhole, mn, mat, mref, mal, mdi;
    std::vector<double> hcv, hon, hoff, hnw, hnl, hsolv, hsolu;
    const char* keys[] = {"pair_i", "pair_j", "pair_cv", "pair_w", "pcv_cv", "pcv_r0", "pcv_nn", "pcv_cut_start",
                          "pcv_cut_end", "ss_cv", "ss_alpha", "ss_r0", "ss_d0", "ss_nn", "ss_mm", "ss_bond", "ss_cut",
                          "ss_ref", "ss_seg_cv", "ss_seg_atoms", "msd_cv", "msd_optimal", "msd_squared", "msd_whole",
                          "msd_n", "msd_atoms", "msd_ref", "msd_align", "msd_displace", "hyd_cv", "hyd_r_on",
                          "hyd_r_off", "hyd_nw", "hyd_nl", "hyd_solvent", "hyd_solute"};
    std::vector<double>* lists[] = {&pi, &pj, &pc, &pw, &qcv, &qr0, &qnn, &qcs, &qce, &scv, &salpha, &sr0, &sd0,
                                    &snn, &smm, &sbond, &scut, &sref, &sgcv, &sgat, &mcv, &mopt, &msq, &mwhole, &mn,
                                    &mat, &mref, &mal, &mdi, &hcv, &hon, &hoff, &hnw, &hnl, &hsolv, &hsolu};
    for (int i = 0; i < 36; i++) {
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
    std::vector<double> ss_ref;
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
        const double* R = sref.data() + 90 * k;
        for (int a = 0; a < 90; a++)
            if (!std::isfinite(R[a])) return where + "ss_ref must be finite";
        Q.ss_alpha[c] = salpha[k] != 0 ? 1 : 0;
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
    // RMSD CVs (kind 9, 0.4.0): weights normalised (PLUMED setAlign / setDisplace), reference centred with the align
    // weights, atoms checked
    std::vector<int> m_first(1, 0), m_atoms, m_cv;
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
        Q.msd_opt[c] = mopt[k] != 0 ? 1 : 0;
        Q.msd_sq[c] = msq[k] != 0 ? 1 : 0;
        Q.msd_whole[c] = static_cast<int>(mwhole[k]);
        Q.msd_rot[c] = (Q.msd_opt[c] && wa != wd) ? 1 : 0;
        Q.cv_pbc[c] = P.cv_pbc[c];
    }
    for (int c = 0; c < n_cv; c++)
        if (P.cv_kind[c] == 9 && msd_of[c] < 0) return "CV " + std::to_string(c) + " (kind 9) has no msd_* entry";
    const int n_msd_atoms = m_first.back();
    // hydration CVs (kind 10, 0.5.0): counts, windows, atoms (in range, solvent and solute disjoint within a CV)
    for (auto* l : {&hon, &hoff, &hnw, &hnl})
        if (l->size() != hcv.size())
            return "every hyd_* list (except hyd_solvent / hyd_solute) must hold one entry per hydration CV";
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
    for (int k = 0; k < n_msd; k++)
        for (int i = m_first[k]; i < m_first[k + 1]; i++) ent.push_back({m_atoms[i], np + 30 * nseg + i, +1, m_cv[k]});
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
    Q.n_msd = n_msd;
    Q.msd_part0 = nblk + nseg;
    Q.msd_slot0 = np + 30 * nseg;
    s->n_msd_atoms = n_msd_atoms;
    Q.n_hyd = n_hyd;
    Q.hyd_part0 = nblk + nseg + n_msd;
    Q.hyd_slot0 = hyd_slot0;
    Q.hyd_wtot = h_wpos;
    Q.hyd_ltot = h_lpos;
    Q.hyd_nblk = h_nblk;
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
    // pair_w, ss_ref, msd (ref, wa, wd), pair_val (partials), pair_grad (3 per slot), pair_s, pair_dEds, msd_X (3 per
    // atom), hyd_gpart
    const size_t nd = np + nr + nm + npart + 3 * nslot + nc + nc + 3 * nma + s->hyd_gpart_len;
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
    Q.pair_w = D;
    Q.ss_ref = D + np;
    Q.msd_ref = D + np + nr;
    Q.msd_wa = Q.msd_ref + 3 * nma;
    Q.msd_wd = Q.msd_wa + nma;
    Q.pair_val = D + np + nr + nm;
    Q.pair_grad = Q.pair_val + npart;
    Q.pair_s = Q.pair_grad + 3 * nslot;
    Q.pair_dEds = Q.pair_s + nc;
    Q.msd_X = Q.pair_s + 2 * nc;
    Q.hyd_gpart = Q.msd_X + 3 * nma;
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
    const char* keys[] = {"cv_kind", "cv_atoms", "cv_pbc", "term_cv", "term_kind", "term_exp", "term_eps",
                          "term_offset", "term_period", "term_kappa", "term_at", "spring_a", "spring_b",
                          "spring_kappa", "spring_period", "table_cv", "table_min", "table_max", "table_n",
                          "table_periodic", "table_lo", "table_hi"};
    std::vector<double>* lists[] = {&kind, &atoms, &pbc, &tcv, &tkind, &texp, &teps, &toff, &tper, &tk, &ta,
                                    &sa, &sb, &sk, &sper, &tbcv, &tbmin, &tbmax, &tbn, &tbper, &tblo, &tbhi};
    for (int i = 0; i < 22; i++) {
        std::string pr = i < 3 ? number_list(config, keys[i], *lists[i]) : optional_list(config, keys[i], *lists[i]);
        if (!pr.empty()) return pr;
    }
    const int n_cv = static_cast<int>(kind.size()), n_t = static_cast<int>(tcv.size());
    const int n_s = static_cast<int>(sa.size()), n_tb = static_cast<int>(tbcv.size());
    if (n_cv < 1 || n_cv > kMaxCV) return "1.." + std::to_string(kMaxCV) + " CVs, got " + std::to_string(n_cv);
    if (n_t > kMaxTerms) return "at most " + std::to_string(kMaxTerms) + " terms, got " + std::to_string(n_t);
    if (n_s > kMaxSprings) return "at most " + std::to_string(kMaxSprings) + " springs, got " + std::to_string(n_s);
    if (n_tb > 3) return "a table has 1-3 axes, got " + std::to_string(n_tb);
    if (n_t + n_s + n_tb == 0) return "nothing to compute: no term, spring or table";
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
    const int need[12] = {2, 3, 4, 1, 1, 1, 2, 0, 0, 0, 0, 0};
    for (int c = 0; c < n_cv; c++) {
        const int k = static_cast<int>(kind[c]);
        if (kind[c] != k || k < 0 || k > 11)
            return "cv_kind must be 0..11 (distance, angle, torsion, position x/y/z, xdiff, pair sum, secondary structure, "
                   "rmsd, hydration, combine)";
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
    P.use_box = s->any_pbc ? 1 : 0;
    return parse_pairs(config, s);
}

void clear_binding(GeomModule* s) {
    s->bound = false;
    s->pos = s->forces = s->energy = s->globals = s->box = s->cv = s->tables = Slot{};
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
    s->describe_json = "{\"name\":\"ost_geom_bias\",\"version\":\"0.6.1\",\"variant\":\"native_cuda\",\"abi\":\"0.1\","
                       "\"n_atoms\":" + std::to_string(s->n_atoms) + ",\"n_cv\":" + std::to_string(s->p.n_cv) +
                       ",\"n_terms\":" + std::to_string(s->p.n_terms) + ",\"n_globals\":" +
                       std::to_string(s->global_names.size()) + ",\"pbc\":" + (s->any_pbc ? "true" : "false") + ",\"n_springs\":" +
                       std::to_string(s->p.n_springs) + ",\"table_dim\":" + std::to_string(s->p.table_dim) +
                       ",\"table_len\":" + std::to_string(s->table_len) + ",\"n_pair_cv\":" +
                       std::to_string(s->q.n_pcv) + ",\"n_pairs\":" + std::to_string(s->q.n_pairs) + ",\"n_rmsd\":" +
                       std::to_string(s->q.n_msd) + ",\"n_hydration\":" + std::to_string(s->q.n_hyd) +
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
        if (s->q.n_pcv > 0) dev = ensure_device(s, cs);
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
            }
            const float* pos = static_cast<const float*>(s->pos.ptr);
            float* frc = static_cast<float*>(s->forces.ptr);
            cudaError_t err = cudaMemsetAsync(s->forces.ptr, 0, s->forces.nbytes, cs);
            if (err == cudaSuccess && Q.n_pcv > 0) {
                if (Q.n_pairs > 0) pairValueKernel<<<Q.n_pairs / kReduceThreads, kReduceThreads, 0, cs>>>(pos, Q);
                if (Q.n_seg > 0) ssKernel<<<Q.n_seg, 128, 0, cs>>>(pos, Q);
                if (Q.n_msd > 0) msdKernel<<<Q.n_msd, kMsdThreads, 0, cs>>>(pos, Q);
                if (Q.n_hyd > 0) {
                    hydKernel<<<Q.hyd_nblk, 32 * kHydWarps, 0, cs>>>(pos, Q);
                    hydSoluteKernel<<<(Q.hyd_ltot + 3) / 4, 128, 0, cs>>>(Q);   // 4 warps = 4 solute atoms per block
                }
                pairReduceKernel<<<Q.n_pcv, kReduceThreads, 0, cs>>>(Q);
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
