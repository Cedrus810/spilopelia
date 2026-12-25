# Spilopelia

<p align="left">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

An OpenMM enhanced-sampling runtime that keeps collective variables (CVs) and bias forces **on the GPU**. On modern GPUs, unbiased MD integration is fast enough that evaluating CVs and bias forces on the host (e.g., via host-side plugins) becomes the dominant bottleneck. Spilopelia moves CV and bias evaluation into the OpenMM simulation loop behind two interchangeable backends:

- **PyTorch / TorchForce backend** (differentiable reference and default path), and
- **Native CUDA backend** — the C-ABI module `ost_geom_bias` (default build **`0.8.30`**; source updated through **`0.8.35`**), executed inside OpenMM via `MOLINKForce` with optional asynchronous side-stream overlap (`run.molink_async`).

Both backends share the same sampling runtime, bias-update timing, and joint checkpoint/recovery contracts. A ZeroMQ **Sidecar** manages history-dependent bias updates, statistics, and multi-walker coordination; its state is stored inside the joint MD checkpoint for exact restarts. PLUMED is used solely as an independent numerical and performance reference — production runs do not depend on it.

*Spilopelia* is the genus of the spotted dove (珠颈斑鸠) — same family as the pigeon, but a faster bird. Python package: `om_sampling` (`src/om_sampling/`).

> 📄 **Technical report**: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) (6 December 2026, measured results for `ost_geom_bias` 0.8.22).

---

## Implemented Capabilities

### Biasing & Sampling Methods (shared runtime, both backends)

| Method | Summary |
|---|---|
| **Static bias** | Tabulated grids, harmonic restraints, upper/lower walls, constant force `linear` (2026-12-16) |
| **Well-Tempered MetaD** | Periodic and non-periodic tabulated bias; hill timing aligned with PLUMED; `calc_rct` on-the-fly c(t) (= PLUMED CALC_RCT), `tau` instead of `height` (= PLUMED TAU), `dampfactor` + `calc_max_bias` (= PLUMED DAMPFACTOR / CALC_MAX_BIAS), `acceleration` on-the-fly <exp(V/kT)> (= PLUMED ACCELERATION) (2026-12-16) |
| **OPES_METAD** | `excluded_region` box for OPES flooding, `calc_work` (= PLUMED CALC_WORK), `extra_bias` (= PLUMED EXTRA_BIAS, static biases in the reweighting) (2026-12-16); fixed-sigma, single- and multi-walker (`WALKERS_MPI` semantics), incremental block-cached tables; GPU table construction and 2-D bicubic spline fitting on the native leg (`0.8.22`) |
| **Composite bias** | Multiple independent table-bias components (OPES / MetaD) with optional component freezing and multi-walker support; static biases and tables merged into one `MOLINKForce` by default (older runs resume on their original layout) |
| **eABF + CZAR** | 1-D and 2-D subsampled extended-system ABF with CZAR free-energy estimator |
| **Restrained String** | One image per walker sharing a single Sidecar |
| **Multi-walker** | Shared Sidecar over one transport; per-walker starting structures and GPU assignment supported |
| **PBMetaD** | $N$ 1-D tables with a native log-sum-exp combiner on the MOLINK leg |
| **OPES_METAD_EXPLORE, VES, OPES_EXPANDED** | First versions (single walker; umbrella-line ECV for OPES_EXPANDED); deterministic state/force/recovery verified |
| **Low-rank OPES** (`lowrank_opes`) | First version: local-frame low-rank OPES density fitted by streaming EM on the Sidecar; TorchForce path and native MOLINK path (module 0.8.23+); optional subspace mode (0.8.24) |
| **Grid-free OPES** (`opes_kernels`) | OPES_METAD on a kernel list in 1–8 dimensions, optionally on projections y = A r + b of up to 64 non-periodic CVs; plain (uncut) Gaussian kernels, von Mises along angles; single walker; native path only, module >= 0.8.25 (> 4 dimensions: 0.8.26; angles: 0.8.27). `analysis.opes_export` freezes it as a static `kernel_table` bias. Examples in `examples/opes_kernels/` (2026-12-22) |
| **ABMD ratchet** (`abmd` + sidecar method `abmd`) | PLUMED ABMD: rho = (s − at)^2 pushed down by a ratchet whose minimum the Sidecar keeps; TorchForce path (2026-12-16) |
| **Funnel restraint** (`funnel`) | Cone + cylinder restraint on (axis position, distance from axis), e.g. with `axis_projection`; TorchForce path (2026-12-15) |
| **Flat-bottom restraint** | Static bias kind `flat_bottom`: 0.5 κ (|d| − w)² outside a flat region of half-width w (2026-12-16) |
| **External grid bias** | Static bias kind `external`: a 1-D / 2-D grid (inline or .npy) times a scale, Catmull-Rom interpolated (PLUMED EXTERNAL) (2026-12-16) |
| **EDS (adaptive linear bias)** | Sidecar method `eds`: adapts a `linear` bias's coupling so that <s> reaches its centre (PLUMED EDS gradient-descent / AdaGrad form) (2026-12-16) |
| **MaxEnt restraints** | Sidecar method `maxent`: on-the-fly Lagrange multipliers of a `linear` bias (EQUAL / INEQUAL, GAUSSIAN / LAPLACE error, TSTART–TEND average), bitwise equal to PLUMED MAXENT on replay (2026-12-16) |
| **Replica-exchange umbrella sampling** | `python -m om_sampling.runtime.reus`: K windows as K Contexts in one process, Metropolis window swaps, per-window outputs for MBAR, resumable (2026-12-15); replicas on several GPUs / stepped concurrently with `reus.devices` / `reus.threads` (2026-12-16) |
| **Temperature replica exchange** | `python -m om_sampling.runtime.remd`: K temperatures as K Contexts in one process, neighbour swaps with velocity rescaling, per-temperature colvar (with potential energy), resumable (2026-12-16) |
| **Simulated tempering** | `python -m om_sampling.runtime.st`: one replica on a temperature ladder, on-the-fly (Park–Pande) or fixed weights, resumable (2026-12-16) |
| **Simulated annealing** | `python -m om_sampling.runtime.anneal`: Langevin with a piecewise-linear temperature schedule (points, cycles, optional velocity rescaling), lowest-energy frame kept, resumable (2026-12-16) |
| **REST2** | `python -m om_sampling.runtime.rest2`: solute tempering replica exchange (charges / LJ / torsions of the solute scaled by λ, √λ via OpenMM parameter offsets), resumable (2026-12-16) |
| **Generic Hamiltonian replica exchange** | `python -m om_sampling.runtime.hrex`: windows = any sets of OpenMM global parameters (bias or force-field), swaps from total-energy differences, resumable (2026-12-16) |
| **Alchemical decoupling** | `python -m om_sampling.runtime.alchemy`: ligand charges / softcore LJ scaled by λ_elec / λ_vdw (intramolecular kept), run as HREX with all-window energies; `analysis.hrex` gives the window free energies (2026-12-16) |
| **GaMD** | `python -m om_sampling.runtime.gamd`: Gaussian-accelerated MD (total or dihedral boost, parameters from a conventional-MD stage), resumable; `analysis.gamd` reweights (exp / 2nd-order cumulant) (2026-12-16) |
| **System building** | `python -m om_sampling.runtime.build IN.pdb OUTDIR`: Modeller hydrogens (optional), solvent box, ions; writes solvated.pdb + system.xml (seeded, reproducible) (2026-12-16) |
| **Force-field loader** | `system: {loader: forcefield, pdb: ..., forcefield: [amber14-all.xml, amber14/tip3p.xml]}`: a System from a prepared PDB with OpenMM ForceField files (2026-12-16) |
| **System preparation** | `python -m om_sampling.runtime.prep`: minimize, staged NVT heating, restrained NPT, staged restraint release; writes system.xml + final.pdb for the `openmm_xml` loader (2026-12-16) |
| **Pre-flight check** | `python -m om_sampling.runtime.check CONFIG`: builds the System and CVs on the CPU, reports initial CV values, static bias energies and whether table-bias CVs lie in their grids (exit 1 if not); `--gpu` reports the path A force's CUDA vs Reference energy / force differences (2026-12-16) |
| **Energy decomposition** | `python -m om_sampling.runtime.energy_decomp CONFIG [--traj ...]`: potential energy per Force (path A bias force included) at the loader positions or trajectory frames (2026-12-16) |
| **Committor shooting** | `python -m om_sampling.runtime.committor`: p_B of one configuration from unbiased shots with fresh velocities, binomial error, concurrent shots on CUDA; many frames (`--frames-npy` / `--traj`) with the p_B histogram test (2026-12-16) |
| **Weighted ensemble (in process)** | `python -m om_sampling.runtime.we`: bins along a CV, Huber–Kim split/merge with weight conservation, recycling into a target for steady-state flux, clones as State copies between resident Contexts, resumable (2026-12-16); product bins on several CVs, walker genealogy, flux by source state and by independent start, `devices` (2026-12-22) |
| **Aimless shooting** | `python -m om_sampling.runtime.aimless`: transition path sampling with fresh velocities and +-dt shooting points; `analysis.lmax` fits the committor model by likelihood maximization (2026-12-16) |
| **TPS** | `python -m om_sampling.runtime.tps`: two-way shooting transition path sampling with flexible path length (min(1, n_old / n_new) acceptance), accepted paths written as CV rows, resumable trial by trial (2026-12-16) |
| **Run until a state** | `python -m om_sampling.runtime.until`: advance a config in resumable chunks and stop at the first colvar row inside a CV box (first passage; infrequent MetaD), `stop.json` with the step / time; `--replicas K` independent seeds in series, inputs of `analysis.imetad` (2026-12-16) |
| **Steered MD** | `python -m om_sampling.runtime.smd`: constant-velocity pulling of a harmonic bias's centre (`smd: {bias, at_to, steps, replicas}`), K seeded replicas through the resume path, Jarzynski / cumulant work summary via `analysis.smd_work`; `reverse: true` + `equil_steps` adds equilibrated reverse replicas and the Crooks / BAR estimate (2026-12-16); both directions can start from independently equilibrated or supplied structures (`start`, `starts`), and `analysis.smd_work` checks the reverse protocol and reports the overlap; example `examples/smd_harmonic/` (2026-12-22) |
| **ADCG (repelling replicas)** | `python -m om_sampling.runtime.adcg`: K replicas repel each other in a few CVs (−α kT ln det M), one of them always unbiased, strengths exchanged at no physical energy cost; the repulsion is a RESPA kick at the current coordinates, resumable (2026-12-22) |
| **Forward flux sampling** | `python -m om_sampling.runtime.ffs`: direct FFS along a CV (basin flux, stage-wise trials with stored velocities), k_AB = flux x product of P_i (2026-12-16) |
| **Adaptive / transition / milestoning** | `runtime.adaptive` (adaptive short-trajectory sampling), `runtime.ts_shoot` (transition-state candidate shooting), `runtime.milestoning` (short trajectories from milestones), `runtime.event_driven` (unbiased search → bias along the first detected event → validation on new trajectories); `reus.starts` for per-replica starting frames |
| **Multiple time stepping** | `run.mts_slow_every: k` — CV/bias forces once per step, the System's forces k times (OpenMM `MTSLangevinIntegrator`) (2026-12-15); `run.mts_integrator: middle` = the same splitting on LangevinMiddle, without the temperature / energy shift the former shows with constraints (2026-12-22) |

### Analysis tools (offline, `om_sampling.analysis`)

- `opes_dg`: OPES final-bias reweighting (also `opes_kernels` and, 2026-12-22, `lowrank_opes`) and two-state ΔG with block errors; `--fes CV` also gives F along a CV (2026-12-15), `--fes2 a,b` a 2-D F per run (2026-12-16)
- `opes_export`: the final OPES bias of a run on a node grid → a static `external` bias (frozen OPES bias) (2026-12-16)
- `transitions`: A ↔ B transition counts, dwell times and rates from unbiased colvar files (core-set rule) (2026-12-16)
- `we`: rate with block error and running mean, steady-state bin probabilities of a `runtime.we` run (2026-12-16); rate by source, effective number of independent starts, `--trace` a walker back to its start (2026-12-22)
- `path_trace`: follow a committor / aimless / TPS path back to its start frame, velocity seed, end state and stop reason (2026-12-22)
- `events`: rare events in recorded readouts (causal Mahalanobis alarms merged into events, a direction per event), the rule chosen on some trajectories and scored on others: visits detected / missed, false events, latency; `--cvs` writes the direction as a `combine` CV for any bias or runner (2026-12-22)
- `subspace_export`: the frozen subspace of a `lowrank_opes` run as `subspace_W` for the next run; `subspace_estimator: event` finds it from a rare event during exploration (2026-12-22)
- `update_ledger`: which samples of which walkers went into each bias update and with what weight; missing / duplicated samples (2026-12-22)
- `fes_compare`: two 1-D profiles (any of these analyses' JSON) on common bins after the best offset: RMSD, max diff, z and chi^2 when both carry errors (2026-12-16)
- `funnel_dg`: standard binding free energy from a profile along a funnel axis and the cylinder radius (Limongelli 2013) (2026-12-16)
- `boresch`: analytic standard-state term of a Boresch restraint (six harmonic biases of the config) for absolute binding cycles (2026-12-16)
- `select_frames`: frames of a run whose CVs fall in a box → frames.npy (+ boxes) for `committor --frames-npy` (2026-12-16)
- `cluster`: GROMOS RMSD clustering of trajectory frames (`sel:` atoms) → cluster sizes, centre PDBs, assignments (2026-12-16)
- `structure`: RMSD(t) to a reference, RMSF per atom / residue, Rg(t) of `sel:` atoms; `--sasa` (Shrake–Rupley), `--dssp` (H / E / C fractions) (2026-12-16)
- `hbonds`: Baker–Hubbard H-bond occupancy and per-frame counts (`--sel` / `--sel2`) (2026-12-16)
- `cart_pca`: Cartesian PCA (iterative mean structure, eigenvectors, projections) → npz for the `pca_projection` CV (2026-12-16)
- `density`: 3-D occupancy density of selected atoms (e.g. water O) after fitting on `--align` atoms, minimum-imaged about the grid centre → OpenDX (2026-12-16)
- `contact_freq`: contact frequencies between two `sel:` selections over a trajectory → a ready `contactmap_dist` CV of the contacts that form and break (2026-12-16)
- `driver`: a config's CVs (and static bias energy) on any trajectory MDTraj reads, after the fact (the analogue of `plumed driver`) (2026-12-16)
- `hrex`: MBAR over the windows of a `runtime.hrex` run recorded with `energies: true` (any Hamiltonian ladder) → F along a CV in any window; `--cv2` 2-D (2026-12-16)
- `python -m om_sampling [runtime|analysis|diagnostics]` lists every command-line tool with its one-line description (2026-12-16)
- `rex_mixing`: replica-exchange mixing (round trips, occupancy, swaps per neighbour pair, flatness) of reus / remd / rest2 / hrex runs (2026-12-16)
- `remd`: MBAR over the temperature slots of a `runtime.remd` or `runtime.st` run → F along a CV at any temperature inside the ladder; `--cv2` 2-D (2026-12-16)
- `umbrella`: MBAR over umbrella windows → window free energies and F along a CV with block errors (2026-12-15); `--cv2` a 2-D F (2026-12-16); `--method wham` binned WHAM, `--subsample` thinning by the statistical inefficiency, `--state A --state B` two-state dG with block error (also in `remd` / `hrex`), `--convergence n` F from growing data fractions (2026-12-16)
- `metad_reweight`: well-tempered MetaD reweighting with c(t) (Tiwary–Parrinello) from the hill history (2026-12-15)
- `make_features`: backbone phi / psi (optionally chi1) torsions and their cos / sin embeddings as a ready `cvs:` block for TICA / PCA / MSM (2026-12-16)
- `tica`: TICA (or `--method pca`, 2026-12-16) on colvar features → `combine` CVs (unit variance) for the next run's bias, with implied timescales (2026-12-15); `--lags` implied timescales vs lag (2026-12-16)
- `kinetics`: core-to-core state assignment, transition counts, round trips, dwell times, MFPT with errors (2026-12-16)
- `imetad`: infrequent-MetaD rescaled transition times (acceleration factor), censored MLE rate and KS Poisson check (2026-12-16)
- `smd_work`: steered-MD (update_schedule) protocol work from colvar files, Jarzynski / cumulant free energies with bootstrap errors (2026-12-16); `--reverse` Crooks–BAR from forward + reverse pulls, `--pmf CV` Hummer–Szabo PMF (2026-12-16)
- `blocks`: block-averaging error curves for colvar columns (unweighted, static-bias or OPES weights) (2026-12-16)
- `sum_hills`: MetaD free energy from the final bias, F = -gamma/(gamma-1) V (2026-12-16); `--external v.npy` exports the final bias as an `external` grid bias (frozen MetaD bias) (2026-12-16)
- `msm`: Markov state model from colvar files (k-means or grid states, reversible MLE, stationary distribution, implied timescales vs lag) (2026-12-16); `--A/--B` mean first passage times and rates between two state boxes, `--macro n` PCCA+ macrostates, `--ck K` Chapman–Kolmogorov test on them (2026-12-16)
- `make_path`: a `cvpath` (s and z) built from the first A → B passage of a run, equally spaced frames and lambda by the usual rule (2026-12-16)
- `water_exchange`, `permeation`, `water_wire`: site residence / water exchange, channel permeation events, and water-chain hops / breaks / lifetimes
- `fes_path`, `umbrella_windows`, `tpt`, `milestoning`: FES basins / saddles / minimum-barrier paths, REUS window placement along paths, transition path theory, and milestoning MFPT
- `observables`, `maxent`, `auto_projection`: NOE / FRET / Karplus observables, maximum-entropy reweighting, and automatic `opes_kernels` projection / dimensionality / kernel width selection from unbiased runs

### Derived & model CVs on the TorchForce path (2026-12-15)

Also native since 2026-12-22: `alphabeta`, `dihcor` (any module >= 0.8.14); `displacement`, `axis_projection`, `vector_angle`, `plane_distance`, `native_q`, `dhenergy` (module >= 0.8.29; in the default build since 2026-12-23).

- `model`: a frozen TorchScript model applied to other CVs (neural CVs from `mlcolvar` / PyTorch; forces by autograd)
- `custom`: a Lepton-style expression of other CVs (PLUMED CUSTOM / MATHEVAL: `func: "exp(-x^2)*cos(y)"`, `var`, Lepton functions and constants; TorchScript, CUDA-Graph safe; PLUMED translation, export and input) (2026-12-16)
- `vector_angle` (angle between two vectors, PLUMED ANGLE with 4 atoms; 2026-12-16), `displacement` (x / y / z of the vector between two points) and `axis_projection` (projection on / distance from an axis, PLUMED PROJECTION_ON_AXIS)
- `dipole` (PLUMED DIPOLE; charges default to the System's NonbondedForce), `dihcor` (PLUMED DIHCOR) and `puckering` (PLUMED PUCKERING, 5- and 6-membered rings), `gyration_shape` (PLUMED GYRATION types: kappa2, asphericity, principal radii, ...) (2026-12-16)
- `plane_distance` (signed / absolute distance of a point from the plane through three points), `plane_angle` (angle between two planes' normals; `acute` for unoriented planes) (2026-12-16)
- `contactmap_dist` (PLUMED CONTACTMAP CMDIST: weighted squared distance of a contact map from a reference) (2026-12-16)
- `hbond_count` (smooth hydrogen-bond count: distance switch on H...A times a logistic on the D-H...A angle) (2026-12-16)
- `cavity_volume`, `pocket_water` (smooth pocket volume / water occupancy on a grid in a local frame), `graph_heat_trace` (contact-graph spectrum, permutation invariant); `graph_fiedler` and `piv` are readouts only: their gradients jump (2026-12-22)
- `pca_projection` (projection on a Cartesian PCA eigenvector after optimal superposition, PCAVARS-like; eigenvectors from `analysis.cart_pca`) (2026-12-16)
- `min_distance` (PLUMED `DISTANCES GROUPA/GROUPB` with `MIN` / `ALT_MIN` / `MAX` = {BETA}; overflow-free log-sum-exp) (2026-12-16)
- `alphabeta` (PLUMED `ALPHABETA`: Σ c_i (0.5 + 0.5 cos(φ_i − ref_i))) (2026-12-16)
- `native_q` (Best–Hummer fraction of native contacts; `cv.native.native_pairs` builds the pairs from a reference structure) (2026-12-16)
- `cylinder_count` (smooth count of atoms inside a cylinder along an axis between two points: channel / pore occupancy) (2026-12-16)
- `bridge` (PLUMED BRIDGE: number of bridging atoms, e.g. water bridges, between two groups) (2026-12-16)
- `bridge2` (bridges through two different waters, A–water–water–B; compactly supported switches, only the waters near A or B enter the pair part) (2026-12-22)
- `point_distance` (distance / components of a point from a fixed point in space, PLUMED FIXEDATOM + DISTANCE) (2026-12-16)
- `cell` (PLUMED VOLUME / CELL: box volume and box-vector components, for biasing the volume under a barostat) (2026-12-16)
- Atom selections `"sel:resname=HOH name=O"`, `"sel:resid=0-2 heavy"` (resname / name / resid / index / element, heavy / water / not_water / protein) anywhere an atom group is expected (2026-12-16)
- `dhenergy` (PLUMED DHENERGY: Debye–Hückel electrostatic energy between / within groups; charges default to the System's NonbondedForce) (2026-12-16)
- `site_match`, `sprint`, `water_wire`, `ligand_pose`: distinct-atom site matching, contact-graph SPRINT coordinates, shortest water-chain gap, and symmetry-aware receptor-frame ligand pose (`cv.pose`)

Bias tables are delivered as OpenMM `Continuous*` tables (or constructed and spline-fitted directly on the GPU for 2-D non-periodic OPES in module `0.8.22`). Joint checkpoints are written asynchronously in a background thread with binary `.npz` array storage for numeric table/kernel state. Resume identity uses `run_id`, sequence numbers, and monotonic version counters (never content hashes).

### Native CV Families (`ost_geom_bias` default build 0.8.30; source through 0.8.35)

- **Geometric & group**: `distance`, `angle`, `torsion`, `position`, group `COM` / `CENTER` (chained minimum-image reconstruction)
- **Derived & composite**: nested `COMBINE`, `trig` ($\cos/\sin$ periodic embedding with offset), `cvpath` (CV-space path)
- **Pair & contact**: `coordination`, `contacts`, `drmsd` (pair distance RMSD; `cv.pairs.drmsd_reference` builds it as PLUMED `DRMSD REFERENCE= LOWER_CUTOFF= UPPER_CUTOFF= TYPE=DRMSD|INTRA-DRMSD|INTER-DRMSD`, 2026-12-16)
- **Reference & structure**: `RMSD` (`OPTIMAL` / `SIMPLE`, distinct align/displace weights), `ALPHARMSD` / `ANTIBETARMSD` / `PARABETARMSD` (`DRMSD`, `OPTIMAL`, `SIMPLE`; parabeta 2026-12-16), `gyrate`, `PATHMSD` ($s$ and $z$ with shared-frame MSD)
- **Solvent & order**: `hydration` (optional OpenMM neighbor-list mode), Steinhardt order parameters `q4` / `q6` / `local_q4` / `local_q6` (pair-once fixed-point force accumulation)
- **Dihedral sums**: `alphabeta`, `dihcor`
- **Module 0.8.29+**: `displacement`, `axis_projection`, `vector_angle`, `plane_distance`, `native_q`, `dhenergy`
- **Module 0.8.31–0.8.35 (source)**: large kernel-sum tables (> 1,024 kernels split over 64 blocks), native `dipole`, `point_distance`, `plane_angle`, `puckering`, `min_distance`, and native `site_match` with distance culling

### Execution Architecture

Shared pair/MSD/group primitives, deterministic fixed-order force gather, PATHMSD frame reuse, OpenMM neighbor-pair integration (hydration and Steinhardt list mode), single-`MOLINKForce` merging with cross-CV pair deduplication and plan reporting (CVGraph v1), module-owned branch streams, and optional asynchronous `MOLINKForce` overlap (`run.molink_async`).

**PLUMED input front end** (`om_sampling.spec.parse_plumed` / `load_plumed`): DISTANCE / ANGLE / TORSION (also `@phi-N` / `@psi-N` with MOLINFO), GYRATION (all TYPEs), POSITION, COORDINATION (SWITCH={RATIONAL}, PAIR), DIPOLE, PUCKERING, DIHCOR, RMSD REFERENCE=, ALPHARMSD / ANTIBETARMSD / PARABETARMSD, ALPHABETA, DISTANCES GROUPA/GROUPB MIN / ALT_MIN / MAX, COMBINE, CUSTOM / MATHEVAL (PERIODIC=NO), BIASVALUE, RESTRAINT (with SLOPE) / UPPER_WALLS / LOWER_WALLS, METAD (HEIGHT or TAU, BIASFACTOR, GRID_*, INTERVAL, CALC_RCT, DAMPFACTOR, CALC_MAX_BIAS, ACCELERATION), OPES_METAD (fixed SIGMA, its options, CALC_WORK, EXTRA_BIAS; GRID_* added on the line for our table), OPES_METAD_EXPLORE (FIXED_SIGMA), PBMETAD, VES (BF_LEGENDRE / BF_FOURIER, TD_WELLTEMPERED, VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD), OPES_EXPANDED (ECV_UMBRELLAS_LINE) → a Config the normal runtime runs; PRINT / FLUSH / DUMPDERIVATIVES are accepted and listed as not translated (output goes by the `run:` block); anything else fails with its line number; `python -m om_sampling.spec.plumed plumed.dat --base base.yaml --out config.yaml` merges it with system / run blocks into a runnable YAML; the reverse, `python -m om_sampling.diagnostics.to_plumed CONFIG --out plumed.dat`, exports CVs, static biases and one METAD / OPES_METAD / OPES_METAD_EXPLORE / PBMETAD / VES / OPES_EXPANDED bias for openmm-plumed comparisons (2026-12-16).

---

## Representative Performance (CUDA mixed, NVIDIA RTX 5090)

| System & Workload | Measured Result | Scope |
|---|---|---|
| **DHFR** (23.6k atoms), 2-D $\phi/\psi$ WT-MetaD | **1,098 vs 579 ns/day** (`openmm-plumed`, 8 threads); **1.90×** loop throughput | Complete `Job` incl. sidecar, commits, background checkpoints: median 840 ns/day |
| **DHFR**, PATHMSD (5 / 20 refs) | **+0.043–0.083 ms/step**; **2.6–3.8×** below fastest tested PLUMED setting | Static bias, 10 paired rounds |
| **DHFR**, Hydration ($W=7023, L=256$) | All-pairs `+0.142` → neighbor `+0.058` ms/step (whole-step ≈1.42×) | Neighbor mode default off (slower at $L=25$) |
| **SERT** (111.5k atoms), 2-D OPES_METAD on a hydration CV (33.8k water oxygens) | **254 vs 135 ns/day** (`TorchForce`) and **1.8 ns/day** (`openmm-plumed`, 16 threads) — **141×** | Configuration-level ratio: native uses neighbor screening, `openmm-plumed` rebuilds hydration with matrix actions; plain MD 335 ns/day; 2 × 50 ns runs ($\Delta F$ unconverged) |
| **PTP1B** (48.6k atoms), C1–C5 ladder (2–29 CVs) | MOLINK **0.226–0.315** vs PLUMED **0.404–0.768** (C1–C4) and TorchForce **0.648–1.409** ms/step | Unbiased OpenMM 0.209 ms/step; module `0.8.15` medians (`0.8.19` + async C5 profiled: 0.199 ms/step) |
| **PTP1B**, adaptive OPES jobs (55k steps) | C3 + OPES: **243.0 vs 708 µs/step (2.92×)**; composite: **272.8 vs 473 µs/step (1.73×)** | `run.molink_async`, module `0.8.19`, 3 alternating rounds vs `openmm-plumed` (1 thread) |
| **PTP1B**, G2 (`drx + f`) 2-D OPES (fresh start, 200k steps) | **225 vs 475 µs/step (2.11×)** vs `openmm-plumed` (1 thread) | `run.molink_async`, module `0.8.22`, 2 alternating rounds (fresh-start state only) |
| **PTP1B**, G2 (`drx + f`) at 50 ns mature bias (11.6k kernels) | **~357 → ~228 µs/step**; joint checkpoint **238 → 4.7 ms** | `0.8.20` → `0.8.22` (GPU OPES table + GPU spline + binary checkpoint); unbiased OpenMM ~206–209 µs/step |

> All performance claims are tied to the stated GPU, build, and protocol. Neither the SERT nor the PTP1B trajectories claim converged equilibrium $\Delta G$.

The ratio depends on what is being compared. For light CVs on a 50k-atom protein (PTP1B G2) unbiased OpenMM already costs 207 µs/step, so the ceiling over a CPU-side backend is about 2.3×. For heavy CVs such as hydration the gap is set by the CV itself, not by the MD floor.

---

## Getting Started

Spilopelia is currently installed/run from source. Reference environment: Python 3.12, OpenMM 8.5.2, `openmm-torch` 1.5.1 (for the TorchForce path), PyTorch (CUDA), and PyZMQ. Every run, on either backend, needs the `molink` runtime on `PYTHONPATH` (no fallback); building the native CUDA module additionally needs the molink SDK (`MOLINK_SDK_INCLUDE`).

```bash
# Quick CPU protocol smoke test (no GPU, no PyTorch import required)
export PYTHONPATH=src:/path/to/molink
python -m pytest tests/protocol -p no:cacheprovider
```

To build the native CUDA module (`ost_geom_bias`) with your active OpenMM conda environment:

```bash
export MOLINK_SDK_INCLUDE=/path/to/molink/sdk/include
bash src/om_sampling/backends/molink/build.sh
```

High-level jobs run through `om_sampling.runtime.api.Job`, which manages configuration validation, resume-identity checks (`identity.json`, `run.json`), and joint checkpoints. A minimal job — a harmonic restraint on one distance, built from a Python dict and run on the CPU:

```python
import openmm as mm
from om_sampling.runtime.api import Job
from om_sampling.spec import config_from_dict

cfg = config_from_dict({
    "cvs": [{"name": "d", "kind": "distance", "atoms": [0, 1], "pbc": False}],
    "biases": [{"name": "us", "kind": "harmonic", "cvs": ["d"], "kappa": 100, "at": 0.4}],
    "run": {"steps": 100, "segment_steps": 10, "checkpoint_every": 2, "platform": "Reference",
            "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.001, "seed": 31415},
})
system = mm.System()
system.addParticle(0)          # fixed anchor
system.addParticle(1)
conf = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
conf.addParticle(1, [])
system.addForce(conf)

Job.from_config(cfg, system=system, positions=[[0, 0, 0], [.4, 0, 0]], outdir="runs/us", run_id="us").run()
```

Run it with `PYTHONPATH=src:/path/to/molink python your_script.py`. Rerunning the same command resumes from the newest checkpoint; a larger `steps` extends the finished run. The same config can be written as YAML and launched from the command line:

```bash
PYTHONPATH=src:/path/to/molink:examples/user_system python -m om_sampling.runtime.api \
    examples/user_system/user_system.yaml --outdir runs/user_system --steps 100
```

Worked examples:

| Example | Shows |
|---|---|
| [`harmonic_distance`](examples/harmonic_distance/run.py) | `Job` from a Python dict; checkpoint resume |
| [`user_system`](examples/user_system/) | Bring your own `System` through a config loader; YAML + CLI |
| [`sidecar_restart`](examples/sidecar_restart/run.py) | Sidecar-driven schedule change; MD and Sidecar state restored together |
| [`ala2_phi_psi`](examples/ala2_phi_psi/umbrella.py) | Umbrella windows, each an independent `Job` |
| [`wtmetad_single_walker`](examples/wtmetad_single_walker/wtmetad.py) | Well-tempered MetaD on alanine dipeptide; `--walkers K` for multiple walkers sharing one Sidecar |
| [`analytic_models`](examples/analytic_models/run.py) | Analytic potentials for method validation |

Sample YAML configs are in [`configs/`](configs/). Units are nm, kJ/mol, and kJ/mol/nm.

Full test grouping and matrix: `tests/run_matrix.sh {cpu|plumed|gpu|crash|all}` (details in [`docs/VALIDATION.md`](docs/VALIDATION.md)).

---

## Documentation Map

| Topic | Document |
|---|---|
| Technical report (measured results, module 0.8.22; Dec 2026 addendum) | [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) |
| Physics contract (CV/bias semantics, timing, multi-walker) | [`docs/physics_contract.md`](docs/physics_contract.md) |
| MD ↔ Sidecar protocol (`esc.v2`) | [`docs/protocol.md`](docs/protocol.md) |
| Validation matrix & test grouping | [`docs/VALIDATION.md`](docs/VALIDATION.md) |
| PLUMED conversion capability table (auto-generated) | [`docs/PLUMED_TABLE.md`](docs/PLUMED_TABLE.md) |

---

## Roadmap: Toward Spilopelia 2.0

Everything in this section is **planned, not implemented**, except where marked done or started.

On the PTP1B G2 showcase the native path costs 225 µs/step against 207 for unbiased OpenMM. The remaining 18 µs/step cap further per-step tuning at about 1.08×, so 2.0 stops optimizing single-step overhead for light CVs and moves to five pillars:

| Pillar | Goal |
|---|---|
| **1. Engine throughput** | One-switch 4 fs hydrogen mass repartition (estimated ×2 ns/day; done: `run.hydrogen_mass_amu`) and automatic multiple time stepping for heavy CVs only |
| **2. Grid-free high-dimensional GPU-OPES** | Evaluate OPES kernels directly on the GPU, 1-D to 8-D+ with mixed periodicity, instead of rebuilding 1-D/2-D spline tables (started: `lowrank_opes` on both force paths; native kernel-sum OPES up to 8 dimensions, angles included, in the default module 0.8.27) |
| **3. Zero-restart adaptive weighted ensemble** | Clone walker state in memory (`TRANSPLANT_STATE`, target < 5 ms) through the resident workers and Sidecar, for rare-event rates |
| **4. Closed-loop slow-variable discovery** | Native high-dimensional physical features → on-line TICA or a frozen DeepTICA model → hot-swapped bias, all inside one `Job` |
| **5. Cross-node elastic Sidecar pool** | Mixed GPU models joining and leaving a running Sidecar over `tcp://`, without a slow walker blocking the others |

Two heavier biological CVs (water-bridge graph and differentiable cavity field) are scheduled with Pillar 1. Each milestone from M0 (v1.1 closeout) to M4 has a written acceptance gate.

Explicit non-goals: general-purpose autodiff, model training inside this repository (weights come from `mlcolvar` or PyTorch), whole-step CUDA Graph capture, and modifying OpenMM's own neighbor-list or constraint kernels.

## Project Status

The runtime and both backends are functional and regression-tested at default native module **`0.8.30`** (source updated through **`0.8.35`** with new native CVs, large kernel-sum tables, and single-`MOLINKForce` composite merging). A preprint manuscript covering DHFR, SERT OPES, and the PTP1B complexity ladder, kernel rework, mature-bias boundary optimization, and 900 ns three-arm sampling is being finalized for release.

## License

MIT — see [LICENSE](LICENSE).
