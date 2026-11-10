# spilopelia

OpenMM enhanced-sampling runtime. CVs and biases are written in PyTorch and
executed on the GPU through `TorchForce`; a ZeroMQ sidecar process handles
hills, statistics, on-line training and multiple walkers. PLUMED is used only
as an offline numerical reference (`plumed driver`), never in the run path.

Spilopelia is the genus of the spotted dove (珠颈斑鸠, *Spilopelia chinensis*) —
same family (Columbidae) as the pigeon, but a faster bird.

- Python package: `om_sampling` (`src/om_sampling/`)
- Design basis: `OpenMM_ES_Plan_v0.3.md` (v0.2 is superseded, kept as history)
- Physics contract (CV/bias semantics, hill timing, multi-walker): `docs/physics_contract.md`
- MD ↔ sidecar protocol `esc.v2`: `docs/protocol.md`
- MOLINK CV family (coordination/contacts, α/β-RMSD / drmsd, hydration, a2 groups)
  runs in the CUDA backend (`ost_geom_bias` ≥ 0.3.0); background checkpoint writing is on
  by default; 2D-eABF FES sweeps and PLUMED-parity evidence under `experiments/`
- Current status: `docs/STATUS.md`; phase evidence under `experiments/`

License: MIT
