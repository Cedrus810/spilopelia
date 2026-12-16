"""CVs (and static bias energies) of a config evaluated on a trajectory after the fact, the om_sampling analogue of
`plumed driver` (2026-12-16, TODOLIST 1215 H53).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.driver CONFIG TRAJ [--top PDB] [--stride 1]
        [--out colvar.dat]

CONFIG: an api config; its system loader gives the System (masses, charges, periodicity) and topology, its cvs and
static biases are evaluated (TorchScript CVSet in float64 on the CPU: the run's own readout, PathABias.evaluate_cvs;
static biases by om_sampling.bias.reference.energy at their spec values). TRAJ: any format MDTraj reads (DCD from
run.trajectory, XTC, ...), with --top (default: the loader's topology, converted to an MDTraj topology); every frame
must hold all the System's atoms (a run.trajectory with an atom subset is refused by the atom-count check). Coordinates
in nm; the frame's unit cell as the box when the System is periodic. Output: colvar-style file (FIELDS frame <cvs>
[bias_kJmol]). Precision: a DCD stores float32 Angstrom, so values differ from the run's float64 readout by the
rounding of the coordinates. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys

import numpy as np


def run(config_path: str, traj: str, top: str | None = None, stride: int = 1, out: str | None = None) -> str:
    import mdtraj as md
    from ..bias.reference import energy
    from ..spec.bias import STATIC_KINDS
    from ..spec.config import load_config
    from .. runtime.api import Job
    from ..runtime.openmm_torchforce import PathABias
    cfg = load_config(config_path)
    cfg = dataclasses.replace(cfg, extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    job = Job.from_config(dataclasses.replace(cfg, biases=()), outdir=os.path.join(
        os.path.dirname(os.path.abspath(out or traj)), "_driver_job"))
    pa = PathABias(job.config.cvs, [], job.system, job.topology, cuda_graphs=False, readout_device="cpu",
                   add_to_system=False)
    if top is not None:
        t = md.load(traj, top=top, stride=stride)
    elif job.topology is not None:
        t = md.load(traj, top=md.Topology.from_openmm(job.topology), stride=stride)
    else:
        raise ValueError("driver: the loader has no topology; give --top")
    if t.n_atoms != job.system.getNumParticles():
        raise ValueError(f"driver: the trajectory has {t.n_atoms} atoms, the System {job.system.getNumParticles()} "
                         "(a run.trajectory with an atom subset cannot be driven)")
    biases = [b for b in cfg.biases if b.kind in STATIC_KINDS and b.kind != "abmd"]
    periods = {c.name: c.period for c in pa.cvs}
    path = out or os.path.splitext(traj)[0] + ".driver.dat"
    with open(path, "w") as fh:
        fh.write("#! FIELDS frame " + " ".join(pa.cv_names + (["bias_kJmol"] if biases else [])) + "\n")
        for k in range(t.n_frames):
            box = None
            if pa.use_pbc:
                if t.unitcell_vectors is None:
                    raise ValueError("driver: periodic System but the trajectory has no unit cell")
                box = np.asarray(t.unitcell_vectors[k], dtype=np.float64)
            s = pa.evaluate_cvs(np.asarray(t.xyz[k], dtype=np.float64), box)
            row = [float(v) for v in s]
            if biases:
                row.append(energy(biases, dict(zip(pa.cv_names, row)), periods))
            fh.write(f"{k * stride} " + " ".join(f"{v:.12e}" for v in row) + "\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("traj")
    ap.add_argument("--top", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    print(run(a.config, a.traj, a.top, a.stride, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
