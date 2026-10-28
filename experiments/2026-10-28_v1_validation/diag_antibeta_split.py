"""Antibeta strand translation vs PLUMED when inter-chain strand pairs are split by the box: chain B of the synthetic
protein shifted by one box vector (+6 nm in x; the same configuration under PBC). Quantity: CV value (float64);
oracle: `plumed driver` on the same xyz frames. Compares the aligned implementation (translation only with
STRANDS_CUTOFF, as PLUMED) and the previous one (always translate, saved as *.before_align)."""
import importlib.util
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]
import protein_case
from om_sampling.backends.torch.cvset import CVSet
from om_sampling.cv.reference import evaluate
from om_sampling.diagnostics.plumed_driver import run_driver

from importlib.machinery import SourceFileLoader

spec = importlib.util.spec_from_file_location("om_sampling.cv.reference_old",
                                              os.path.join(HERE, "reference.py.before_align"),
                                              loader=SourceFileLoader("om_sampling.cv.reference_old",
                                                                      os.path.join(HERE, "reference.py.before_align")))
old = importlib.util.module_from_spec(spec)
old.__package__ = "om_sampling.cv"
spec.loader.exec_module(old)

pc = protein_case.load(n_frames=4)
cvs = [c for c in protein_case.resolved(pc) if c.kind == "antibetarmsd"]
chain_b = [a.index for a in list(pc.topology.chains())[1].atoms()]
for tag, frames in (("compact", pc.frames), ("chain B shifted +6 nm x", None)):
    if frames is None:
        frames = pc.frames.copy()
        frames[:, chain_b, 0] += 6.0
    pl = run_driver(os.path.join(HERE, "diag_antibeta_split", tag.split()[0]), frames, pc.box, pc.masses, cvs, [],
                    topology=pc.topology)
    fr = pl["frames"]
    new = np.array([list(evaluate(cvs, f, pc.box, pc.masses).values()) for f in fr])
    prev = np.array([list(old.evaluate(cvs, f, pc.box, pc.masses).values()) for f in fr])
    mod = CVSet(cvs, pc.masses, True)
    tor = np.array([mod(torch.tensor(f), torch.tensor(pc.box)).detach().numpy() for f in fr])
    print(f"== {tag}")
    for i, c in enumerate(cvs):
        p = c.parameters
        print(f"  {c.name:4s} type={p['type']:7s} style={p['style']:5s} cutoff={p.get('strands_cutoff', 0.0)}: "
              f"plumed {pl['cv'][:, i].max():.6f}  |numpy-plumed| {np.abs(new[:, i] - pl['cv'][:, i]).max():.1e}  "
              f"|torch-plumed| {np.abs(tor[:, i] - pl['cv'][:, i]).max():.1e}  "
              f"|previous-plumed| {np.abs(prev[:, i] - pl['cv'][:, i]).max():.1e}")
