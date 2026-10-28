"""Diagnostic for the A2 CUDA/double mismatch on the periodic synthetic protein: is each CV invariant when every atom
is wrapped into [0, L) independently (what the CUDA platform may hand to TorchForce for a bond-less system)?
Quantity: CV value (CVSet, float64, CPU) on the original frame vs the per-atom-wrapped frame; invariance -> ~eps."""
import os, sys
import numpy as np
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests")]
import protein_case
from om_sampling.backends.torch.cvset import CVSet
pc = protein_case.load(n_frames=6)
cvs = protein_case.resolved(pc)
m = CVSet(cvs, pc.masses, True)
box = torch.tensor(pc.box)
L = np.diag(pc.box)
worst = np.zeros(len(cvs))
for f in pc.frames:
    a = m(torch.tensor(f), box).detach().numpy()
    b = m(torch.tensor(f - np.floor(f / L) * L), box).detach().numpy()
    worst = np.maximum(worst, np.abs(a - b))
for c, w in zip(cvs, worst):
    print(f"{c.name:5s} {c.kind:13s} max|CV(orig) - CV(wrapped)| = {w:.2e}")
