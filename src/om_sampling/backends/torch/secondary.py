"""PLUMED ALPHARMSD / ANTIBETARMSD / PARABETARMSD in TorchScript (docs/cv_gyrate_position_secondary.md;
PARABETARMSD 2026-12-16, TODOLIST 1215 H98: antibeta's strand handling, two references, per segment the lower
RMSD = PLUMED LOWEST).

Every segment of one CV shares the ideal 30-atom reference hard-coded in PLUMED's AlphaRMSD.cpp /
AntibetaRMSD.cpp (Angstrom there; x0.1 -> nm here). The segment set is fixed at construction, so each step
computes all of them with fixed shapes: the segment preparation (ALPHARMSD chaining / ANTIBETARMSD strand
translation) and DRMSD are batched gather + elementwise ops, and OPTIMAL / SIMPLE reuses the quaternion +
lowest-eigenvector path of rmsd.py batched over segments (rmsd.segment_msd). float64 throughout, no host sync.
The switch is PLUMED RATIONAL s(q) = (1 - q^nn) / (1 - q^mm), q = (r - d_0) / r_0, with the removable
singularity at q = 1 replaced by PLUMED's second-order series (tools/SwitchingFunction.cpp doRational).
"""
import numpy as np
import torch

from ...cv.protein import ss_references
from .geometry import mic
from .rmsd import SQUARINGS, segment_msd


class SecondaryBlock(torch.nn.Module):
    """All segments of one alpharmsd / antibetarmsd / parabetarmsd CV; forward returns the scalar sum of switching functions."""

    def __init__(self, local_idx, kind, pbc: bool, cv_type: str, r0: float, d0: float, nn: int, mm: int,
                 bondlength: float, strands_cutoff: float):
        super().__init__()
        refs = ss_references(kind)
        self.two = len(refs) == 2
        ref, ref2 = refs[0], refs[-1]
        self.alpha = kind == "alpharmsd"
        self.pbc = pbc
        self.drmsd = cv_type == "drmsd"
        self.optimal = cv_type == "optimal"
        d = np.linalg.norm(ref[:, None] - ref[None, :], axis=-1)
        pairs = [(i, j) for i in range(30) for j in range(i + 1, 30) if d[i, j] > bondlength]
        self.register_buffer("idx", torch.tensor(np.asarray(local_idx, dtype=np.int64).reshape(-1, 30)))
        self.register_buffer("pair_i", torch.tensor([p[0] for p in pairs], dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor([p[1] for p in pairs], dtype=torch.long))
        self.register_buffer("pair_ref", torch.tensor([d[i, j] for i, j in pairs], dtype=torch.float64))
        self.register_buffer("ref", torch.tensor(ref - ref.mean(0), dtype=torch.float64))
        d2 = np.linalg.norm(ref2[:, None] - ref2[None, :], axis=-1)
        pairs2 = [(i, j) for i in range(30) for j in range(i + 1, 30) if d2[i, j] > bondlength]
        self.register_buffer("pair_i2", torch.tensor([p[0] for p in pairs2], dtype=torch.long))
        self.register_buffer("pair_j2", torch.tensor([p[1] for p in pairs2], dtype=torch.long))
        self.register_buffer("pair_ref2", torch.tensor([d2[i, j] for i, j in pairs2], dtype=torch.float64))
        self.register_buffer("ref2", torch.tensor(ref2 - ref2.mean(0), dtype=torch.float64))
        self.r0, self.d0, self.n_p, self.m_p = float(r0), float(d0), float(nn), float(mm)
        self.cut2 = float(strands_cutoff) ** 2          # 0 = off; PLUMED STRANDS_CUTOFF
        self.squarings = SQUARINGS

    def forward(self, x_all: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        n_seg = self.idx.shape[0]
        X = x_all.index_select(0, self.idx.reshape(-1)).to(torch.float64).reshape(n_seg, 30, 3)
        box = box.to(torch.float64)
        dca = X[:, 21] - X[:, 6]    # PLUMED CUTOFF_ATOMS=6,21: 0-based in the segment = the two strands' central CAs
        if self.alpha:
            if self.pbc:                                  # PLUMED chaining (as RMSD makeWhole)
                step = mic((X[:, 1:] - X[:, :-1]).reshape(-1, 3), box).reshape(n_seg, 29, 3)
                X = torch.cat([X[:, :1], X[:, :1] + torch.cumsum(step, 1)], 1)
        else:
            # strand translation (PLUMED align_strands), contract §1.3. Two deliberate deviations from PLUMED:
            # (1) ALWAYS applied. PLUMED shifts only with STRANDS_CUTOFF > 0 (otherwise its alignment atoms stay 0, 0
            #     and the shift is zero, SecondaryStructureRMSD.cpp:150-151, 306-314), so without a cutoff its value
            #     depends on the periodic image of the second strand. OpenMM hands TorchForce positions wrapped per
            #     molecule, i.e. each chain separately: inter-chain strand pairs get split, and PLUMED's rule would
            #     make energy and forces depend on that wrapping and jump when OpenMM rewraps a chain (measured
            #     2026-10-28: rel dF 3.4e-3 on a bonded two-chain protein on CUDA, 7.8e-12 with this rule). Identical
            #     to PLUMED whenever no strand pair is split, and always with STRANDS_CUTOFF > 0.
            # (2) The CA-CA vector is minimum-imaged only with pbc on: PLUMED images it even under NOPBC (it always
            #     has a box); a non-periodic System has none (zero box -> NaN), so NOPBC uses the coordinates as given.
            if self.pbc:
                dca = mic(dca, box)
            shift = X[:, 6] + dca - X[:, 21]
            X = torch.cat([X[:, :15], X[:, 15:] + shift.unsqueeze(1)], 1)
        if self.drmsd:
            d = X.index_select(1, self.pair_i) - X.index_select(1, self.pair_j)
            r = torch.sqrt((d * d).sum(-1))
            val = torch.sqrt(((r - self.pair_ref) ** 2).sum(-1) / float(self.pair_ref.shape[0]))
            if self.two:
                d = X.index_select(1, self.pair_i2) - X.index_select(1, self.pair_j2)
                r = torch.sqrt((d * d).sum(-1))
                val = torch.minimum(val, torch.sqrt(((r - self.pair_ref2) ** 2).sum(-1)
                                                    / float(self.pair_ref2.shape[0])))
        else:
            val = torch.sqrt(segment_msd(X, self.ref, self.optimal, self.squarings))
            if self.two:
                val = torch.minimum(val, torch.sqrt(segment_msd(X, self.ref2, self.optimal, self.squarings)))
        q = (val - self.d0) / self.r0
        # RATIONAL with the q = 1 removable singularity handled by PLUMED's second-order series
        x1 = q - 1.0
        pre_d = 0.5 * self.n_p * (self.n_p - self.m_p) / self.m_p
        pre_dd = (self.n_p * (self.m_p * self.m_p - 3.0 * self.m_p * (self.n_p - 1.0)
                  + self.n_p * (-3.0 + 2.0 * self.n_p))) / (6.0 * self.m_p)
        series = self.n_p / self.m_p + x1 * (pre_d + 0.5 * x1 * pre_dd)
        closed = (1.0 - torch.pow(q, self.n_p)) / (1.0 - torch.pow(q, self.m_p))
        sw = torch.where(x1.abs() < 1e-6, series, closed)
        if self.cut2 > 0.0:
            sw = torch.where((dca * dca).sum(-1) < self.cut2, sw, torch.zeros_like(sw))
        return sw.sum()
