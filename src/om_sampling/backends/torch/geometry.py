"""Batched TorchScript geometry (rows are vectors). Conventions: om_sampling.spec.cv."""
import torch


@torch.jit.script
def mic(d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """Minimum image of d (n, 3) for OpenMM reduced triclinic box vectors (rows a, b, c). Verified against numpy and
    native PBC CustomBondForce in NVT/NPT (experiments/2026-10-15_ala2_smoke, smoke 4)."""
    d = d - box[2] * torch.floor(d[:, 2:3] / box[2, 2] + 0.5)
    d = d - box[1] * torch.floor(d[:, 1:2] / box[1, 1] + 0.5)
    return d - box[0] * torch.floor(d[:, 0:1] / box[0, 0] + 0.5)


@torch.jit.script
def norm(v: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((v * v).sum(-1))


@torch.jit.script
def angle(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    """Angle between rows of r1 and r2 in [0, pi] (atan2 form, accurate near 0 and pi)."""
    return torch.atan2(norm(torch.linalg.cross(r1, r2, dim=-1)), (r1 * r2).sum(-1))


@torch.jit.script
def torsion(b0: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Dihedral from bond vectors b0 = p1-p0, b1 = p2-p1, b2 = p3-p2; (-pi, pi], PLUMED TORSION sign (checked in G0)."""
    n1 = torch.linalg.cross(b0, b1, dim=-1)
    n2 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.atan2(norm(b1) * (b0 * n2).sum(-1), (n1 * n2).sum(-1))


@torch.jit.script
def periodic_wrap(d: torch.Tensor, period: torch.Tensor) -> torch.Tensor:
    """Wrap d into [-period/2, period/2) where period > 0; unchanged where period == 0."""
    safe = torch.where(period > 0, period, torch.ones_like(period))
    return torch.where(period > 0, torch.remainder(d + 0.5 * safe, safe) - 0.5 * safe, d)
