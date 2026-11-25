"""CPU check of the SteinhardtBlock value-only filter (docs/design_readout.md): scripted / frozen behaviour of
torch.is_grad_enabled(), filtered (no_grad) vs dense (enable_grad) values for q6 and local_q6 on random points in a box
(400 centres = neighbours: 159600 pairs > FILTER_MIN), with and without pbc; plus one config with a pair exactly at
the cutoff."""
import numpy as np
import torch

from om_sampling.backends.torch.steinhardt import FILTER_MIN, SteinhardtBlock

torch.set_num_threads(4)
rng = np.random.default_rng(3)
n = 400
L = 2.4
x = torch.tensor(rng.uniform(0.0, L, (n, 3)), dtype=torch.float64)
box = torch.eye(3, dtype=torch.float64) * L
idx = list(range(n))
for pbc in (True, False):
    for local in (None, (0.35, 6, 0.30, 0.42)):
        blk = SteinhardtBlock(idx, idx, idx, idx, 6, 0.30, 6, 0.35, 0.42, pbc, local)
        assert blk.filter and (local is None or blk.lfilter), (len(blk.pi), FILTER_MIN)
        sm = torch.jit.script(blk)
        fr = torch.jit.freeze(torch.jit.script(SteinhardtBlock(idx, idx, idx, idx, 6, 0.30, 6, 0.35, 0.42, pbc, local)).eval())
        with torch.no_grad():
            vf = sm(x, box).item()
            vff = fr(x, box).item()
        with torch.enable_grad():
            vd = sm(x, box).item()
            vfd = fr(x, box).item()
            xg = x.clone().requires_grad_(True)
            vg = sm(xg, box)
            vg.backward()
        print(f"pbc={pbc} local={local is not None}: filtered {vf!r} dense {vd!r} rel {abs(vf - vd) / abs(vd):.2e} | "
              f"frozen no_grad {vff!r} frozen grad {vfd!r} | grad-mode value == dense: {vg.item() == vd}")
# a pair exactly at the cutoff (r = 0.42 along x, both directions) plus the random cloud
y = x.clone()
y[1] = y[0] + torch.tensor([0.42, 0.0, 0.0], dtype=torch.float64)
blk = torch.jit.script(SteinhardtBlock(idx, idx, idx, idx, 6, 0.30, 6, 0.35, 0.42, False, None))
with torch.no_grad():
    a = blk(y, box).item()
with torch.enable_grad():
    b = blk(y, box).item()
print(f"at-cutoff frame: filtered {a!r} dense {b!r} rel {abs(a - b) / abs(b):.2e}")
