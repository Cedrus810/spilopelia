"""B-V4 (1D unchanged): the A-V3 strict 1D eABF run (tests/eabf/test_eabf_runner.py `ref` fixture: analytic double
well, Reference, 1000 steps, Sidecar strict) with the code before the 2D change (src_before/: the 2026-11-03 tree
with spec/bias.py, sidecar/methods/eabf.py, runtime/openmm_torchforce.py as they were before) and after (src/).
Usage: OM_SRC=<src dir> PYTHONPATH=tests:tests/eabf:tests/metad python regress_1d.py <outdir>; then compare the two outdirs (colvar.dat,
bias_versions.jsonl steps / versions, final positions and velocities)."""
import os
import sys

import numpy as np

import conftest  # noqa: F401  (puts <root>/src first on sys.path)
SRC = os.path.abspath(os.environ["OM_SRC"])
sys.path.insert(0, SRC)                            # before any om_sampling import: this tree wins
from test_eabf_runner import _cfg, _setup, N, CK, TOTAL  # noqa: E402
from test_metad_nonperiodic import _final  # noqa: E402


def main(d):
    import shutil
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    import om_sampling
    shutil.rmtree(d, ignore_errors=True)
    remove_workdir(default_workdir(os.path.join(d, "sidecar")))
    cfg = _cfg()
    pa, ea, ctx = _setup(cfg)
    SidecarRunner(ctx, pa, N, d, run_id="S", checkpoint_every=CK, config=cfg, metad=ea).run(TOTAL)
    pos, vel = _final(ctx)
    np.savez(os.path.join(d, "final.npz"), pos=pos, vel=vel)
    print("om_sampling from", om_sampling.__file__)
    assert os.path.abspath(om_sampling.__file__).startswith(SRC + os.sep), (om_sampling.__file__, SRC)


if __name__ == "__main__":
    main(sys.argv[1])
