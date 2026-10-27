"""run.trajectory (2026-11-02): DCD frames at segment boundaries through api.Job (CPU, Reference platform).

- frames are on the grid start + k * every_steps, readable by MDTraj's DCD reader, and their positions give the same
  CV as colvar.dat at that step (d1 from the frame, float32 Angstrom, vs the float64 readout);
- an unchanged resume, and a resume after a crash that left frames past the checkpoint, give a file equal byte for
  byte to the uninterrupted run (except the creation-time title, bytes 180-260 of the header);
- a resume with another layout continues in <stem>_from<step>.dcd and leaves the old file alone;
- the spec is validated (unknown keys, every_steps not a multiple of segment_steps, atom indices).
"""
import json
import os
import shutil

import numpy as np
import pytest

from test_api import POS, _cfg, _job, _raw

pytestmark = [pytest.mark.cpu]

TITLE = slice(180, 260)   # second header title: "Created <asctime>"


def _traj_raw(every=20, **traj):
    raw = _raw()
    raw["run"]["trajectory"] = {"every_steps": every, **traj}
    return raw


def _bytes(path):
    b = bytearray(open(path, "rb").read())
    b[TITLE] = b"\0" * (TITLE.stop - TITLE.start)
    return bytes(b)


def _read(path):
    from mdtraj.formats import DCDTrajectoryFile
    with DCDTrajectoryFile(path) as f:
        xyz, lengths, angles = f.read()
    return xyz, lengths, angles


def _colvar(d):
    rows = [l.split() for l in open(os.path.join(d, "colvar.dat")) if not l.startswith("#")]
    return {int(r[0]): [float(x) for x in r[3:]] for r in rows}


def test_frames_grid_and_content(tmp_path):
    d = str(tmp_path / "t")
    _job(_cfg(_traj_raw()), d).run(200)
    p = os.path.join(d, "trajectory.dcd")
    xyz, lengths, _ = _read(p)
    assert xyz.shape == (11, 3, 3)                    # steps 0, 20, ..., 200
    assert lengths is None                            # no periodic box in this System
    import struct
    head = open(p, "rb").read(24)
    assert struct.unpack("<4i", head[8:24]) == (11, 0, 20, 200)   # frames, first step, interval, last step
    col = _colvar(d)
    for k in range(11):
        x = xyz[k].astype(np.float64) / 10.0          # Angstrom -> nm
        d1 = np.linalg.norm(x[1] - x[0])
        assert abs(d1 - col[20 * k][0]) < 1e-6, (k, d1, col[20 * k][0])
    print(f"  11 frames on the 20-step grid; d1 from the frames vs colvar: max "
          f"{max(abs(np.linalg.norm(xyz[k, 1] - xyz[k, 0]) / 10 - col[20 * k][0]) for k in range(11)):.1e} nm")


def test_resume_and_crash_equal_uninterrupted(tmp_path):
    straight, resumed, crashed = (str(tmp_path / n) for n in ("straight", "resumed", "crashed"))
    _job(_cfg(_traj_raw()), straight).run(200)
    _job(_cfg(_traj_raw()), resumed).run(100)
    _job(_cfg(_traj_raw()), resumed).run(200)
    # crash after the checkpoint at 60 with rows and frames written up to 100: put back state.json + checkpoint_60
    _job(_cfg(_traj_raw()), crashed).run(60)
    snap = str(tmp_path / "snap60")
    shutil.copytree(crashed, snap)
    _job(_cfg(_traj_raw()), crashed).run(100)
    assert _read(os.path.join(crashed, "trajectory.dcd"))[0].shape[0] == 6
    for f in ("state.json", "checkpoint_60.chk"):
        shutil.copy(os.path.join(snap, f), os.path.join(crashed, f))
    os.remove(os.path.join(crashed, "checkpoint_100.chk"))
    _job(_cfg(_traj_raw()), crashed).run(200)
    ref = _bytes(os.path.join(straight, "trajectory.dcd"))
    for d in (resumed, crashed):
        assert _bytes(os.path.join(d, "trajectory.dcd")) == ref, d
        assert open(os.path.join(d, "colvar.dat")).read() == open(os.path.join(straight, "colvar.dat")).read()
    print("  resumed at 100 and crash-resumed from 60 (frames written to 100): DCD byte-equal to the straight run")


def test_layout_change_starts_new_file(tmp_path):
    d = str(tmp_path / "t")
    _job(_cfg(_traj_raw()), d).run(100)
    before = open(os.path.join(d, "trajectory.dcd"), "rb").read()
    _job(_cfg(_traj_raw(every=30)), d).run(200)
    assert open(os.path.join(d, "trajectory.dcd"), "rb").read() == before
    xyz, _, _ = _read(os.path.join(d, "trajectory_from100.dcd"))
    import struct
    head = open(os.path.join(d, "trajectory_from100.dcd"), "rb").read(24)
    assert struct.unpack("<4i", head[8:24]) == (3, 120, 30, 180)     # 120, 150, 180 on the grid 0 + 30 k
    assert xyz.shape == (3, 3, 3)


def test_atoms_subset_and_periodic_box(tmp_path):
    import openmm as mm
    from om_sampling.runtime.api import Job
    system = mm.System()
    for m in (0.0, 1.0, 1.0):
        system.addParticle(m)
    f = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    f.addParticle(1, [])
    f.addParticle(2, [])
    system.addForce(f)
    pbc = mm.CustomBondForce("0*r")               # makes the System periodic, no energy
    pbc.setUsesPeriodicBoundaryConditions(True)
    pbc.addBond(1, 2, [])
    system.addForce(pbc)
    box = [[3.0, 0, 0], [0, 3.5, 0], [0, 0, 4.0]]
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*r) for r in box))
    d = str(tmp_path / "t")
    Job.from_config(_cfg(_traj_raw(every=50, atoms=[2, 1])), system=system, positions=POS, box=box,
                    outdir=d).run(100)
    xyz, lengths, angles = _read(os.path.join(d, "trajectory.dcd"))
    assert xyz.shape == (3, 2, 3)
    np.testing.assert_allclose(lengths, [[30.0, 35.0, 40.0]] * 3, rtol=1e-6)
    np.testing.assert_allclose(angles, [[90.0, 90.0, 90.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(xyz[0] / 10.0, np.array(POS, dtype=float)[[2, 1]], atol=1e-6)


def test_spec_validation(tmp_path):
    for spec, match in (({"every_steps": 15}, "multiple of segment_steps"),
                        ({"every_steps": 20, "stride": 2}, "unknown keys"),
                        ({"every_steps": 20, "atoms": [0, 3]}, "distinct particle indices"),
                        ({"every_steps": 20, "file": "sub/t.dcd"}, "file name ending in .dcd")):
        raw = _raw()
        raw["run"]["trajectory"] = spec
        with pytest.raises(ValueError, match=match):
            _job(_cfg(raw), str(tmp_path / "bad")).run(20)
