"""Trajectory frames written at segment boundaries (run.trajectory, 2026-11-02; contract §3, protocol §6).

DCD in the CHARMM layout that openmm.app.DCDFile writes (little endian, header byte for byte the same; coordinates in
Angstrom as float32, unit cell as lengths in Angstrom and angle cosines), so MDTraj / MDAnalysis / VMD read it like an
OpenMM DCDReporter file. Written here instead of with DCDFile for two reasons: frames come as numpy arrays (DCDFile
converts atom by atom in Python), and a resume must cut the file back to the checkpoint (frames are fixed-size, so
that is a truncate plus two header fields, like colvar.dat rows).

Frame k is the state at step first_step + k * interval; the header keeps first_step, interval, the frame count and
the step of the last frame (offsets 8 / 12 / 16 / 20, as DCDFile).
"""
from __future__ import annotations

import os
import struct
import time

import numpy as np

AKMA_PS = 0.04888821      # openmm.app.DCDFile: dt in AKMA time units


def _header(n_atoms: int, periodic: bool, first_step: int, interval: int, dt_ps: float) -> bytes:
    """openmm.app.DCDFile.__init__ (OpenMM 8.5), with the frame count 0."""
    h = struct.pack('<i4c9if', 84, b'C', b'O', b'R', b'D', 0, first_step, interval, 0, 0, 0, 0, 0, 0,
                    dt_ps / AKMA_PS)
    h += struct.pack('<13i', 1 if periodic else 0, 0, 0, 0, 0, 0, 0, 0, 0, 24, 84, 164, 2)
    h += struct.pack('<80s', b'Created by OpenMM')
    h += struct.pack('<80s', b'Created ' + time.asctime(time.localtime(time.time())).encode('ascii'))
    h += struct.pack('<4i', 164, 4, n_atoms, 4)
    return h


HEADER_BYTES = len(_header(1, True, 0, 1, 0.002))


def frame_bytes(n_atoms: int, periodic: bool) -> int:
    return (56 if periodic else 0) + 3 * (8 + 4 * n_atoms)


class DCDTrajectory:
    """One DCD file of fixed-size frames: start() creates it, resume() reopens it cut back to a step, write() appends."""

    def __init__(self, path: str, n_atoms: int, periodic: bool, interval: int, dt_ps: float):
        self.path, self.n_atoms, self.periodic = path, int(n_atoms), bool(periodic)
        self.interval, self.dt_ps = int(interval), float(dt_ps)
        self.fh, self.first_step, self.count = None, None, 0

    def start(self, first_step: int) -> None:
        self.close()
        self.first_step, self.count = int(first_step), 0
        self.fh = open(self.path, "w+b")
        self.fh.write(_header(self.n_atoms, self.periodic, self.first_step, self.interval, self.dt_ps))
        self.fh.flush()

    def resume(self, step: int) -> bool:
        """Reopen the file keeping the frames at steps <= step (and only complete ones). False if there is no file
        or its layout differs (atom count, box flag, interval): the caller then starts another file."""
        self.close()
        if not os.path.exists(self.path) or os.path.getsize(self.path) < HEADER_BYTES:
            return False
        fh = open(self.path, "r+b")
        h = fh.read(HEADER_BYTES)
        _, first_step, interval = struct.unpack('<3i', h[8:20])
        boxflag = struct.unpack('<i', h[48:52])[0]
        natoms = struct.unpack('<i', h[-8:-4])[0]
        if h[4:8] != b'CORD' or natoms != self.n_atoms or interval != self.interval or bool(boxflag) != self.periodic:
            fh.close()
            return False
        fb = frame_bytes(self.n_atoms, self.periodic)
        complete = (os.path.getsize(self.path) - HEADER_BYTES) // fb
        upto = (step - first_step) // interval + 1 if step >= first_step else 0
        self.count = int(max(0, min(complete, upto)))
        self.first_step = first_step
        fh.truncate(HEADER_BYTES + self.count * fb)
        self.fh = fh
        self._update_header()
        return True

    def next_step(self) -> int:
        return self.first_step + self.count * self.interval

    def write(self, step: int, positions_nm: np.ndarray, box_nm: np.ndarray | None) -> None:
        if step != self.next_step():
            raise RuntimeError(f"{self.path}: frame for step {step}, but the next frame is due at {self.next_step()}")
        x = np.asarray(positions_nm, dtype=np.float64)
        if x.shape != (self.n_atoms, 3):
            raise ValueError(f"{self.path}: {x.shape} positions for {self.n_atoms} atoms")
        if not np.isfinite(x).all():
            raise ValueError(f"{self.path}: non-finite positions at step {step}")
        fh = self.fh
        fh.seek(0, os.SEEK_END)
        if self.periodic:
            a, b, c = (np.asarray(v, dtype=np.float64) for v in box_nm)
            la, lb, lc = (float(np.linalg.norm(v)) for v in (a, b, c))
            cos_ab, cos_ac, cos_bc = (float(np.dot(a, b) / (la * lb)), float(np.dot(a, c) / (la * lc)),
                                      float(np.dot(b, c) / (lb * lc)))
            # DCDFile: a, sin(pi/2 - gamma) = cos(gamma), b, cos(beta), cos(alpha), c; gamma = (a, b), beta = (a, c)
            fh.write(struct.pack('<i6di', 48, 10 * la, cos_ab, 10 * lb, cos_ac, cos_bc, 10 * lc, 48))
        rec = struct.pack('<i', 4 * self.n_atoms)
        for i in range(3):
            fh.write(rec)
            fh.write(np.ascontiguousarray(10.0 * x[:, i], dtype='<f4').tobytes())
            fh.write(rec)
        self.count += 1
        self._update_header()

    def _update_header(self) -> None:
        last = self.first_step + (self.count - 1) * self.interval if self.count else 0
        self.fh.seek(8)
        self.fh.write(struct.pack('<i', self.count))
        self.fh.seek(20)
        self.fh.write(struct.pack('<i', last))
        self.fh.flush()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
