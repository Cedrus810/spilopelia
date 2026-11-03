"""Parity of the standalone CUDA torsion-umbrella module (libost_torsion_umbrella.so) against the openmm-ES baseline
(experiments/2026-11-02_molink_parity_baseline: DHFR path A phi/psi, 20 frames, two global-parameter sets).

Input as MOLINK's C-ABI backend hands it: float32 system-order positions (the frames cast to float32). Same quantities
as the baseline: CV values vs the numpy float64 reference; bias energy and forces vs TorchForce on CUDA double. The
TorchForce leg's own mixed-vs-double difference is printed next to them as the noise scale (no pass/fail threshold).
torch is used here only to allocate device memory and get a stream; the module does not use it.

    python parity.py
"""
import ctypes
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "2026-11-02_molink_parity_baseline")


def main():
    b = np.load(os.path.join(BASE, "baseline_dhfr_pp.npz"))
    summ = json.load(open(os.path.join(BASE, "baseline_summary.json")))
    names = [str(x) for x in b["cv_names"]]
    atoms = np.array([summ["cv_atoms"][n] for n in names], dtype=np.int32).ravel()
    pnames = [str(x) for x in b["param_names"]]
    order = [f"us_kappa_{n}" for n in names] + [f"us_at_{n}" for n in names]
    lib = ctypes.CDLL(os.path.join(HERE, "libost_torsion_umbrella.so"))
    fn = lib.ost_torsion_umbrella_enqueue
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                   ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    pos_all = b["positions_nm"]
    nf, n = pos_all.shape[0], pos_all.shape[1]
    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    forces = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    energy = torch.zeros(1, dtype=torch.float64, device=dev)
    cv = torch.zeros(len(names), dtype=torch.float64, device=dev)
    atoms_c = atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    def call(pos32, g):
        gl = np.array(g, dtype=np.float64)
        with torch.cuda.stream(stream):
            rc = fn(pos32.data_ptr(), n, atoms_c, len(names), gl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    forces.data_ptr(), energy.data_ptr(), cv.data_ptr(), ctypes.c_void_p(stream.cuda_stream))
        if rc != 0:
            raise RuntimeError(f"module returned {rc}")
        stream.synchronize()
        return (forces.cpu().numpy().astype(np.float64).reshape(n, 3), float(energy.cpu()[0]),
                cv.cpu().numpy().copy())

    E = np.zeros((2, nf))
    Fm = np.zeros((2, nf, n, 3))
    CV = np.zeros((nf, len(names)))
    repeat_bitwise = True
    for i in range(2):
        g = [float(b["param_values"][i][pnames.index(k)]) for k in order]
        for f in range(nf):
            pos32 = torch.tensor(pos_all[f].astype(np.float32).ravel(), device=dev)
            Fm[i, f], E[i, f], c = call(pos32, g)
            CV[f] = c
            F2, E2, c2 = call(pos32, g)
            repeat_bitwise &= bool(np.array_equal(F2, Fm[i, f]) and E2 == E[i, f] and np.array_equal(c2, c))
    off = np.ones(n, bool)
    off[sorted(set(atoms.tolist()))] = False
    ed, fd, em, fmx = b["energy_double"], b["forces_double"], b["energy_mixed"], b["forces_mixed"]
    wrap = lambda x: np.abs((x + np.pi) % (2 * np.pi) - np.pi)
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "cv_vs_numpy_max_rad": float(wrap(CV - b["cv_numpy"]).max()),
        "energy_vs_torch_double_max_kJmol": float(np.abs(E - ed).max()),
        "energy_torch_mixed_vs_double_max_kJmol": float(np.abs(em - ed).max()),
        "energy_vs_numpy_max_kJmol": float(np.abs(E - b["energy_numpy"]).max()),
        "forces_vs_torch_double_max_kJmolnm": float(np.abs(Fm - fd).max()),
        "forces_torch_mixed_vs_double_max_kJmolnm": float(np.abs(fmx - fd).max()),
        "forces_vs_torch_mixed_max_kJmolnm": float(np.abs(Fm - fmx).max()),
        "forces_max_abs_kJmolnm": float(np.abs(fd).max()),
        "forces_nonzero_outside_cv_atoms": int(np.count_nonzero(Fm[:, :, off])),
        "repeat_call_bitwise": repeat_bitwise,
        "frames": nf, "param_sets": 2,
    }
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "parity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
