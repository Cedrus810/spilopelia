"""Module-level timing (performance-repair design §4.1 layer 1): the cost of "compute CV + bias + forces" itself, for
the same case (DHFR path A phi/psi, frame 0 of the parity baseline, global parameters P0), in one process:
  torch_eager : the TorchForce leg's module as the plugin runs it (frozen TorchScript on CUDA, float32 positions with
                requires_grad, forward, backward, grad clone + zero_), launched op by op;
  torch_graph : the same body captured in a CUDA graph and replayed (the plugin with useCUDAGraphs);
  ost_eager   : libost_torsion_umbrella.so (memset + one kernel), launched through ctypes;
  ost_graph   : the same two launches captured in a CUDA graph and replayed.
Per round K calls back to back on one stream; GPU time per call from CUDA events around the loop (includes GPU idle
while the host launches) and host wall time per call; 10 rounds in shuffled order; median + bootstrap 95 % CI.
NOT measured here: the plugin layers (TorchForce floor, MOLINKForce gather/scatter); this is not a per-step number.

    python bench_module.py
"""
import ctypes
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]
BASE = os.path.join(HERE, "..", "2026-11-02_molink_parity_baseline")
K, ROUNDS, WARM = 1000, 10, 50


def main():
    import openmm.app as app
    import openmm.unit as u
    import openmmtools
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec, CVSpec

    b = np.load(os.path.join(BASE, "baseline_dhfr_pp.npz"))
    summ = json.load(open(os.path.join(BASE, "baseline_summary.json")))
    data = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(data, "JAC.prmtop"))
    system = prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    mid = summ["residue"]
    cvs = [CVSpec("phi", "torsion", f"phi:{mid}", True, {}), CVSpec("psi", "torsion", f"psi:{mid}", True, {})]
    biases = [BiasSpec("us", "harmonic", ("phi", "psi"), {"kappa": [200.0, 150.0], "at": [-1.2, 2.9]})]
    pa = PathABias(cvs, biases, system, prm.topology, add_to_system=False)
    dev = torch.device("cuda")
    n = b["positions_nm"].shape[1]
    pos32 = b["positions_nm"][0].astype(np.float32)

    # ---- TorchForce leg body (CudaTorchKernels.cpp executeGraph, outputsForces = false)
    mod = torch.jit.freeze(pa.module.to(dev).eval())
    x = torch.tensor(pos32, device=dev, requires_grad=True)
    box = torch.tensor(b["box_nm"][0], dtype=torch.float32, device=dev)
    params = [torch.tensor([pa.initial_parameters[g]], dtype=torch.float32, device=dev) for g in pa.param_names]
    out_t = {}

    def torch_body():
        e = mod(x, box, *params)
        e.backward(None, False, False, [x])
        out_t["f"] = x.grad.clone()
        x.grad.zero_()
        out_t["e"] = e

    # ---- our module
    lib = ctypes.CDLL(os.path.join(HERE, "libost_torsion_umbrella.so"))
    fn = lib.ost_torsion_umbrella_enqueue
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                   ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    atoms = np.array([summ["cv_atoms"][c] for c in ("phi", "psi")], dtype=np.int32).ravel()
    gl = np.array([200.0, 150.0, -1.2, 2.9], dtype=np.float64)
    xp = torch.tensor(pos32.ravel(), device=dev)
    fo = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    eo = torch.zeros(1, dtype=torch.float64, device=dev)
    a_ptr, g_ptr = atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), gl.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def ost_body():
        rc = fn(xp.data_ptr(), n, a_ptr, 2, g_ptr, fo.data_ptr(), eo.data_ptr(), None,
                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(rc)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(WARM):
            torch_body()
            ost_body()
    torch.cuda.synchronize()
    graphs = {}
    for name, body in (("torch_graph", torch_body), ("ost_graph", ost_body)):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            body()
        graphs[name] = g
    torch.cuda.synchronize()
    # same work: energies and forces of both legs on this frame
    with torch.cuda.stream(stream):
        torch_body()
        ost_body()
    torch.cuda.synchronize()
    fdiff = float((out_t["f"].double().ravel() * -1 - fo.double()).abs().max())   # plugin: force = -grad
    ediff = float(abs(float(out_t["e"]) - float(eo[0])))

    runners = {"torch_eager": torch_body, "torch_graph": graphs["torch_graph"].replay,
               "ost_eager": ost_body, "ost_graph": graphs["ost_graph"].replay}
    gpu = {k: [] for k in runners}
    host = {k: [] for k in runners}
    rng = random.Random(20261102)
    for r in range(ROUNDS):
        order = list(runners)
        rng.shuffle(order)
        for k in order:
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                t0 = time.perf_counter()
                st.record(stream)
                for _ in range(K):
                    runners[k]()
                en.record(stream)
                t1 = time.perf_counter()
            torch.cuda.synchronize()
            gpu[k].append(1e3 * st.elapsed_time(en) / K)      # us per call
            host[k].append(1e6 * (t1 - t0) / K)
    boot = np.random.default_rng(20261102)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "atoms": n, "K": K, "rounds": ROUNDS,
           "same_work_check": {"energy_abs_diff_kJmol": ediff, "forces_max_abs_diff_kJmolnm": fdiff}, "per_call_us": {}}
    for k in runners:
        x_ = np.array(gpu[k])
        bs = [np.median(x_[boot.integers(0, len(x_), len(x_))]) for _ in range(2000)]
        res["per_call_us"][k] = {"gpu_median": float(np.median(x_)), "gpu_ci95": [float(np.percentile(bs, 2.5)),
                                 float(np.percentile(bs, 97.5))], "host_launch_median": float(np.median(host[k])),
                                 "gpu_rounds": [float(v) for v in x_]}
    print(json.dumps({k: (v if k != "per_call_us" else {kk: {q: w for q, w in vv.items() if q != "gpu_rounds"}
                                                          for kk, vv in v.items()}) for k, v in res.items()}, indent=1))
    json.dump(res, open(os.path.join(HERE, "bench_module.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
