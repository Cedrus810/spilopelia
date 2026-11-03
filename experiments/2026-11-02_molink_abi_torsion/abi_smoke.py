"""Smoke of the MOLINK ABI 0.1 layer (ost_torsion_abi.cu) through ctypes, playing the runtime's part:
create from the manifest (manifest.yaml serialized to JSON), bind_buffers before every enqueue (rule B1), globals in a
host double buffer filled per call (MERGE_KOKKOS_PLAN.md §3.8), enqueue on a stream.
  1. all 20 baseline frames x 2 global-parameter sets: equal bit for bit to calling the compute core directly, and the
     same parity numbers as parity.py against the baseline;
  2. error paths: enqueue without bind, binding consumed by enqueue, wrong globals size, host positions, missing
     globals, torsion atom out of range, wrong ABI version, manifest without torsions, wrong number of globals,
     unknown variant;
  3. a CUDA graph that captured enqueue keeps the globals of capture time (manifest: cuda_graph_invalidation).
torch only allocates device memory and provides streams / graph capture."""
import ctypes as C
import json
import os

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "2026-11-02_molink_parity_baseline")
ABI = 0x00010000
OK, INVALID, UNSUPPORTED, CONTRACT = 0, 1, 2, 3
LOC_DEVICE, LOC_HOST = 0, 1
READ, WRITE = 1, 2


class Desc(C.Structure):
    _fields_ = [("manifest_json", C.c_char_p), ("manifest_len", C.c_size_t), ("variant_id", C.c_char_p),
                ("abi_version", C.c_uint32)]


class Slot(C.Structure):
    _fields_ = [("name", C.c_char_p), ("ptr", C.c_void_p), ("nbytes", C.c_size_t), ("location", C.c_int),
                ("access", C.c_int)]


class Map(C.Structure):
    _fields_ = [("slots", C.POINTER(Slot)), ("n_slots", C.c_size_t)]


lib = C.CDLL(os.path.join(HERE, "libost_torsion_umbrella.so"))
for f, res, args in (("molink_module_create", C.c_int, [C.POINTER(Desc), C.POINTER(C.c_void_p)]),
                     ("molink_module_destroy", C.c_int, [C.c_void_p]),
                     ("molink_module_describe", C.c_char_p, [C.c_void_p]),
                     ("molink_module_bind_buffers", C.c_int, [C.c_void_p, C.POINTER(Map)]),
                     ("molink_module_select_variant", C.c_int, [C.c_void_p, C.c_char_p]),
                     ("molink_module_enqueue", C.c_int, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]),
                     ("molink_module_last_error", C.c_char_p, [C.c_void_p]),
                     ("ost_torsion_umbrella_enqueue", C.c_int, [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_int,
                                                                 C.POINTER(C.c_double), C.c_void_p, C.c_void_p,
                                                                 C.c_void_p, C.c_void_p])):
    getattr(lib, f).restype, getattr(lib, f).argtypes = res, args


def create(manifest: dict, abi=ABI, variant=b"native_cuda"):
    js = json.dumps(manifest).encode()
    d = Desc(js, len(js), variant, abi)
    h = C.c_void_p()
    return lib.molink_module_create(C.byref(d), C.byref(h)), h


def bind(h, slots):
    arr = (Slot * len(slots))(*[Slot(n.encode(), p, nb, loc, acc) for n, p, nb, loc, acc in slots])
    return lib.molink_module_bind_buffers(h, C.byref(Map(arr, len(slots))))


def main():
    manifest = yaml.safe_load(open(os.path.join(HERE, "manifest.yaml")))
    b = np.load(os.path.join(BASE, "baseline_dhfr_pp.npz"))
    pnames = [str(x) for x in b["param_names"]]
    order = ["us_kappa_phi", "us_kappa_psi", "us_at_phi", "us_at_psi"]
    nf, n = b["positions_nm"].shape[:2]
    dev, stream = torch.device("cuda"), torch.cuda.Stream()
    pos = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    fo = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    eo = torch.zeros(1, dtype=torch.float64, device=dev)
    co = torch.zeros(2, dtype=torch.float64, device=dev)
    fo2, eo2, co2 = torch.zeros_like(fo), torch.zeros_like(eo), torch.zeros_like(co)
    gl = np.zeros(4, dtype=np.float64)                 # the runtime's host globals buffer
    gptr = gl.ctypes.data
    atoms = np.array(manifest["torsions"], dtype=np.int32).ravel()

    def slots(globals_nbytes=32, pos_loc=LOC_DEVICE, with_globals=True):
        s = [("positions", pos.data_ptr(), 12 * n, pos_loc, READ), ("forces", fo.data_ptr(), 12 * n, LOC_DEVICE, WRITE),
             ("energy", eo.data_ptr(), 8, LOC_DEVICE, WRITE), ("cv_values", co.data_ptr(), 16, LOC_DEVICE, WRITE),
             ("box", pos.data_ptr(), 36, LOC_DEVICE, READ)]                          # an unused runtime buffer
        if with_globals:
            s.append(("globals", gptr, globals_nbytes, LOC_HOST, READ))
        return s

    rc, h = create(manifest)
    assert rc == OK, rc
    describe = lib.molink_module_describe(h).decode()
    res = {"describe": json.loads(describe)}

    E = np.zeros((2, nf)); F = np.zeros((2, nf, n, 3)); bitwise_vs_core = True
    for i in range(2):
        gl[:] = [float(b["param_values"][i][pnames.index(k)]) for k in order]
        for f in range(nf):
            pos.copy_(torch.tensor(b["positions_nm"][f].astype(np.float32).ravel(), device=dev))
            assert bind(h, slots()) == OK, lib.molink_module_last_error(h)
            assert lib.molink_module_enqueue(h, C.c_void_p(stream.cuda_stream), None, 0, None) == OK, \
                lib.molink_module_last_error(h)
            rc2 = lib.ost_torsion_umbrella_enqueue(pos.data_ptr(), n, atoms.ctypes.data_as(C.POINTER(C.c_int)), 2,
                                                   gl.ctypes.data_as(C.POINTER(C.c_double)), fo2.data_ptr(),
                                                   eo2.data_ptr(), co2.data_ptr(), C.c_void_p(stream.cuda_stream))
            assert rc2 == 0
            stream.synchronize()
            bitwise_vs_core &= bool(torch.equal(fo, fo2) and torch.equal(eo, eo2) and torch.equal(co, co2))
            E[i, f], F[i, f] = float(eo[0]), fo.cpu().numpy().astype(np.float64).reshape(n, 3)
    res["abi_equals_core_bitwise"] = bitwise_vs_core
    res["energy_vs_torch_double_max_kJmol"] = float(np.abs(E - b["energy_double"]).max())
    res["forces_vs_torch_double_max_kJmolnm"] = float(np.abs(F - b["forces_double"]).max())
    res["forces_vs_torch_mixed_max_kJmolnm"] = float(np.abs(F - b["forces_mixed"]).max())

    # error paths
    cases = {}
    st = C.c_void_p(stream.cuda_stream)
    cases["enqueue_without_bind"] = (lib.molink_module_enqueue(h, st, None, 0, None), CONTRACT)
    bind(h, slots()); lib.molink_module_enqueue(h, st, None, 0, None)
    cases["binding_consumed"] = (lib.molink_module_enqueue(h, st, None, 0, None), CONTRACT)
    cases["globals_wrong_size"] = (bind(h, slots(globals_nbytes=24)), INVALID)
    cases["positions_on_host"] = (bind(h, slots(pos_loc=LOC_HOST)), INVALID)
    cases["globals_missing"] = (bind(h, slots(with_globals=False)), INVALID)
    cases["variant_unknown"] = (lib.molink_module_select_variant(h, b"cpu_vectorized"), UNSUPPORTED)
    msgs = {}
    bind(h, slots(globals_nbytes=24)); msgs["globals_wrong_size"] = lib.molink_module_last_error(h).decode()
    bad = dict(manifest, torsions=[[0, 1, 2, n + 5], manifest["torsions"][1]])   # create cannot know N; bind can
    rc, h2 = create(bad)
    assert rc == OK and h2.value, rc
    cases["atom_out_of_range"] = (bind(h2, slots()), INVALID)
    msgs["atom_out_of_range"] = lib.molink_module_last_error(h2).decode()
    lib.molink_module_destroy(h2)
    cases["abi_version_wrong"] = (create(manifest, abi=0x00020000)[0], INVALID)
    cases["manifest_no_torsions"] = (create({k: v for k, v in manifest.items() if k != "torsions"})[0], INVALID)
    cases["globals_count_wrong"] = (create(dict(manifest, globals=["k"]))[0], INVALID)
    res["error_paths"] = {k: {"got": int(g), "expected": e, "ok": int(g) == e} for k, (g, e) in cases.items()}
    res["error_messages"] = msgs

    # CUDA graph capture freezes the globals of capture time
    gl[:] = [200.0, 150.0, -1.2, 2.9]
    pos.copy_(torch.tensor(b["positions_nm"][0].astype(np.float32).ravel(), device=dev))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        bind(h, slots())
        rc_cap = lib.molink_module_enqueue(h, C.c_void_p(torch.cuda.current_stream().cuda_stream), None, 0, None)
    torch.cuda.synchronize()
    gl[:] = [300.0, 100.0, 0.5, -0.5]            # change after capture
    g.replay()
    torch.cuda.synchronize()
    res["graph_capture"] = {"enqueue_rc": int(rc_cap), "replay_energy": float(eo[0]),
                            "energy_P0": float(b["energy_double"][0, 0]), "energy_P1": float(b["energy_double"][1, 0]),
                            "replay_uses_capture_time_globals": bool(abs(float(eo[0]) - b["energy_double"][0, 0]) < 1e-2)}
    lib.molink_module_destroy(h)
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "abi_smoke.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
