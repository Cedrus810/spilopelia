"""Smoke of the aligned MOLINK ABI 0.1 layer (ost_torsion_abi.cu) through ctypes, playing the part of molink's generic
loader MOLINKForce("abi.module") (molink/docs/ABI_MODULE_LOADER_DESIGN.md §2.3 buffers, §2.4 create JSON):
  1. all 20 baseline frames x 2 global-parameter sets: equal bit for bit to the 2026-11-02 .so's compute core (same
     source), and the parity numbers against the baseline (same as 2026-11-02 abi_smoke.json);
  2. error paths, each checked for its error message (not only the status): create — ABI version, format version
     missing / wrong, n_atoms missing, config missing, config without torsions, torsion atom >= n_atoms, wrong number
     of globals, non-empty per_particle, unknown variant; bind / enqueue — enqueue without bind, binding consumed,
     positions not N atoms, globals size, positions on host, globals missing;
  3. a CUDA graph that captured enqueue keeps the globals of capture time (manifest: cuda_graph_invalidation).
After every create, molink's optional molink_module_create_error() (design §2.5) must return the same reason after a
failure and NULL after a success.
torch only allocates device memory and provides streams / graph capture."""
import ctypes as C
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "2026-11-02_molink_parity_baseline")
OLD = os.path.join(HERE, "..", "2026-11-02_molink_abi_torsion", "libost_torsion_umbrella.so")
ABI = 0x00010000
OK, INVALID, UNSUPPORTED, CONTRACT = 0, 1, 2, 3
LOC_DEVICE, LOC_HOST = 0, 1
READ, WRITE = 1, 2
GLOBALS = ["us_kappa_phi", "us_kappa_psi", "us_at_phi", "us_at_psi"]
SYMBOL_CHECKS = []


class Desc(C.Structure):
    _fields_ = [("manifest_json", C.c_char_p), ("manifest_len", C.c_size_t), ("variant_id", C.c_char_p),
                ("abi_version", C.c_uint32)]


class Slot(C.Structure):
    _fields_ = [("name", C.c_char_p), ("ptr", C.c_void_p), ("nbytes", C.c_size_t), ("location", C.c_int),
                ("access", C.c_int)]


class Map(C.Structure):
    _fields_ = [("slots", C.POINTER(Slot)), ("n_slots", C.c_size_t)]


CORE_ARGS = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_int, C.POINTER(C.c_double), C.c_void_p, C.c_void_p,
             C.c_void_p, C.c_void_p]
lib = C.CDLL(os.path.join(HERE, "libost_torsion_umbrella.so"))
for f, res, args in (("molink_module_create", C.c_int, [C.POINTER(Desc), C.POINTER(C.c_void_p)]),
                     ("molink_module_destroy", C.c_int, [C.c_void_p]),
                     ("molink_module_describe", C.c_char_p, [C.c_void_p]),
                     ("molink_module_bind_buffers", C.c_int, [C.c_void_p, C.POINTER(Map)]),
                     ("molink_module_select_variant", C.c_int, [C.c_void_p, C.c_char_p]),
                     ("molink_module_enqueue", C.c_int, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]),
                     ("molink_module_last_error", C.c_char_p, [C.c_void_p]),
                     ("ost_torsion_create_error", C.c_char_p, []),
                     ("molink_module_create_error", C.c_char_p, []),
                     ("ost_torsion_umbrella_enqueue", C.c_int, CORE_ARGS)):
    getattr(lib, f).restype, getattr(lib, f).argtypes = res, args
old = C.CDLL(OLD)                                    # RTLD_LOCAL: its symbols do not shadow the new library's
old.ost_torsion_umbrella_enqueue.restype, old.ost_torsion_umbrella_enqueue.argtypes = C.c_int, CORE_ARGS


def create_json(n_atoms, torsions, globals_=GLOBALS, fmt=1, per_particle=(), drop=()):
    """The §2.4 create JSON as MOLINK's runtime assembles it."""
    d = {"molink_abi_module": fmt, "n_atoms": n_atoms, "periodic": True, "globals": list(globals_),
         "per_particle": list(per_particle), "config": {"torsions": torsions}}
    return {k: v for k, v in d.items() if k not in drop}


def create(cj, abi=ABI, variant=b"native_cuda"):
    js = json.dumps(cj).encode()
    h = C.c_void_p()
    rc = lib.molink_module_create(C.byref(Desc(js, len(js), variant, abi)), C.byref(h))
    msg = lib.ost_torsion_create_error().decode()
    # molink's optional symbol (design §2.5): the same reason after a failure, NULL after a success
    sym = lib.molink_module_create_error()
    SYMBOL_CHECKS.append(sym is None if rc == OK else (sym is not None and sym.decode() == msg))
    return rc, h, msg


def bind(h, slots):
    arr = (Slot * len(slots))(*[Slot(n.encode(), p, nb, loc, acc) for n, p, nb, loc, acc in slots])
    return lib.molink_module_bind_buffers(h, C.byref(Map(arr, len(slots))))


def main():
    b = np.load(os.path.join(BASE, "baseline_dhfr_pp.npz"))
    summ = json.load(open(os.path.join(BASE, "baseline_summary.json")))
    torsions = [summ["cv_atoms"]["phi"], summ["cv_atoms"]["psi"]]
    pnames = [str(x) for x in b["param_names"]]
    nf, n = b["positions_nm"].shape[:2]
    dev, stream = torch.device("cuda"), torch.cuda.Stream()
    st = C.c_void_p(stream.cuda_stream)
    pos = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    fo = torch.zeros(3 * n, dtype=torch.float32, device=dev)
    eo = torch.zeros(1, dtype=torch.float64, device=dev)
    co = torch.zeros(2, dtype=torch.float64, device=dev)
    fo2, eo2, co2 = torch.zeros_like(fo), torch.zeros_like(eo), torch.zeros_like(co)
    gl = np.zeros(4, dtype=np.float64)                 # the runtime's host globals buffer
    gptr = gl.ctypes.data
    atoms = np.array(torsions, dtype=np.int32).ravel()

    def slots(pos_nbytes=12 * n, globals_nbytes=32, pos_loc=LOC_DEVICE, with_globals=True, with_cv=True):
        s = [("positions", pos.data_ptr(), pos_nbytes, pos_loc, READ),
             ("forces", fo.data_ptr(), 12 * n, LOC_DEVICE, WRITE),
             ("energy", eo.data_ptr(), 8, LOC_DEVICE, WRITE),
             ("box", gptr, 72, LOC_HOST, READ)]           # standard buffer the module does not use
        if with_cv:
            s.append(("cv_values", co.data_ptr(), 16, LOC_DEVICE, WRITE))
        if with_globals:
            s.append(("globals", gptr, globals_nbytes, LOC_HOST, READ))
        return s

    rc, h, msg = create(create_json(n, torsions))
    assert rc == OK, (rc, msg)
    res = {"describe": json.loads(lib.molink_module_describe(h).decode())}

    # 1. parity; the runtime never binds cv_values, so frame 0 of each set also runs without it
    E = np.zeros((2, nf)); F = np.zeros((2, nf, n, 3)); bitwise_vs_old_core = True; bitwise_without_cv = True
    for i in range(2):
        gl[:] = [float(b["param_values"][i][pnames.index(k)]) for k in GLOBALS]
        for f in range(nf):
            pos.copy_(torch.tensor(b["positions_nm"][f].astype(np.float32).ravel(), device=dev))
            assert bind(h, slots()) == OK, lib.molink_module_last_error(h)
            assert lib.molink_module_enqueue(h, st, None, 0, None) == OK, lib.molink_module_last_error(h)
            rc2 = old.ost_torsion_umbrella_enqueue(pos.data_ptr(), n, atoms.ctypes.data_as(C.POINTER(C.c_int)), 2,
                                                   gl.ctypes.data_as(C.POINTER(C.c_double)), fo2.data_ptr(),
                                                   eo2.data_ptr(), co2.data_ptr(), st)
            assert rc2 == 0
            stream.synchronize()
            bitwise_vs_old_core &= bool(torch.equal(fo, fo2) and torch.equal(eo, eo2) and torch.equal(co, co2))
            E[i, f], F[i, f] = float(eo[0]), fo.cpu().numpy().astype(np.float64).reshape(n, 3)
            if f == 0:
                fo.fill_(7.0)                          # the module must overwrite all 3N
                assert bind(h, slots(with_cv=False)) == OK, lib.molink_module_last_error(h)
                assert lib.molink_module_enqueue(h, st, None, 0, None) == OK, lib.molink_module_last_error(h)
                stream.synchronize()
                bitwise_without_cv &= bool(torch.equal(fo, fo2) and torch.equal(eo, eo2))
    res["abi_equals_old_core_bitwise"] = bitwise_vs_old_core
    res["without_cv_values_bitwise_and_all_3N_written"] = bitwise_without_cv
    res["energy_vs_torch_double_max_kJmol"] = float(np.abs(E - b["energy_double"]).max())
    res["forces_vs_torch_double_max_kJmolnm"] = float(np.abs(F - b["forces_double"]).max())
    res["forces_vs_torch_mixed_max_kJmolnm"] = float(np.abs(F - b["forces_mixed"]).max())
    np.savez_compressed(os.path.join(HERE, "abi_smoke_out.npz"), energy=E, forces=F)

    # 2. error paths: (status, expected status, message, expected substring)
    cases = {}

    def create_case(name, cj, want_msg, want=INVALID, **kw):
        rc, h2, m = create(cj, **kw)
        if rc == OK:
            lib.molink_module_destroy(h2)
        cases[name] = (rc, want, m, want_msg)

    create_case("abi_version_wrong", create_json(n, torsions), "ABI version", abi=0x00020000)
    create_case("format_missing", create_json(n, torsions, drop=("molink_abi_module",)), "molink_abi_module")
    create_case("format_wrong", create_json(n, torsions, fmt=2), "molink_abi_module")
    create_case("n_atoms_missing", create_json(n, torsions, drop=("n_atoms",)), "n_atoms")
    create_case("config_missing", create_json(n, torsions, drop=("config",)), "config")
    cj = create_json(n, torsions); cj["config"] = {"atoms": torsions}
    create_case("config_without_torsions", cj, "no \"torsions\"")
    create_case("atom_out_of_range", create_json(n, [[0, 1, 2, n + 5], torsions[1]]), f"torsion atom {n + 5} >= n_atoms {n}")
    create_case("globals_count_wrong", create_json(n, torsions, globals_=["k"]), "4 expected, got 1")
    create_case("per_particle_nonempty", create_json(n, torsions, per_particle=["x0"]), "no per-particle")
    create_case("variant_unknown", create_json(n, torsions), "only variant", want=UNSUPPORTED, variant=b"cpu_vectorized")
    # user config keys that look like runtime keys must not shadow them
    cj = create_json(n, torsions); cj["config"]["n_atoms"] = 1; cj["config"]["globals"] = []
    rc, h3, m = create(cj)
    cases["config_cannot_shadow_runtime_keys"] = (rc, OK, m, "")
    if rc == OK:
        lib.molink_module_destroy(h3)

    def bind_case(name, rc, want, want_msg):
        cases[name] = (rc, want, lib.molink_module_last_error(h).decode(), want_msg)

    bind_case("enqueue_without_bind", lib.molink_module_enqueue(h, st, None, 0, None), CONTRACT, "no active binding")
    bind(h, slots()); lib.molink_module_enqueue(h, st, None, 0, None)
    bind_case("binding_consumed", lib.molink_module_enqueue(h, st, None, 0, None), CONTRACT, "no active binding")
    bind_case("positions_not_n_atoms", bind(h, slots(pos_nbytes=12 * (n - 1))), INVALID, "n_atoms")
    bind_case("globals_wrong_size", bind(h, slots(globals_nbytes=24)), INVALID, "'globals' nbytes 24")
    bind_case("positions_on_host", bind(h, slots(pos_loc=LOC_HOST)), INVALID, "'positions' must be device")
    bind_case("globals_missing", bind(h, slots(with_globals=False)), INVALID, "incomplete")
    res["error_paths"] = {k: {"got": int(g), "expected": e, "message": m,
                              "ok": int(g) == e and want_msg in m} for k, (g, e, m, want_msg) in cases.items()}
    stream.synchronize()

    # 3. CUDA graph capture freezes the globals of capture time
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
    res["all_error_paths_ok"] = all(v["ok"] for v in res["error_paths"].values())
    res["molink_module_create_error"] = {"creates_checked": len(SYMBOL_CHECKS), "all_ok": all(SYMBOL_CHECKS)}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(HERE, "abi_smoke.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
