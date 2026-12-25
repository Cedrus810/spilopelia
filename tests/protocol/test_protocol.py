"""Sidecar protocol (docs/protocol.md) with a real Sidecar subprocess and a fake MD (no GPU, no torch).

Exact checks (same inputs in the same seq order -> bitwise same float64 state, so no tolerance):
  * RESULTs only for samples flagged as update boundaries; schedule targets equal BiasSpec.scheduled_values (the
    Phase 1 local code); the probe method's targets equal values recomputed here from the samples sent;
  * duplicates are re-ACKed and not processed twice; a gap gives OUT_OF_ORDER; traffic before HELLO gives NEED_HELLO;
  * lost messages (MD -> Sidecar and Sidecar -> MD on a live session) are detected through PING/PONG and repaired;
  * kill + relaunch (owned and not owned by the client) + resync, and an MD restart while the Sidecar ran ahead, give
    samples/results/statistics identical to an uninterrupted run (probe method: depends on every sample and on its
    restored state);
  * negative controls: a replayed RESULT that differs raises SidecarStateConflict; wait_timeout_s raises SidecarTimeout;
    a sequence hole the MD cannot replay raises SidecarError (no resync loop).
Timing checks (lane independence): an injected delay of D = 2 s in one lane; the reply under test must come back in
less than D / 2. Basis: without independent threads the reply would wait the full D; a local IPC round trip is
~0.2 ms (dev host, measured 2026-10-16), so D / 2 leaves three orders of magnitude for scheduling noise.
"""


import json
import os
import shutil
import signal
import time

import pytest

from conftest import OUT

pytestmark = [pytest.mark.cpu, pytest.mark.crash]
N, STRIDE, D, TOTAL = 10, 2, 2.0, 200
BASE = os.path.join(OUT, "protocol")


def _cfg(method="schedule", inject=None):
    from om_sampling.spec import config_from_dict
    sc = {"method": method, "update_stride": STRIDE}
    if inject:
        sc["inject"] = inject
    return config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": [0, 1, 2, 3]},
                {"name": "d", "kind": "distance", "atoms": [0, 3]}],
        "biases": [{"name": "us", "kind": "harmonic", "cvs": ["phi", "d"], "kappa": [100.0, 200.0], "at": [0.0, 0.5],
                    "update_schedule": [{"step": 0, "at": [-1.0, 0.5]}, {"step": 200, "at": [1.0, 0.7]}]}],
        "sidecar": sc})


def _start(name, method="schedule", inject=None, owned=True, max_relaunches=3):
    from om_sampling.runtime.sidecar_client import SidecarClient
    from om_sampling.sidecar.process import SidecarProcess
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    out = os.path.join(BASE, name)
    shutil.rmtree(out, ignore_errors=True)
    remove_workdir(default_workdir(out))  # /dev/shm work dir of an earlier killed run
    cfg = _cfg(method, inject)
    ep = f"ipc://@om_es_test/{name}/{os.getpid()}"
    proc = SidecarProcess(cfg, out, ep, run_id=name)
    logs = []
    client = SidecarClient(ep, name, cv_names=["phi", "d"], segment_steps=N, update_stride=STRIDE, method=method,
                           biases=[b.to_dict() for b in cfg.biases], process=proc if owned else None,
                           max_relaunches=max_relaunches, log=logs.append)
    if not owned:
        proc.launch()
    return cfg, proc, client, out, logs


def _cv(step):  # deterministic, irregular sample values
    return [((step * 0.37) % 6.0) - 3.0, 0.5 + 0.001 * ((step * 7) % 13)]


def _upd(step):  # MD rule: start, then every STRIDE-th segment (steps are multiples of N here)
    return step == 0 or (step // N) % STRIDE == 0


def _sample(client, step):
    from om_sampling.transport import protocol as P
    return client.send(P.CV_SAMPLE, step, sim_time_ps=step * 0.002, bias_version_used=0, cv=_cv(step),
                       cv_units=["rad", "nm"], initial=step == 0, update=_upd(step))


def _checkpoint(client, step):
    from om_sampling.transport import protocol as P
    client.send(P.CHECKPOINT, step)
    client.wait(lambda: step in client.done, f"DONE {step}", want=("done", step))


def _result(client, step):
    client.wait(lambda: step in client.results, f"RESULT {step}", want=("result", step))


def _drive(client, upto, start=0, ckpt_every=40, hook=None):
    for s in range(start, upto + 1, N):
        _sample(client, s)
        if hook:
            hook(s)
        if _upd(s):
            _result(client, s)
        if s and s % ckpt_every == 0:
            _checkpoint(client, s)


def _close(client, proc):
    client.bye()
    proc.stop()
    client.close()


def _read(out, f):
    return open(os.path.join(out, f)).read()


def _rm_work(out):
    """Killed Sidecars leave their /dev/shm work dir (a clean BYE removes it)."""
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    remove_workdir(default_workdir(out))


def _live(out, f):
    """A log while the Sidecar runs: the work-directory copy (the durable mirror lags by up to mirror_every_s)."""
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    return os.path.join(default_workdir(out), f)


def _same(a, b, what):
    for f in ("samples.jsonl", "results.jsonl"):
        assert _read(a, f) == _read(b, f), (what, f)
    sa, sb = json.load(open(os.path.join(a, "stats.json"))), json.load(open(os.path.join(b, "stats.json")))
    assert sa == sb, what


@pytest.fixture(scope="module")
def probe_ref():
    """Uninterrupted probe run 0..TOTAL; its RESULTs are checked against values recomputed from the samples."""
    _, proc, client, out, _ = _start("probeA", method="probe")
    client.open()
    _drive(client, TOTAL)
    _close(client, proc)
    count, total = 0, 0.0
    expect = {}
    for s in range(0, TOTAL + 1, N):
        count += 1
        total += _cv(s)[0]
        if _upd(s):
            expect[s] = {"probe_phi": _cv(s)[0], "probe_d": _cv(s)[1], "probe_count": float(count), "probe_sum": total}
    got = {r["step"]: r["parameters"] for r in map(json.loads, open(os.path.join(out, "results.jsonl")))}
    assert got == expect
    print(f"\n  probe reference: {len(got)} RESULTs equal the values recomputed from the samples")
    return out


def test_schema():
    from om_sampling.transport import protocol as P
    m = P.make(P.CV_SAMPLE, "r", 0, 123, 1, 10, sim_time_ps=0.02, bias_version_used=0, cv=[1.0], cv_units=["nm"],
               initial=False, update=True)
    assert P.decode(P.encode(m)) == m
    bad = [dict(m, protocol="esc.v0"), dict(m, seq=None), {k: v for k, v in m.items() if k != "update"},
           P.make(P.PING, "r", 0, 1, sent_seq=0) | {"seq": 3}, dict(m, message="NOPE")]
    for b in bad:
        with pytest.raises(P.ProtocolError):
            P.validate(b)
    with pytest.raises(P.ProtocolError):
        P.decode(b"not json")
    with pytest.raises(ValueError):  # NaN is not JSON
        P.encode(dict(m, cv=[float("nan")]))
    print("  schema: round trip ok, 6 malformed messages rejected, NaN refused")


def test_table_frames():
    """2026-11-05 (protocol.md §1 Framing): 1-D float tables in RESULT.parameters / READY.target ride in raw float64
    frames; scalars and other messages stay plain JSON. 2026-11-27 (docs/design_boundary_binary.md C1): decode gives
    the tables back as float64 ndarrays with the identical doubles (was: Python lists)."""
    import json
    import numpy as np
    from om_sampling.transport import protocol as P
    rng = np.random.default_rng(5)
    tab = (rng.standard_normal(1001) * 1e3).tolist() + [5e-324, -0.0, 1.7976931348623157e308]
    m = P.make(P.RESULT, "r", 0, 1, step=500, sample_seq=2, update_id=3, incarnation=1, summary={"hills": 4},
               parameters={"mtd": tab, "k_phi": 2.5, "other": list(reversed(tab))})
    f = P.encode(m)
    assert len(f) == 3 and len(f[1]) == 8 * len(tab), [len(x) for x in f]
    back = P.decode(f)
    assert P.same_value(back, m) and back["parameters"]["mtd"].dtype == np.float64
    assert [float(x).hex() for x in back["parameters"]["mtd"]] == [x.hex() for x in tab]  # bitwise, incl. -0.0 / denormal
    r = P.make(P.READY, "r", 0, 1, resume_step=None, last_seq=0, update_id=0, target={"mtd": tab}, target_step=0,
               incarnation=1)
    assert len(P.encode(r)) == 2 and P.same_value(P.decode(P.encode(r)), r)
    r0 = dict(r, target=None)
    assert len(P.encode(r0)) == 1 and P.decode(P.encode(r0)) == r0
    s = P.make(P.CV_SAMPLE, "r", 0, 1, 1, 10, sim_time_ps=0.02, bias_version_used=0, cv=[1.0, 2.0], cv_units=["nm"] * 2,
               initial=False, update=True)
    assert len(P.encode(s)) == 1  # only RESULT / READY tables are framed
    assert P.decode(json.dumps(m).encode()) == m  # plain single-frame JSON (pending buffers of older runs) still decodes
    with pytest.raises(ValueError):
        P.encode(dict(m, parameters={"mtd": [1.0, float("inf")]}))
    for broken in ([f[0], f[1]], [f[0], f[1], f[2], f[2]], [f[0], f[1][:-3], f[2]]):
        with pytest.raises(P.ProtocolError):
            P.decode(broken)
    print("  table frames: bitwise round trip, scalars stay JSON, single frame still decodes, 3 broken framings refused")


def test_basic_dedup_loss_hole():
    from om_sampling.runtime.sidecar_client import SidecarError
    from om_sampling.transport import protocol as P
    from om_sampling.transport.zmq import DealerChannel
    cfg, proc, client, out, _ = _start("basic")
    proc.launch()
    raw = DealerChannel(client.chan.endpoint, "basic/0")
    raw.send(P.make(P.CV_SAMPLE, "basic", 0, 1, 1, 0, sim_time_ps=0.0, bias_version_used=0, cv=[0.0, 0.5],
                    cv_units=["rad", "nm"], initial=True, update=True))
    m = raw.recv(30000)
    assert m["message"] == P.ERROR and m["code"] == "NEED_HELLO", m
    raw.close()
    client.open()
    steps = list(range(0, 100 + 1, N))
    for s in steps:
        _sample(client, s)
    _result(client, 100)
    want = [s for s in steps if _upd(s)]
    assert sorted(client.results) == want, sorted(client.results)  # (the client prunes them at checkpoints)
    us = cfg.biases[0]
    for s in want:
        assert client.results[s]["parameters"] == us.scheduled_values(s)
    ids = [client.results[s]["update_id"] for s in want]
    assert ids == list(range(1, len(want) + 1)), ids  # the ramp changes the target at every update boundary
    _checkpoint(client, 100)

    real_handle = client._handle
    acks, dropped = [], []

    def handle(m):
        if m["message"] == P.ACK:
            acks.append(m["ack_seq"])
        if m["message"] == P.RESULT and m["step"] == 140 and not dropped:
            dropped.append(m["step"])  # lost on the way to the MD
            return
        real_handle(m)
    client._handle = handle
    # duplicate: resend sample 100 with its old seq -> re-ACKed, not processed (checked after the checkpoint at 140,
    # which needs both lanes to have passed it)
    seq100 = next(json.loads(l)["seq"] for l in open(_live(out, "samples.jsonl")) if json.loads(l)["step"] == 100)
    client.chan.send(P.make(P.CV_SAMPLE, "basic", 0, client.session, seq100, 100, sim_time_ps=0.2,
                            bias_version_used=0, cv=_cv(100), cv_units=["rad", "nm"], initial=False, update=True))
    # lost MD -> Sidecar on a live session: sample 120 never reaches the socket; the PONG to the next PING reports
    # received_seq < sent_seq -> resync -> replay
    _sample(client, 110)
    real_send = client.chan.send
    client.chan.send = lambda m: True
    _sample(client, 120)
    client.chan.send = real_send
    r0 = client.resyncs
    _result(client, 120)
    assert client.resyncs == r0 + 1
    # lost Sidecar -> MD: RESULT 140 dropped on arrival; the PONG after one that claims it was queued -> resync
    _sample(client, 130)
    _sample(client, 140)
    r1 = client.resyncs
    _result(client, 140)
    assert dropped == [140] and client.resyncs == r1 + 1
    _checkpoint(client, 140)
    client._handle = real_handle
    got = [json.loads(l)["step"] for l in open(_live(out, "samples.jsonl"))]
    assert got == list(range(0, 141, N)), got
    assert seq100 in acks
    # hole on the MD side (a seq that was never kept): replay cannot repair it -> SidecarError, no resync loop
    client.seq += 1
    _sample(client, 150)
    with pytest.raises(SidecarError, match="sequence hole"):
        client.wait(lambda: False, "error after a hole")
    print(f"  NEED_HELLO before HELLO; RESULTs at {want}; duplicate seq {seq100} re-ACKed, not reprocessed; lost "
          f"sample 120 -> PONG received_seq -> resync; lost RESULT 140 -> PONG claim -> resync; samples 0..140 each "
          f"once; MD-side hole -> SidecarError")
    proc.kill()
    client.close()
    _rm_work(out)


def test_kill_relaunch_owned(probe_ref):
    """Sidecar SIGKILLed after sample 130 (last checkpoint 120); the client relaunches it while waiting for RESULT 140
    and resyncs from checkpoint 120 with the pending samples replayed."""
    _, proc, client, out, _ = _start("killB", method="probe")
    client.open()

    def hook(s):
        if s == 130:
            proc.signal(signal.SIGKILL)
            proc.wait()
    _drive(client, TOTAL, hook=hook)
    assert client.relaunches == 1 and client.incarnation == 2, (client.relaunches, client.incarnation)
    _close(client, proc)
    _same(probe_ref, out, "owned kill")
    print(f"  owned: killed at 130, relaunched (incarnation {client.incarnation}), resync from checkpoint 120: "
          f"samples, results, statistics identical to the uninterrupted run")


def test_restart_not_owned(probe_ref):
    """Sidecar started elsewhere (the client has no process handle); it is killed and restarted by 'someone else'. The
    client learns of it only from the new incarnation (NEED_HELLO for the next message, or a PONG without session)."""
    _, proc, client, out, logs = _start("extB", method="probe", owned=False)
    client.open()

    def hook(s):
        if s == 130:
            proc.kill()
            proc.launch()
    _drive(client, TOTAL, hook=hook)
    _close(client, proc)
    how = [l for l in logs if "resync" in l]
    assert client.relaunches == 0 and client.resyncs >= 1 and client.incarnation == 2, (client.resyncs, how)
    _same(probe_ref, out, "not-owned restart")
    print(f"  not owned: restarted elsewhere at 130, {client.resyncs} resync(s) ({how[0].split(': ', 2)[-1][:70]}); "
          f"identical")


def test_rollback_after_md_restart(probe_ref):
    """MD 'crashes' after checkpoint 120 having sent samples up to 150; a new client resumes from checkpoint 120 with
    no pending messages and re-sends 130..200. The Sidecar process stays alive and has run ahead."""
    from om_sampling.runtime.sidecar_client import SidecarClient
    cfg, proc, client, out, logs = _start("mdB", method="probe")
    client.open()
    _drive(client, 150)
    assert client.sc_ckpt[0] == 120
    seq, state = client.sc_ckpt[1], client.sc_state  # what the MD checkpoint holds (esc.v2)
    client.close()
    c2 = SidecarClient(client.chan.endpoint, "mdB", cv_names=["phi", "d"], segment_steps=N, update_stride=STRIDE,
                       method="probe", biases=[b.to_dict() for b in cfg.biases], process=proc, log=logs.append)
    c2.open(resume_step=120, resume_seq=seq, resume_state=state)
    _drive(c2, TOTAL, start=130)
    _close(c2, proc)
    _same(probe_ref, out, "MD restart")
    print("  MD restart from checkpoint 120 while the sidecar ran ahead to 150: rolled back, identical")


def test_negative_controls():
    from om_sampling.runtime.sidecar_client import SidecarError, SidecarStateConflict, SidecarTimeout
    _, proc, client, out, _ = _start("neg", method="probe")
    client.open()
    _drive(client, 60)  # checkpoint at 40; RESULTs 0, 20, 40, 60 received
    # a replayed RESULT that differs from the first one -> SidecarStateConflict
    r60 = client.results[60]
    client.results[60] = dict(r60, parameters=dict(r60["parameters"], probe_sum=-1.0))
    client._resync("negative control")
    with pytest.raises(SidecarStateConflict, match="step 60"):
        client.wait(lambda: False, "replayed RESULT 60")
    client.results[60] = r60
    client._resync("after the conflict")
    client.wait(lambda: not client.awaiting_ready, "READY")
    # a paused Sidecar with wait_timeout_s set -> SidecarTimeout
    proc.signal(signal.SIGSTOP)
    client.wait_timeout_s = 1.0
    _sample(client, 70)
    _sample(client, 80)
    t = time.time()
    with pytest.raises(SidecarTimeout):
        client.wait(lambda: 80 in client.results, "RESULT 80 (paused)")
    waited = time.time() - t
    proc.signal(signal.SIGCONT)
    proc.kill()
    client.close()
    _rm_work(out)
    # a sidecar config that disagrees with the MD -> CONFIG_MISMATCH at HELLO
    cfg, p2, c2, _, _ = _start("neg2", method="probe")
    c2.biases = [dict(c2.biases[0], kappa=[1.0, 2.0])]
    with pytest.raises(SidecarError, match="CONFIG_MISMATCH"):
        c2.open()
    p2.kill()
    c2.close()
    _rm_work(os.path.join(BASE, "neg2"))
    print(f"  tampered replay -> SidecarStateConflict; paused sidecar + wait_timeout_s 1.0 -> SidecarTimeout after "
          f"{waited:.1f} s; different bias definitions -> CONFIG_MISMATCH")


def test_lane_independence():
    inject = {"delay": [{"lane": "method", "step": 40, "seconds": D}, {"lane": "analysis", "step": 60, "seconds": D}]}
    _, proc, client, out, _ = _start("lanes", inject=inject)
    client.open()
    _drive(client, 20)
    # method lane busy at 40: PING is still answered by the I/O thread
    _sample(client, 40)
    time.sleep(0.2)
    t = time.time()
    client._ping()
    client.wait(lambda: client.status is not None and client.status["sent_at"] > t, "PONG")
    pong = time.time() - t
    assert client.status["processing"]["method"] == 40, client.status
    _result(client, 40)
    _sample(client, 50)
    # analysis lane busy at 60: RESULT 60 comes from the method lane without waiting for it
    t = time.time()
    _sample(client, 60)
    _result(client, 60)
    res = time.time() - t
    _close(client, proc)
    print(f"  PONG while method lane sleeps {D} s: {pong * 1e3:.1f} ms; RESULT while analysis lane sleeps {D} s: "
          f"{res * 1e3:.1f} ms (limit {D / 2 * 1e3:.0f} ms)")
    assert pong < D / 2 and res < D / 2


def test_resume_with_changed_bias_refused():
    """The Sidecar state records the bias definitions it was built with (review P2-3): resuming it under a config with
    another bias definition (here kappa; for MetaD e.g. sigma, which would reinterpret the stored hills) -> CONFIG_MISMATCH,
    even when the MD and the Sidecar config agree with each other."""
    from om_sampling.runtime.sidecar_client import SidecarClient, SidecarError
    from om_sampling.sidecar.process import SidecarProcess
    from om_sampling.spec import config_from_dict
    _, proc, client, out, _ = _start("biaschg", method="probe")
    client.open()
    _drive(client, 50)  # checkpoint at 40
    step, seq, state = client.sc_ckpt[0], client.sc_ckpt[1], client.sc_state
    _close(client, proc)
    d = _cfg("probe").to_dict()
    d["biases"][0]["kappa"] = [101.0, 200.0]
    cfg2 = config_from_dict(d)
    ep = f"ipc://@om_es_test/biaschg2/{os.getpid()}"
    p2 = SidecarProcess(cfg2, out, ep, run_id="biaschg")
    c2 = SidecarClient(ep, "biaschg", cv_names=["phi", "d"], segment_steps=N, update_stride=STRIDE, method="probe",
                       biases=[b.to_dict() for b in cfg2.biases], process=p2)
    with pytest.raises(SidecarError, match="CONFIG_MISMATCH.*checkpointed state"):
        c2.open(resume_step=step, resume_seq=seq, resume_state=state)
    p2.kill()
    c2.close()
    _rm_work(out)
    print(f"  resume of the step-{step} state under a changed bias definition -> CONFIG_MISMATCH")
