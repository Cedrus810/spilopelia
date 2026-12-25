"""A walker process without an MD engine (T153): the message pattern of SidecarRunner with several walkers, the CV values of
test_multiwalker._cv, checkpoints as run_walkers expects them (state.json / state_<step>.json, the last two kept).
argv: walker endpoint resume_from outdir mode faults.json"""
import json
import os
import pickle
import signal
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import test_multiwalker as T  # noqa: E402
from om_sampling.transport import protocol as P  # noqa: E402

W, EP, RESUME, OUT, MODE = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
F = json.load(open(sys.argv[6]))
D = os.path.join(OUT, f"w{W}")


def once(name):
    """True the first time in the whole test, also across restarted processes"""
    try:
        os.close(os.open(os.path.join(OUT, f"fault_{name}_{W}"), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def save(step, seq, sc):
    with open(os.path.join(D, f"sc_{step}.pkl.tmp"), "wb") as fh:       # the Sidecar's state holds arrays
        pickle.dump(sc, fh)
    os.replace(os.path.join(D, f"sc_{step}.pkl.tmp"), os.path.join(D, f"sc_{step}.pkl"))
    for n in (f"state_{step}.json", "state.json"):
        with open(os.path.join(D, n + ".tmp"), "w") as fh:
            json.dump({"step": step, "seq": seq}, fh)
        os.replace(os.path.join(D, n + ".tmp"), os.path.join(D, n))
    old = sorted(int(f[6:-5]) for f in os.listdir(D) if f.startswith("state_") and f.endswith(".json"))[:-2]
    for s in old:
        os.remove(os.path.join(D, f"state_{s}.json"))


def main():
    c = T._client(EP, W, T._cfg(), [], MODE, shape={"checkpoint_every": T.CK // T.N, "start_step": 0, "total_steps": T.TOTAL})
    c.log = lambda m: print(m, flush=True)
    if RESUME == "None":
        save(0, 0, None)
        start = 0
        c.open()
    else:
        st = json.load(open(os.path.join(D, f"state_{RESUME}.json")))
        st["sc"] = pickle.load(open(os.path.join(D, f"sc_{RESUME}.pkl"), "rb"))
        for f in os.listdir(D):                                        # an abandoned timeline
            if f.startswith("state_") and f.endswith(".json") and int(f[6:-5]) > st["step"]:
                os.remove(os.path.join(D, f))
        save(st["step"], st["seq"], st["sc"])
        start = st["step"] + T.N if st["step"] else 0
        if st["sc"] is None:
            c.open()
        else:
            c.open(st["step"], st["seq"], st["seq"], (), resume_state=st["sc"])
    old = None                                                         # a RESULT of an earlier session, tampered with
    for s in range(start, T.TOTAL + 1, T.N):
        time.sleep(F.get("slow", {}).get(str(W), 0.0))
        if [W, s] in F.get("kill", []) and once("kill"):
            os.kill(os.getpid(), signal.SIGKILL)
        if W == 0 and s == F.get("kill_sidecar") and once("sidecar"):
            pid = [ln.split()[2] for ln in open(os.path.join(OUT, "pids.txt")) if "sidecar" in ln][-1]
            os.kill(int(pid), signal.SIGKILL)
        m = c.send(P.CV_SAMPLE, s, sim_time_ps=s * 0.002, bias_version_used=0, cv=T._cv(W, s), cv_units=["rad", "rad"],
                   initial=s == 0, update=T._upd(s))
        if [W, s] in F.get("duplicate", []):
            for _ in range(3):
                c.chan.send(m)
        if [W, s] in F.get("disconnect", []):                          # the connection is lost, the process lives
            c._resync("test: connection lost")
        if T._upd(s) and MODE == "strict":
            c.wait(lambda: s in c.results, f"RESULT {s}", want=("result", s))
        else:
            c.poll()
        if [W, s] in F.get("stale", []) and c.results:                 # an old table arrives late, from before a reconnect
            k = max(c.results)
            old = dict(c.results[k], message=P.RESULT, step=k, session=c.session, update_id=-1, parameters={"mtd": [0.0]})
            c._resync("test: reconnect before the old table arrives")
            c._handle(old)
            assert c.results[k]["update_id"] != -1, "a RESULT of an older session was taken"
            print("stale table ignored", flush=True)
        if s and s % T.CK == 0:
            q = c.send(P.CHECKPOINT, s)["seq"]
            c.wait(lambda: s in c.done, f"DONE {s}", want=("done", s))
            save(s, q, c.sc_state)
    c.bye()
    c.close(1000)


if __name__ == "__main__":
    main()
