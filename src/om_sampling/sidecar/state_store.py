"""Sidecar persistence (docs/protocol.md §4, §6; decision D3, design doc §0.1.1).

Two directories:
  * work directory (default under /dev/shm): the logs the lanes append to and the statistics file. Nothing here is on
    a synchronisation path's critical NFS write any more.
  * durable directory (the project output dir, NFS): config, incarnation counter, sidecar.log, pids, worker.out, and
    a mirror of every work-directory log. A background thread (LogMirror) copies new bytes every `every_s` seconds and
    once more at exit. A crash loses nothing that matters: the canonical state travels in CHECKPOINT_DONE and lives
    in the MD checkpoint (protocol esc.v2).
The Sidecar keeps no checkpoint files. The state it puts into CHECKPOINT_DONE records the line count of every log, so
a rollback (HELLO with a state) truncates each log back to that count.

If the work directory was lost (node reboot, another node), the logs are seeded from the durable mirror. A rollback
checks the line the state recorded as the last one (`tail`): a work copy whose line differs (a stale work directory
left by another run on this node) is replaced by the durable mirror if that one matches. If no copy has the expected
lines (the mirror's last `every_s` seconds were lost with the node, or both copies are foreign), the lines the state
expects are filled with {"missing": true} markers so that line counts stay consistent; this is logged.
"""
from __future__ import annotations

import json
import os
import shutil
import threading

STATE_SCHEMA = "esc.sidecar_state.v2"
MISSING = {"missing": True}


def write_json_atomic(path: str, obj, indent=1) -> None:
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=indent, allow_nan=False)
    os.replace(path + ".tmp", path)


def default_workdir(durable_dir: str, base: str | None = None) -> str:
    """A stable fast directory per durable Sidecar directory: the same after an MD or Sidecar restart on the same
    node, so the logs survive process crashes. Layout: <base>/om_es-<user>/<absolute durable path as nested dirs>
    (no hashes, no collisions, no long names). base: default /dev/shm; without /dev/shm, <durable>/work."""
    if base is None:
        if not os.path.isdir("/dev/shm"):
            return os.path.join(durable_dir, "work")
        base = "/dev/shm"
    user = os.environ.get("USER") or str(os.getuid())
    return os.path.join(base, f"om_es-{user}", os.path.abspath(durable_dir).lstrip("/"))


def remove_workdir(path: str) -> None:
    """Delete a work directory and the empty parents of its nested layout (stops at the first non-empty one)."""
    shutil.rmtree(path, ignore_errors=True)
    try:
        os.removedirs(os.path.dirname(path))
    except OSError:
        pass


class JsonlLog:
    """Append-only log, one JSON object per line, in the work directory; `durable` is its mirror path."""

    def __init__(self, path: str, durable: str | None = None, warn=None):
        self.path, self.durable = path, durable
        self.warn = warn or (lambda m: None)
        self.lock = threading.Lock()   # truncate vs. the mirror thread (appends come from one lane thread)
        self.generation = 0            # +1 whenever the file is rewritten (the mirror then rewrites its copy)
        if durable and not os.path.exists(path) and os.path.exists(durable):
            shutil.copyfile(durable, path)  # work directory lost: start from the durable mirror
            self.warn(f"{os.path.basename(path)}: work copy missing, seeded from {durable}")
        self.lines, self.tail = _scan(path)
        self.fh = open(path, "a")

    def append(self, obj) -> None:
        line = json.dumps(obj, allow_nan=False)
        self.fh.write(line + "\n")
        self.fh.flush()
        self.lines += 1
        self.tail = line

    def truncate(self, n: int, tail: str | None = None) -> None:
        """Keep the first n lines (crash-safe: the shortened copy replaces the log atomically). `tail`: the line the
        state recorded as line n (checked; see the module docstring). Lines no copy has are filled with
        {"missing": true}."""
        with self.lock:
            if n == self.lines and (n == 0 or tail is None or tail == self.tail):
                return
            self.fh.close()
            keep = _head(self.path, n)
            name = os.path.basename(self.path)
            if n and tail is not None and len(keep) == n and keep[-1].rstrip("\n") != tail:
                self.warn(f"{name}: work copy line {n} is not the one the state recorded (stale work dir?)")
                keep = []
            if len(keep) < n and self.durable and os.path.exists(self.durable):
                alt = _head(self.durable, n)
                if len(alt) > len(keep) and (tail is None or len(alt) < n or alt[-1].rstrip("\n") == tail):
                    self.warn(f"{name}: {len(alt)} of {n} lines taken from the durable mirror")
                    keep = alt
            if len(keep) < n:
                self.warn(f"{name}: has {len(keep)} lines, the state expects {n}; "
                          f"{n - len(keep)} lost lines marked missing")
                keep += [json.dumps(MISSING) + "\n"] * (n - len(keep))
            with open(self.path + ".tmp", "w") as fh:
                fh.writelines(keep)
            os.replace(self.path + ".tmp", self.path)
            self.lines = n
            self.tail = keep[-1].rstrip("\n") if keep else None
            self.generation += 1
            self.fh = open(self.path, "a")

    def close(self) -> None:
        self.fh.close()


def _scan(path: str):
    """(line count, last line without newline) of a JSONL file."""
    n, last = 0, None
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                n += 1
                last = line.rstrip("\n")
    return n, last


def _head(path: str, n: int) -> list:
    keep = []
    if os.path.exists(path):
        with open(path) as fh:
            for i, line in enumerate(fh):
                if i >= n:
                    break
                keep.append(line if line.endswith("\n") else line + "\n")
    return keep


class LogMirror:
    """Copies the work-directory logs (and small files) to the durable directory, off the synchronisation path."""

    def __init__(self, logs, files=(), every_s: float = 10.0, warn=None):
        self.logs, self.files = list(logs), list(files)  # files: [(work path, durable path)], copied whole
        self.every_s = float(every_s)
        self.warn = warn or (lambda m: None)
        self.state = {}  # log path -> (generation, bytes mirrored)
        self.stop_evt = threading.Event()
        self.thread = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="mirror", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stop_evt.wait(self.every_s):
            self.once()

    def once(self) -> bool:
        ok = True
        for log in self.logs:
            try:
                self._mirror(log)
            except OSError as e:
                ok = False
                self.warn(f"mirror of {log.path} failed: {e}")
        for src, dst in self.files:
            try:
                if os.path.exists(src):
                    shutil.copyfile(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
            except OSError as e:
                ok = False
                self.warn(f"mirror of {src} failed: {e}")
        return ok

    def _mirror(self, log: JsonlLog) -> None:
        with log.lock:
            gen = log.generation
            with open(log.path, "rb") as fh:
                data = fh.read()
        data = data[:data.rfind(b"\n") + 1]  # complete lines only
        g0, done = self.state.get(log.path, (None, 0))
        if g0 == gen and len(data) >= done:
            if len(data) > done:
                with open(log.durable, "ab") as fh:
                    fh.write(data[done:])
        else:
            with open(log.durable + ".tmp", "wb") as fh:
                fh.write(data)
            os.replace(log.durable + ".tmp", log.durable)
        self.state[log.path] = (gen, len(data))

    def stop(self) -> bool:
        """Stop the thread and mirror once more; True if that final copy succeeded."""
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=30)
        return self.once()


def next_incarnation(outdir: str) -> int:
    p = os.path.join(outdir, "incarnation")
    k = int(open(p).read().strip()) + 1 if os.path.exists(p) else 1
    with open(p + ".tmp", "w") as fh:
        fh.write(f"{k}\n")
    os.replace(p + ".tmp", p)
    return k
