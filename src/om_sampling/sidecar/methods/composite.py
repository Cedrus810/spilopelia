"""Sidecar method "composite": several adaptive table biases in one method (docs/design_multibias.md §2, TODOLIST
1120-08; M1 = method layer, built 2026-11-23 on the user's "你负责 继续干openmm-ES 部分的代码 工作" with the §5 suggestions).

To the worker this is ONE method: one update_id, one RESULT, one state, one version, so esc.v2, resume, strict / async
and duplicate handling are those of a single method (no new recovery protocol).

  * Components: every bias of a table kind in the config, in config order; each is an instance of the existing method
    of its kind (metad -> MetaDMethod, opes_metad -> OPESMethod), built on a copy of the config that holds only that
    bias, so it reads only its own CV columns. At most 4 components; CVs may overlap.
  * Combination: V_total(x) = sum_k V_k(s_k(x)). The MD holds one table per component (same force group).
  * Pace: each component deposits at the update samples whose step is a multiple of its own PACE; every PACE must be a
    multiple of segment_steps * update_stride (checked on the MD side).
  * Several deposits at one step: components in config order; each component's weight / height uses only its own
    V_k (as independent PLUMED bias actions without EXTRA_BIAS: OPESmetad.cpp:1013-1015).
  * Target at an update boundary b: {table name of every component: its table}, b produced, b + 1 active (D1). A
    component that did not deposit since its last table returns the cached table (the MD only updates changed tables).
  * State: {"components": {bias name: that component's state}}; logs per component: hills_<bias>.jsonl.
  * A MethodError of any component (e.g. CV outside its grid) stops the whole run, as for one method.
  * Frozen components (design §2 "冻结", 2026-11-25, user "回到方法"): `sidecar.frozen_after_step: {bias: N}`; that
    component deposits only at update steps <= N, afterwards its table stays as it is and the other components go on.
    N is in the state (a resume with another N refuses) and in the identity (SidecarRunner).
  * Several walkers (design §3a, 2026-11-25, user "可以"): on_round(samples, rescale) hands every component the round's
    samples marked as updates only where the step is a multiple of its PACE and <= its frozen step (one round = one
    step, so a component takes the whole round or none of it), to the component method's own on_round (OPES: §3,
    PLUMED OPES_METAD WALKERS_MPI; MetaD: D2, METAD WALKERS_MPI), components in config order.
Not in this version: OPES_EXPLORE / VES / OPES_EXPANDED / PBMetaD / eABF components.
"""
from __future__ import annotations

from dataclasses import replace

COMPONENT_METHODS = {"metad": "metad", "opes_metad": "opes"}
MAX_COMPONENTS = 4


def component_biases(config) -> list:
    """The table biases of a composite run, in config order; refuses kinds that are not components."""
    from ...spec.bias import EABF_KINDS, TABLE_KINDS
    out = [b for b in config.biases if b.kind in TABLE_KINDS or b.kind in EABF_KINDS]
    bad = [f"{b.name} ({b.kind})" for b in out if b.kind not in COMPONENT_METHODS]
    if bad:
        raise ValueError(f"method composite: components can be {sorted(COMPONENT_METHODS)} in this version, got {bad} "
                         "(docs/design_multibias.md)")
    if not 1 <= len(out) <= MAX_COMPONENTS:
        raise ValueError(f"method composite: 1..{MAX_COMPONENTS} table biases, got {[b.name for b in out]}")
    return out


def frozen_steps(config) -> dict:
    """sidecar.frozen_after_step of a composite run: {component bias name: last step it deposits at}; {} if absent."""
    raw = dict(config.extra.get("sidecar", {}) or {}).get("frozen_after_step")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("sidecar.frozen_after_step: a mapping {component bias name: step}")
    names = [b.name for b in component_biases(config)]
    bad = sorted(set(raw) - set(names))
    if bad:
        raise ValueError(f"sidecar.frozen_after_step names {bad}, which are not components {names}")
    out = {}
    for name, n in raw.items():
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"sidecar.frozen_after_step {name}: a step >= 0, got {n!r}")
        out[name] = int(n)
    return out


class CompositeMethod:
    def __init__(self, config, options: dict):
        from . import METHODS
        self.biases = component_biases(config)
        self.names = [b.name for b in self.biases]
        self.pace = {b.name: int(b.parameters["pace"]) for b in self.biases}
        statics = [b for b in config.biases if b.name not in self.names]
        self.comps = {}
        for b in self.biases:   # the component sees the static biases too (harmless: methods pick their own kind)
            sub = replace(config, biases=statics + [b])
            self.comps[b.name] = METHODS[COMPONENT_METHODS[b.kind]](sub, options)
        self.frozen = frozen_steps(config)
        self._cache = {}        # bias name -> its last table (target piece)
        self._dirty = set(self.names)

    # ------------------------------------------------------------------------------------------------- samples
    def _for(self, name: str, sample: dict) -> dict:
        step = int(sample["step"])
        upd = bool(sample["update"]) and step % self.pace[name] == 0 and step <= self.frozen.get(name, step)
        return sample if upd == bool(sample["update"]) else dict(sample, update=upd)

    def on_sample(self, sample: dict) -> None:
        for name in self.names:
            s = self._for(name, sample)
            self.comps[name].on_sample(s)
            if s["update"] and not s["initial"]:
                self._dirty.add(name)

    def on_round(self, samples, rescale: bool = False) -> None:
        """Several walkers (molink MultiWorker; design §3a): each component's on_round with the round filtered by
        its PACE and frozen step."""
        for name in self.names:
            sub = [self._for(name, s) for s in samples]
            self.comps[name].on_round(sub, rescale=rescale)
            if any(s["update"] and not s["initial"] for s in sub):
                self._dirty.add(name)

    # ------------------------------------------------------------------------------------------------- targets
    def prepare(self, step: int) -> dict:
        out = {}
        for name in self.names:
            if name in self._dirty or name not in self._cache:
                self._cache.update(self.comps[name].prepare(step))
                self._dirty.discard(name)
            out[name] = self._cache[name]
        return out

    def summary(self, target: dict) -> dict:
        out = {}
        for name in self.names:
            c = self.comps[name]
            out[name] = c.summary({name: target[name]}) if hasattr(c, "summary") else None
        return out

    def on_commit(self, msg: dict) -> None:
        for c in self.comps.values():
            c.on_commit(msg)

    # ------------------------------------------------------------------------------------------------- state
    def state(self) -> dict:
        out = {"components": {name: self.comps[name].state() for name in self.names}}
        if self.frozen:
            out["frozen_after_step"] = dict(self.frozen)
        return out

    def load(self, state: dict) -> None:
        got = sorted(state["components"])
        if got != sorted(self.names):
            raise ValueError(f"composite state has components {got}, the config has {sorted(self.names)}")
        old = dict(state.get("frozen_after_step") or {})
        if old != self.frozen:
            raise ValueError(f"composite state was written with frozen_after_step {old}, the config has {self.frozen} "
                             "(a frozen step cannot change on resume)")
        for name in self.names:
            self.comps[name].load(state["components"][name])
        self._cache, self._dirty = {}, set(self.names)

    # ------------------------------------------------------------------------------------------------- logs
    @property
    def log_names(self) -> tuple:
        return tuple(f"hills_{name}" for name in self.names)

    def new_log_records(self) -> dict:
        out = {}
        for name in self.names:
            recs = self.comps[name].new_log_records().get("hills", [])
            out[f"hills_{name}"] = recs
        return out

    @property
    def last(self):   # diagnostics of the newest deposition (OPES components), per component
        return {name: getattr(self.comps[name], "last", None) for name in self.names}


__all__ = ["CompositeMethod", "component_biases", "frozen_steps", "COMPONENT_METHODS"]
