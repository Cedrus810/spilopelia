"""Extra-log hooks of the Sidecar methods for the molink worker (R5 / R2, docs/plan_r5_runtime_switch.md; molink
docs/RUNTIME_DESIGN.md §7.4, molink/runtime/EXTRACTION.md "方法侧对接"). The worker no longer special-cases `new_hills`
(MetaD / OPES / ... -> hills.jsonl) or `log_name` + `new_records` (string -> string.jsonl): a method declares
`log_names` and hands out {log name: [record, ...]} from new_log_records(). File names and record content are unchanged:
the MetaD 5-tuple [step, time, centre, height, walker] -> dict normalization that used to live in the worker moved here.
"""
from __future__ import annotations


class HillsLog:
    """hills.jsonl: records collected in self.new_hills since the worker last drained them."""

    log_names = ("hills",)

    def new_log_records(self) -> dict:
        recs, self.new_hills = self.new_hills, []
        out = []
        for rec in recs:
            if not isinstance(rec, dict):  # MetaD: [step, time, centre, height, walker]
                step, t, center, h, walker = rec
                rec = {"step": step, "time_ps": t, "center": center, "height": h, "walker": walker}
            out.append(rec)
        return {"hills": out}


class RecordsLog:
    """<log_name>.jsonl: records collected in self.new_records (string: one record per completed iteration)."""

    @property
    def log_names(self) -> tuple:
        return (self.log_name,)

    def new_log_records(self) -> dict:
        recs, self.new_records = self.new_records, []
        return {self.log_name: recs}
