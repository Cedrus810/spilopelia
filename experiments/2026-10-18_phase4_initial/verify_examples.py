"""Reproducible CPU smoke and clean-resume comparison for the new examples.

Run from the repository root with PYTHONPATH=src in openmm_dev. Uses a fresh numbered
output directory each invocation; never removes prior evidence. This is not a crash test.
"""
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def main():
    index = 0
    while (BASE/f"smoke_{index}").exists():
        index += 1
    out = BASE/f"smoke_{index}"
    out.mkdir()

    def run(script, target, steps, *extra):
        cmd = [sys.executable, str(ROOT/"examples"/script/"run.py"), "--outdir", str(target),
               "--steps", str(steps), "--platform", "Reference", *extra]
        result = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        with (out/"commands.log").open("a") as fh:
            fh.write(f"COMMAND {cmd!r}\n{result.stdout}\nRETURN_CODE {result.returncode}\n")
        if result.returncode:
            raise RuntimeError(f"example failed: {script}, see {out/'commands.log'}")

    results = {}
    for script in ("harmonic_distance", "sidecar_restart"):
        whole, split = out/f"{script}_whole", out/f"{script}_split"
        run(script, whole, 80)
        run(script, split, 40)
        run(script, split, 80)
        assert json.loads((split/"state.json").read_text())["step"] == 80
        for file in ("colvar.dat", "bias_versions.jsonl", "checkpoint_80.chk"):
            assert (whole/file).read_bytes() == (split/file).read_bytes(), (script, file)
        results[script] = "0->80 equals 0->40 + fresh-process resume to 80: colvar, versions, checkpoint bytes identical"
        print(script, results[script], flush=True)
    for model in ("harmonic", "doublewell"):
        run("analytic_models", out/model, 100, "--model", model)
        results[model] = "100 Reference steps, positions.dat + exact_fes_x.dat written; no ensemble claim"
        print(model, results[model], flush=True)
    (out/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
