"""Export a config as a PLUMED input (2026-12-16, TODOLIST 1215 H122): the CVs, the static biases and a metad /
opes_metad bias, for comparison runs with openmm-plumed or `plumed driver`.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.diagnostics.to_plumed CONFIG --out OUTDIR/plumed.dat

The CVs are resolved against the config's system (the loader runs; nothing is simulated) and translated by
diagnostics.plumed_driver.plumed_input (its supported kinds and refusals); reference files it needs (MOLINFO
struct.pdb, RMSD / PATHMSD references) are written next to the output. A metad bias becomes METAD (SIGMA, HEIGHT or
TAU, PACE, BIASFACTOR, TEMP, GRID_*, INTERVAL, CALC_RCT, DAMPFACTOR, CALC_MAX_BIAS, ACCELERATION; FILE=HILLS), an
opes_metad / opes_explore bias OPES_METAD / OPES_METAD_EXPLORE FIXED_SIGMA (its PLUMED keywords; our grid has no
PLUMED counterpart and is dropped; FILE=KERNELS), a pbmetad bias PBMETAD (FILE=HILLS.<cv>,...; H129), a ves bias
BF_LEGENDRE / BF_FOURIER (+ TD_WELLTEMPERED) + VES_LINEAR_EXPANSION + OPT_AVERAGED_SGD (COEFFS_FILE=coeffs.data) and an
opes_expanded bias ECV_UMBRELLAS_LINE + OPES_EXPANDED (FILE=DELTAFS; the grid is dropped as for OPES) (H130; the lines
of diagnostics.plumed_driver's replays, helper labels <bias>_bf<k> / _td / _opt / _ecv); the PRINT line gets the bias
values. Other table kinds are refused here. PLUMED
atom numbers are 1-based System indices. Nothing is concluded from the export.
"""
from __future__ import annotations

import argparse
import os
import sys


def export(config_path, out_path) -> str:
    from ..cv import resolve
    from ..runtime.api import _load_system
    from ..spec.bias import STATIC_KINDS
    from ..spec.config import load_config
    from .plumed_driver import _opes_expanded_lines, _opes_line, _plumed_bound, _ves_lines, plumed_input
    cfg = load_config(config_path)
    table = [b for b in cfg.biases if b.kind not in STATIC_KINDS]
    bad = [b.name for b in table if b.kind not in ("metad", "opes_metad", "opes_explore", "pbmetad", "ves",
                                                   "opes_expanded")]
    if bad or len(table) > 1:
        raise ValueError(f"to_plumed: at most one metad / opes_metad / opes_explore / pbmetad / ves / opes_expanded "
                         f"table bias "
                         f"(got {[b.kind for b in table]})")
    outdir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(outdir, exist_ok=True)
    static = [b for b in cfg.biases if b.kind in STATIC_KINDS]
    sysb = _load_system(cfg, None)                         # the loader only (no run block needed: nothing runs)
    if not sysb:
        raise ValueError("to_plumed: the config has no system: / system_loader: block")
    system, topology = sysb["system"], sysb.get("topology")
    cvs = resolve(list(cfg.cvs), topology, system.getNumParticles())
    files = {}
    text = plumed_input(cvs, static, files=files, topology=topology,
                        use_pbc=system.usesPeriodicBoundaryConditions())
    lines = text.rstrip("\n").split("\n")
    printed = lines.pop()                                   # the PRINT line, extended below
    arg = {c.name: f"{c.name}.{c.parameters['component']}" if c.kind == "position" else
           f"{c.name}.{c.parameters['type'].replace('_', '')}" if c.kind == "min_distance" else c.name for c in cvs}
    if table:
        b = table[0]
        p = b.parameters
        fmt = lambda xs: ",".join(repr(float(x)) for x in xs)
        names = [arg[c] for c in b.cvs]
        if b.kind == "metad":
            hgt = f"TAU={p['tau']!r}" if "tau" in p else f"HEIGHT={p['height']!r}"
            line = (f"{b.name}: METAD ARG={','.join(names)} SIGMA={fmt(p['sigma'])} {hgt} PACE={p['pace']} "
                    f"GRID_MIN={','.join(_plumed_bound(x) for x in p['grid_min'])} "
                    f"GRID_MAX={','.join(_plumed_bound(x) for x in p['grid_max'])} "
                    f"GRID_BIN={','.join(str(n) for n in p['grid_bin'])} FILE=HILLS")
            if p.get("interval") is not None:
                line += f" INTERVAL={fmt(p['interval'])}"
            if p.get("biasfactor") is not None:
                line += f" BIASFACTOR={p['biasfactor']!r}"
            if "temperature" in p:
                line += f" TEMP={p['temperature']!r}"
            if p.get("calc_rct"):
                line += " CALC_RCT" + (f" RCT_USTRIDE={int(p['rct_ustride'])}" if "rct_ustride" in p else "")
            if p.get("dampfactor") is not None:
                line += f" DAMPFACTOR={p['dampfactor']!r}"
            for key in ("calc_max_bias", "acceleration"):
                if p.get(key):
                    line += f" {key.upper()}"
        elif b.kind == "pbmetad":                          # H129: one HILLS file per CV, as PLUMED wants
            line = (f"{b.name}: PBMETAD ARG={','.join(names)} SIGMA={fmt(p['sigma'])} HEIGHT={p['height']!r} "
                    f"PACE={p['pace']} TEMP={p['temperature']!r} "
                    f"FILE={','.join(f'HILLS.{c}' for c in b.cvs)} "
                    f"GRID_MIN={','.join(_plumed_bound(x) for x in p['grid_min'])} "
                    f"GRID_MAX={','.join(_plumed_bound(x) for x in p['grid_max'])} "
                    f"GRID_BIN={','.join(str(n) for n in p['grid_bin'])}")
            if p.get("biasfactor") is not None:
                line += f" BIASFACTOR={p['biasfactor']!r}"
        elif b.kind in ("ves", "opes_expanded"):           # H130: helper actions labelled <bias>_bf<k> / _td / _opt / _ecv
            more = (_ves_lines(b, names, prefix=f"{b.name}_") if b.kind == "ves" else
                    _opes_expanded_lines(b, names, "FILE=DELTAFS", prefix=f"{b.name}_"))
            lines += more[:-1]
            line = more[-1]
        else:                                              # opes_metad / opes_explore (FIXED_SIGMA added for explore)
            line = _opes_line(b, names, 0, explore=b.kind == "opes_explore").replace(
                " STATE_WFILE=STATE STATE_WSTRIDE=0", "")
        lines.append(line)
        printed = printed.replace(" FILE=COLVAR", f",{b.name}.bias FILE=COLVAR")
    lines.append(printed)
    out = "\n".join(lines) + "\n"
    with open(out_path, "w") as fh:
        fh.write(out)
    for name, body in files.items():
        with open(os.path.join(outdir, name), "w") as fh:
            fh.write(body)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.stdout.write(export(a.config, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
