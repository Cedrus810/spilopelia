"""Offline audit of existing S-V2 records; no MD, no modification of run outputs.

Adds linear signed-normal statistics (endpoints reported separately), exact mean-force
residuals at each actual restraint centre, and quadrature sensitivity. The default 75:150
window is a descriptive post-hoc window inherited from S-V2, not an independent validation.
Run from project root, PYTHONPATH=src, with --outdir pointing to a fresh directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import sv2_analyze as A
from om_sampling.sidecar.methods import string_method as S

HERE = Path(__file__).resolve().parent


def quadrature_gradient(centres, kappa, npts, extent):
    """Separate quadrature with selectable bounds; no simulation or reference optimization."""
    sig = np.sqrt(A.KT / kappa)
    grid = np.linspace(-extent*sig, extent*sig, npts)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    result = []
    for zx, zy in centres:
        logw = -A.MB.energy_xy(zx+gx, zy+gy)/A.KT - (gx*gx+gy*gy)/(2*sig*sig)
        weights = np.exp(logw-logw.max())
        result.append(-kappa*np.array([(weights*gx).sum(), (weights*gy).sum()])/weights.sum())
    return np.array(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(l) for l in (HERE/"sv2_run/sidecar/string.jsonl").open()]
    reference = json.loads((HERE/"sv2_reference_k2000_n16.json").read_text())
    config = json.loads((HERE/"sv2_run/config.json").read_text())
    selected = records[75:]
    z = np.array([r["z"] for r in selected])
    znew = np.array([r["z_new"] for r in selected])
    grad = np.array([r["grad"] for r in selected])
    metric = np.array([r["metric"] for r in selected])
    ref = np.array(reference["string"])
    tangent = A._tangents(ref)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=-1)
    signed = ((z-ref)*normal).sum(-1)
    offset, offset_se, _ = A._blocks(signed, 4)
    nearest = A._offsets(z.mean(0), ref)[0]
    kappa = reference["kappa"]
    h = config["sidecar"]["string"]["h"]
    gexact, exact_next = [], []
    for centres, met in zip(z, metric):
        mean, _ = A._quad(centres, kappa)
        g = kappa*(centres-mean)
        gexact.append(g)
        exact_next.append(S.iterate(centres, g, met, h, [1, 1], [0, 0]))
    error = grad-np.array(gexact)
    en = (error*normal).sum(-1)
    em, ese, _ = A._blocks(en, 4)
    noise_step = ((znew-np.array(exact_next))*normal).sum(-1).mean(0)
    # Fixed-centre derivative sensitivity at all reference and observed mean centres.
    centres = np.concatenate([ref, z.mean(0)])
    g6 = quadrature_gradient(centres, kappa, 61, 6)
    g6fine = quadrature_gradient(centres, kappa, 121, 6)
    g8 = quadrature_gradient(centres, kappa, 161, 8)  # same grid spacing as 121 points over +-6 sigma
    result = {
        "inputs": {"records": str(HERE/"sv2_run/sidecar/string.jsonl"),
                   "reference": str(HERE/"sv2_reference_k2000_n16.json"),
                   "iterations": [r["iteration"] for r in selected], "blocks": 4},
        "chain_continuity_max_nm": max(float(np.abs(np.array(x["z_new"])-np.array(y["z"])).max())
                                       for x, y in zip(records, records[1:])),
        "metric_max_difference_I_over_12": float(np.abs(metric-np.eye(2)/12).max()),
        "internal_linear_normal_rms_z": float(np.sqrt(np.mean((offset[1:-1]/offset_se[1:-1])**2))),
        "normal_offset_mean_nm": offset.tolist(), "normal_offset_se4_nm": offset_se.tolist(),
        "nearest_polyline_offset_of_mean_nm": nearest.tolist(),
        "force_error_normal_kJ_mol_nm": em.tolist(), "force_error_se4_kJ_mol_nm": ese.tolist(),
        "mean_noisy_minus_exact_one_step_normal_nm": noise_step.tolist(),
        "quad_max_gradient_change_61_to_121_at_6sigma": float(np.abs(g6-g6fine).max()),
        "quad_max_gradient_change_6_to_8sigma_fine": float(np.abs(g6fine-g8).max()),
        "limits": ["Single trajectory; four blocks, three degrees of freedom; post-hoc window.",
                   "Endpoint projections are descriptive, not interior normal-distance tests.",
                   "Noisy-minus-exact updates are conditional on observed centres, not an independent stochastic run.",
                   "Quadrature sensitivity tests local gradients at 32 centres; not a converged reference-path error bound.",
                   "No root cause assigned; no MD or production-code changes."]}
    (out/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
