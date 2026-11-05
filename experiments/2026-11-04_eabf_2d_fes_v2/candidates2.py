"""Second round (2026-11-04): lower barriers / regions to bring the region near 300 bins at sigma/w ~ 2."""
import math
from candidates import evaluate

print("B a k c theta w umax | grid region_bins sigma/w(min,max) | stencil limit: grad RMSE/max (|grad| max) | FES RMSE/max")
for B, a, k, c, w, umax in [(10, 0.7, 100, 0.4, 0.06, 12), (10, 0.6, 100, 0.4, 0.06, 12), (12, 0.6, 120, 0.4, 0.05, 14),
                            (10, 0.6, 80, 0.5, 0.065, 12), (12, 0.7, 100, 0.4, 0.065, 14), (15, 0.7, 120, 0.4, 0.06, 15)]:
    r = evaluate(B, a, k, c, math.radians(30), w, umax)
    print(f"{B} {a} {k} {c} 30 {w} {umax} | {r['grid'][0]}x{r['grid'][1]} {r['region_bins']} "
          f"({r['sigma_min_over_w']:.2f}, {r['sigma_max_over_w']:.2f}) | {r['grad_rmse']:.2f}/{r['grad_max']:.2f} "
          f"({r['grad_scale']:.0f}) | {r['fes_rmse']:.3f}/{r['fes_max']:.3f} ({r['fes_nodes']} nodes)")
