"""S1b: is the Reference abort ("evaluateSplineDerivative: specified point is outside the range") caused by the clamped
argument landing between OpenMM's last spline node min + (n-1)*(max-min)/(n-1) and max? Reference and CUDA (double). Run each case in a subprocess
(an abort kills the process). Cases on grid [-0.8, -0.3], 20 bins (last node -0.30000000000000004 in double):
  a. clamp limit = -0.3 exactly, particle beyond it          -> expected abort if the explanation holds
  b. clamp limit = -0.3 - 8 ulp (the runtime's choice)       -> expected fine
  c. no clamp, x = -0.3 exactly (between last node and max)  -> expected abort (OpenMM itself, no clamp involved)
  d. grid [-1, 1], 80 bins (last node exactly 1.0), clamp at 1.0, particle beyond -> expected fine
"""
import math
import subprocess
import sys

CASE = r'''
import openmm as mm, math, sys
lo, hi, n, lim_hi, x, plat = {lo!r}, {hi!r}, {n}, {lim_hi!r}, {x!r}, {plat!r}
system = mm.System(); system.addParticle(1.0)
ext = mm.CustomExternalForce("x"); ext.addParticle(0, [])
expr = "tab(sx)" if lim_hi is None else f"tab(min(max(sx, {{lo!r}}), {{lim_hi!r}}))"
cv = mm.CustomCVForce(expr); cv.addCollectiveVariable("sx", ext)
cv.addTabulatedFunction("tab", mm.Continuous1DFunction([0.1 * i * i for i in range(n + 1)], lo, hi, False))
system.addForce(cv)
props = {{"Precision": "double"}} if plat == "CUDA" else {{}}
ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(plat), props)
ctx.setPositions([mm.Vec3(x, 0, 0)])
st = ctx.getState(getEnergy=True, getForces=True)
print("last node", lo + n * (hi - lo) / n, "E", st.getPotentialEnergy()._value, "F", st.getForces()[0][0]._value)
'''


def run(tag, **kw):
    r = subprocess.run([sys.executable, "-c", CASE.format(**kw)], capture_output=True, text=True)
    err = [l for l in r.stderr.splitlines() if "what()" in l or "Error" in l]
    print(f"{tag}: rc={r.returncode} {r.stdout.strip()} {' '.join(err)}")


m = 8 * math.ulp(0.8)
for plat in ("Reference", "CUDA"):
  print(plat)
  run("a clamp at max exactly, x=-0.2", lo=-0.8, hi=-0.3, n=20, lim_hi=-0.3, x=-0.2, plat=plat)
  run("b clamp at max - 8 ulp, x=-0.2", lo=-0.8, hi=-0.3, n=20, lim_hi=-0.3 - m, x=-0.2, plat=plat)
  run("c no clamp, x=-0.3", lo=-0.8, hi=-0.3, n=20, lim_hi=None, x=-0.3, plat=plat)
  run("d grid [-1,1]/80, clamp at 1.0, x=1.2", lo=-1.0, hi=1.0, n=80, lim_hi=1.0, x=1.2, plat=plat)
