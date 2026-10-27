"""Skeleton for `system_loader:` (v1 tooling T3): bring your own System, no copied experiment scripts.

    PYTHONPATH=src:examples/user_system python -m om_sampling.runtime.api \
        examples/user_system/user_system.yaml --outdir runs/user_system --steps 100

Run the same command again with a larger --steps to extend. Replace make_system() with your own builder: it
receives the parsed Config (so the YAML can carry whatever your builder needs) and returns {system, topology,
positions, box}. The loader runs in every process that rebuilds the Job (walker processes of a multi-walker run
included), so it must not depend on interpreter state, and the package holding it must be importable there.
"""
import openmm as mm


def make_system(config):
    """Demo builder: two particles, one anchored, a confinement on the free one. Replace with your own."""
    system = mm.System()
    system.addParticle(0.0)          # fixed anchor at the origin
    system.addParticle(1.0)
    confinement = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    confinement.addParticle(1, [])
    system.addForce(confinement)
    return {"system": system, "topology": None, "positions": [[0, 0, 0], [0.4, 0, 0]], "box": None}
