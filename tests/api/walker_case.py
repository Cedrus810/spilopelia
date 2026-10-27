"""Two-particle System builder for the api multi-walker test (tests/api/test_api.py). The walker subprocesses
import it through the config's system_loader: "walker_case:make_system", so the directory holding it must be on
their PYTHONPATH (the test sets it; see api.Job._launch)."""
import openmm as mm


def make_system(config):
    system = mm.System()
    system.addParticle(0.0)          # fixed anchor at the origin
    system.addParticle(1.0)
    confinement = mm.CustomExternalForce("20*(x*x+y*y+z*z)")
    confinement.addParticle(1, [])
    system.addForce(confinement)
    return {"system": system, "topology": None, "positions": [[0, 0, 0], [0.4, 0, 0]], "box": None}
