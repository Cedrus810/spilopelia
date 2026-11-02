"""Patch P (2026-11-02), two changes to CudaCalcTorchForceKernel (v1.5.1), see RESULTS.md:
 1. energyTensor.item<double>() only when includeEnergy (else return 0: OpenMM ignores the energy of a force-only call);
 2. drop the cuCtxSynchronize after addForces (line 184): addForces runs on OpenMM's stream, which orders everything
    OpenMM does next; PyTorch reads nothing OpenMM writes there."""
import sys
p = sys.argv[1]
s = open(p).read()
a = '''        cu.executeKernel(addForcesKernel, forceArgs, numParticles);
        CHECK_RESULT(cuCtxSynchronize(), "Failed to synchronize the CUDA context"); // Synchronize before switching to the PyTorch context
'''
b = '''        cu.executeKernel(addForcesKernel, forceArgs, numParticles);
        // PATCH P: no cuCtxSynchronize here (OpenMM's stream orders what follows; PyTorch reads nothing written here)
'''
assert s.count(a) == 1; s = s.replace(a, b)
a = '''    const double energy = energyTensor.item<double>(); // This implicitly synchronizes the PyTorch context
'''
b = '''    // PATCH P: read the energy back only when it is wanted (a force-only call does not need it)
    const double energy = includeEnergy ? energyTensor.item<double>() : 0.0; // This implicitly synchronizes the PyTorch context
'''
assert s.count(a) == 1; s = s.replace(a, b)
open(p, "w").write(s)
