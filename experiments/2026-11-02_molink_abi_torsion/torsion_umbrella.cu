// Harmonic umbrella on torsion CVs as a standalone CUDA module for the MOLINKForce leg (openmm-ES side, experiment;
// user 2026-11-02: CVs belong to openmm-ES as abi.h modules). This is the compute core only: the abi.h layer
// (molink_module_create / bind_buffers / enqueue, buffer names, manifest) waits for MOLINK's generic C-ABI loader.
//
// Conventions taken from MOLINK's current C-ABI backend (projects/openmm-kokkos/src/backends/AbiToolSCuda.cpp):
//   positions: device float[3N], system order, unwrapped; forces: device float[3N] (overwritten), energy: device double.
// Globals (MERGE_KOKKOS_PLAN.md §3.8): host doubles read at enqueue time and passed to the kernel by value
// (no copy to the device, no host synchronisation). Work goes on the caller's stream only.
//
// Semantics = openmm-ES CVSet torsion + harmonic bias (cv/reference.py, bias/reference.py, contract §1-§2):
//   s = atan2(|b1| b0.(b1 x b2), (b0 x b1).(b1 x b2)), b0 = p1-p0, b1 = p2-p1, b2 = p3-p2 (PLUMED TORSION sign);
//   d = s - at wrapped into [-pi, pi) (numpy remainder: x - floor(x / 2pi) 2pi); U = sum 1/2 kappa d^2;
//   F = -kappa d ds/dR, ds/dR by Blondel & Karplus (1996) (checked against finite differences, grad_check.log).
// Arithmetic in double; one thread, CVs in order, so a call is bitwise reproducible.
#include <cuda_runtime.h>
#include <math.h>

#define OST_MAX_CV 16

struct OstParams {
    int n_cv;
    int atoms[4 * OST_MAX_CV];
    double kappa[OST_MAX_CV];
    double at[OST_MAX_CV];
};

__device__ static inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ static inline double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__global__ void ostTorsionUmbrella(const float* __restrict__ pos, const OstParams p, float* __restrict__ forces,
                                   double* __restrict__ energy, double* __restrict__ cv) {
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    const double PI = 3.14159265358979323846, TWO_PI = 2.0 * PI;
    double e = 0.0;
    for (int c = 0; c < p.n_cv; c++) {
        double x[4][3];
        for (int a = 0; a < 4; a++)
            for (int d = 0; d < 3; d++)
                x[a][d] = (double) pos[3 * p.atoms[4 * c + a] + d];
        double b0[3], b1[3], b2[3], n1[3], n2[3];
        for (int d = 0; d < 3; d++) {
            b0[d] = x[1][d] - x[0][d];
            b1[d] = x[2][d] - x[1][d];
            b2[d] = x[3][d] - x[2][d];
        }
        cross(b0, b1, n1);
        cross(b1, b2, n2);
        const double s = atan2(sqrt(dot(b1, b1)) * dot(b0, n2), dot(n1, n2));
        if (cv != nullptr)
            cv[c] = s;
        const double y = s - p.at[c] + PI;
        const double dd = y - floor(y / TWO_PI) * TWO_PI - PI;
        e += 0.5 * p.kappa[c] * dd * dd;
        const double dUds = p.kappa[c] * dd;
        // Blondel & Karplus: F = p0-p1, G = p1-p2, H = p3-p2, A = F x G, B = H x G
        double F[3], G[3], H[3], A[3], B[3];
        for (int d = 0; d < 3; d++) {
            F[d] = x[0][d] - x[1][d];
            G[d] = x[1][d] - x[2][d];
            H[d] = x[3][d] - x[2][d];
        }
        cross(F, G, A);
        cross(H, G, B);
        const double A2 = dot(A, A), B2 = dot(B, B), Gn = sqrt(dot(G, G));
        const double fg = dot(F, G), hg = dot(H, G);
        for (int d = 0; d < 3; d++) {
            const double g0 = -Gn / A2 * A[d];
            const double g3 = Gn / B2 * B[d];
            const double g1 = Gn / A2 * A[d] + fg / (A2 * Gn) * A[d] - hg / (B2 * Gn) * B[d];
            const double g2 = -Gn / B2 * B[d] - fg / (A2 * Gn) * A[d] + hg / (B2 * Gn) * B[d];
            const double g[4] = {g0, g1, g2, g3};
            for (int a = 0; a < 4; a++) {
                float* f = &forces[3 * p.atoms[4 * c + a] + d];
                *f = (float) ((double) *f - dUds * g[a]);
            }
        }
    }
    *energy = e;
}

// Returns 0 or a cudaError_t / -1 (bad arguments). atoms_host: 4 * n_cv system indices; globals_host:
// [kappa_0 .. kappa_{n-1}, at_0 .. at_{n-1}] (kJ/mol/rad^2, rad); cv_out may be null.
extern "C" int ost_torsion_umbrella_enqueue(const float* pos, int n_atoms, const int* atoms_host, int n_cv,
                                            const double* globals_host, float* forces, double* energy,
                                            double* cv_out, void* stream) {
    if (n_cv < 1 || n_cv > OST_MAX_CV || n_atoms < 1)
        return -1;
    OstParams p;
    p.n_cv = n_cv;
    for (int i = 0; i < 4 * n_cv; i++) {
        if (atoms_host[i] < 0 || atoms_host[i] >= n_atoms)
            return -1;
        p.atoms[i] = atoms_host[i];
    }
    for (int c = 0; c < n_cv; c++) {
        p.kappa[c] = globals_host[c];
        p.at[c] = globals_host[n_cv + c];
    }
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t err = cudaMemsetAsync(forces, 0, (size_t) 3 * n_atoms * sizeof(float), s);
    if (err != cudaSuccess)
        return (int) err;
    ostTorsionUmbrella<<<1, 1, 0, s>>>(pos, p, forces, energy, cv_out);
    return (int) cudaGetLastError();
}
