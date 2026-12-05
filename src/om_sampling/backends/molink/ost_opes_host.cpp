// ost_opes_host.cpp — the per-kernel loops of the OPES Sidecar method (sidecar/methods/opes.py) in C++ (1126-03,
// 2026-11-27, user "如果c++快 那就c++"; docs/design_boundary_binary.md). Host-only C ABI for ctypes.
// Bitwise the Python code: the same operations on the same doubles in the same order (built with -ffp-contract=off, no
// -ffast-math; exp is libm's exp, which Python's math.exp calls), the same early exits, Python's int() truncation in the
// periodic difference. Kernels are rows of K: [height, centre (d), sigma (d)], PLUMED's kernels_ order.
#include <cmath>

namespace {

struct Axes {
    int d;
    const int* periodic;
    const double* inv_mmm;
    const double* mmm;
};

// OPESMethod._diff: Value::difference(a, b) = b - a, wrapped (Tools::pbc, round-toward-zero branch) if periodic
inline double odiff(const Axes& ax, int i, double a, double b) {
    if (!ax.periodic[i]) return b - a;
    double s = (b - a) * ax.inv_mmm[i];
    const double y = s + 100.0;
    s = y >= 0 ? y - static_cast<double>(static_cast<long long>(y + 0.5))
               : y - static_cast<double>(static_cast<long long>(y - 0.5));
    return s * ax.mmm[i];
}

// OPESMethod._kernel(k, x): evaluateKernel without derivatives
inline double kernel(const Axes& ax, const double* k, const double* x, double cutoff2, double vac) {
    const int d = ax.d;
    const double h = k[0];
    const double* c = k + 1;
    const double* s = k + 1 + d;
    double norm2 = 0.0;
    for (int i = 0; i < d; i++) {
        const double di = odiff(ax, i, c[i], x[i]) / s[i];
        norm2 += di * di;
        if (norm2 >= cutoff2) return 0.0;
    }
    return h * (std::exp(-0.5 * norm2) - vac);
}

}  // namespace

extern "C" {

// OPESMethod.prob_and_derivatives before the division by kdenorm: prob_out[0] = sum of the kernel values, der_out[i]
// = the derivative sums. d <= 16.
int ost_opes_prob(int n, int d, const double* K, const double* x, const int* periodic, const double* inv_mmm,
                  const double* mmm, double cutoff2, double vac, double* prob_out, double* der_out) {
    if (d < 1 || d > 16) return -1;
    const Axes ax{d, periodic, inv_mmm, mmm};
    const int w = 1 + 2 * d;
    double prob = 0.0, der[16], dist[16];
    for (int i = 0; i < d; i++) der[i] = 0.0;
    for (int k = 0; k < n; k++) {
        const double* r = K + static_cast<long long>(k) * w;
        const double h = r[0];
        const double* c = r + 1;
        const double* s = r + 1 + d;
        double norm2 = 0.0;
        bool out = false;
        for (int i = 0; i < d; i++) {
            dist[i] = odiff(ax, i, c[i], x[i]) / s[i];
            norm2 += dist[i] * dist[i];
            if (norm2 >= cutoff2) {
                out = true;
                break;
            }
        }
        if (out) continue;
        const double val = h * (std::exp(-0.5 * norm2) - vac);
        for (int i = 0; i < d; i++) der[i] -= dist[i] / s[i] * val;
        prob += val;
    }
    prob_out[0] = prob;
    for (int i = 0; i < d; i++) der_out[i] = der[i];
    return 0;
}

// OPESMethod._mergeable without track_decisions: index of the nearest kernel (distance in its own sigma) closer than
// sqrt(threshold2), or n; ties keep the lowest index; giver_k is skipped.
int ost_opes_mergeable(int n, int d, const double* K, const double* giver_center, int giver_k, double threshold2,
                       const int* periodic, const double* inv_mmm, const double* mmm) {
    const Axes ax{d, periodic, inv_mmm, mmm};
    const int w = 1 + 2 * d;
    int min_k = n;
    double min_norm2 = threshold2;
    for (int k = 0; k < n; k++) {
        if (k == giver_k) continue;
        const double* r = K + static_cast<long long>(k) * w;
        const double* c = r + 1;
        const double* s = r + 1 + d;
        double norm2 = 0.0;
        for (int i = 0; i < d; i++) {
            const double di = odiff(ax, i, giver_center[i], c[i]) / s[i];
            norm2 += di * di;
            if (norm2 >= min_norm2) break;
        }
        if (norm2 < min_norm2) {
            min_norm2 = norm2;
            min_k = k;
        }
    }
    return min_k;
}

// The Zed sums of OPESMethod._deposit_round / OPESExploreMethod._deposit: few = 1 -> sum over k, kk of
// kernel(K_kk, centre_k) (sum_uprob); few = 0 -> the delta sum over the nd rows of Dl (signed heights).
double ost_opes_zed(int ks, int nd, int d, const double* K, const double* Dl, int few, const int* periodic,
                    const double* inv_mmm, const double* mmm, double cutoff2, double vac) {
    const Axes ax{d, periodic, inv_mmm, mmm};
    const long long w = 1 + 2 * d;
    if (few) {
        double sum_uprob = 0.0;
        for (int k = 0; k < ks; k++) {
            const double* ck = K + k * w + 1;
            for (int kk = 0; kk < ks; kk++) sum_uprob += kernel(ax, K + kk * w, ck, cutoff2, vac);
        }
        return sum_uprob;
    }
    double delta = 0.0;
    for (int k = 0; k < ks; k++) {
        const double* rk = K + k * w;
        for (int j = 0; j < nd; j++) {
            const double* dk = Dl + j * w;
            const double sign = dk[0] < 0 ? -1.0 : 1.0;
            delta += kernel(ax, dk, rk + 1, cutoff2, vac) + sign * kernel(ax, rk, dk + 1, cutoff2, vac);
        }
    }
    for (int j = 0; j < nd; j++) {
        const double* dk = Dl + j * w;
        const double sign = dk[0] < 0 ? -1.0 : 1.0;
        for (int jj = 0; jj < nd; jj++) delta -= sign * kernel(ax, Dl + jj * w, dk + 1, cutoff2, vac);
    }
    return delta;
}

}  // extern "C"
