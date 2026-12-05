// ost_spline_axis.h - one axis of OpenMM's 2D spline, prefactored (moved here from ost_spline_host.cpp in 0.8.21,
// docs/design_gpu_spline.md, unchanged except the exception type): shared by ost_spline_host.cpp (ost_spline2d_mt, host)
// and ost_geom_bias.cu (axis quantities of the device fit, table_fit 1). Compile without FMA contraction
// (-ffp-contract=off): it must do OpenMM's arithmetic exactly.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>
// One axis of the 2D spline, prefactored. OpenMM's createNaturalSpline / createPeriodicSpline / solveTridiagonalMatrix
// / evaluateSplineDerivative (SplineFitter.cpp 8.5.2) with every quantity that depends only on the axis (the matrix,
// its LU sweep factors gamma[i] and beta[i], and the Sherman-Morrison vector z) computed once instead of once per line:
// the same operations on the same operands, so the same doubles. At each node the bracketing interval and the
// derivative weights also depend only on the axis. Throws (std::runtime_error) like OpenMM for unequal periodic ends.
struct Axis1D {
    struct Node {
        int lower, upper;
        double dx, dadx, weight_lower, weight_upper;
    };

    int n, m;                      // nodes; size of the (reduced) tridiagonal system
    bool periodic;
    std::vector<double> x, a, b, c, g, beta_i, z;
    std::vector<Node> nodes;
    double sm_beta = 0, sm_gamma = 0, sm_den = 0;  // Sherman-Morrison: beta, gamma, 1 + z[0] + beta z[m-1] / gamma

    Axis1D(const std::vector<double>& X, bool per) : n((int) X.size()), periodic(per), x(X) {
        nodes.reserve(n);
        for (double t : x) {
            int lower = 0, upper = n - 1;
            while (upper - lower > 1) {
                int middle = (upper + lower) / 2;
                if (x[middle] > t) upper = middle;
                else lower = middle;
            }
            double dx = x[upper] - x[lower];
            double aa = (x[upper] - t) / dx;
            double bb = 1.0 - aa;
            nodes.push_back({lower, upper, dx, -1.0 / dx, 1.0 - 3.0 * aa * aa, 3.0 * bb * bb - 1.0});
        }
        if (!periodic) {
            m = n;
            a.assign(n, 0.0); b.assign(n, 0.0); c.assign(n, 0.0);
            a[0] = 0.0; b[0] = 1.0; c[0] = 0.0;
            for (int i = 1; i < n - 1; i++) {
                a[i] = x[i] - x[i - 1];
                b[i] = 2.0 * (x[i + 1] - x[i - 1]);
                c[i] = x[i + 1] - x[i];
            }
            a[n - 1] = 0.0; b[n - 1] = 1.0; c[n - 1] = 0.0;
        } else {
            m = n - 1;
            a.assign(m, 0.0); b.assign(m, 0.0); c.assign(m, 0.0);
            a[0] = x[n - 1] - x[n - 2];
            b[0] = 2.0 * (x[1] - x[0] + x[n - 1] - x[n - 2]);
            c[0] = x[1] - x[0];
            for (int i = 1; i < n - 1; i++) {
                a[i] = x[i] - x[i - 1];
                b[i] = 2.0 * (x[i + 1] - x[i - 1]);
                c[i] = x[i + 1] - x[i];
            }
            double beta = a[0], alpha = c[m - 1], gamma = -b[0];
            b[0] -= gamma;
            b[m - 1] -= alpha * beta / gamma;
            sm_beta = beta; sm_gamma = gamma;
            factor();
            std::vector<double> u(m, 0.0);
            u[0] = gamma;
            u[m - 1] = alpha;
            z.assign(m, 0.0);
            solve(u.data(), z.data());
            sm_den = 1.0 + z[0] + beta * z[m - 1] / gamma;
            return;
        }
        factor();
    }
    void factor() {  // solveTridiagonalMatrix's sweep quantities that do not depend on rhs
        g.assign(m, 0.0); beta_i.assign(m, 0.0);
        beta_i[0] = b[0];
        double beta = b[0];
        for (int i = 1; i < m; i++) {
            g[i] = c[i - 1] / beta;
            beta = b[i] - a[i] * g[i];
            beta_i[i] = beta;
        }
    }
    void solve(const double* rhs, double* sol) const {  // = solveTridiagonalMatrix(a, b, c, rhs, sol)
        sol[0] = rhs[0] / b[0];
        for (int i = 1; i < m; i++)
            sol[i] = (rhs[i] - a[i] * sol[i - 1]) / beta_i[i];
        for (int i = m - 2; i >= 0; i--)
            sol[i] -= g[i + 1] * sol[i + 1];
    }
    // y: n node values; deriv, w: scratch of n; out[stride * j] = dy/dx at node j (OpenMM's evaluateSplineDerivative)
    void node_derivatives(const double* y, double* deriv, double* w, double* out, int stride) const {
        if (!periodic) {
            w[0] = 0.0;
            for (int i = 1; i < n - 1; i++)
                w[i] = 6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]));
            w[n - 1] = 0.0;
            solve(w, deriv);
        } else {
            if (std::fabs(y[0] - y[n - 1]) > 1e-15 + 1e-15 * std::fabs(y[n - 1]))  // OpenMM's notEqual
                throw std::runtime_error("createPeriodicSpline: the first and last points must have the same value");
            w[0] = 6.0 * ((y[1] - y[0]) / (x[1] - x[0]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]));
            for (int i = 1; i < n - 1; i++)
                w[i] = 6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]));
            solve(w, deriv);
            double scale = (deriv[0] + sm_beta * deriv[m - 1] / sm_gamma) / sm_den;
            for (int i = 0; i < m; i++)
                deriv[i] -= scale * z[i];
            deriv[m] = deriv[0];
        }
        for (int j = 0; j < n; j++) {
            const Node& node = nodes[j];
            out[(size_t) stride * j] = node.dadx * y[node.lower] - node.dadx * y[node.upper] +
                (node.weight_lower * deriv[node.lower] + node.weight_upper * deriv[node.upper]) * node.dx / 6.0;
        }
    }
};
