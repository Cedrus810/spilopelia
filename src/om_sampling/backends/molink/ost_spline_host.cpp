// ost_spline_host.cpp — MOLINK leg M2, decision K2 (a) (user 2026-11-05 "走 a"; docs/design_molink_leg.md): the spline
// coefficients of OpenMM's Continuous{1,2,3}DFunction computed by OpenMM's own SplineFitter (libOpenMM), so a MOLINK
// table module only evaluates them and agrees with path B (CustomCVForce + tabulated function) to rounding.
// Host-only C ABI for ctypes. Layouts (2D found by experiments/2026-11-05_molink_m2_spline/probe.cpp against
// SplineFitter::evaluate2DSpline; 1D / 3D checked the same way there):
//   1D: second derivatives y'' at the n nodes (SplineFitter::createSpline); value on [x_i, x_{i+1}] by the usual
//       cubic-spline formula with y and y''.
//   2D: (nx-1)(ny-1) cells, cell (i, j) at i + (nx-1) j, 16 coefficients c[4a + b], f = sum c[4a+b] t^a s^b,
//       t = (u - x_i) / (x_{i+1} - x_i), s = (v - y_j) / (y_{j+1} - y_j).
//   3D: (nx-1)(ny-1)(nz-1) cells, cell (i, j, k) at i + (nx-1)(j + (ny-1) k), 64 coefficients (layout in the probe).
// Returns 0, or -1 on bad arguments.
#include "openmm/internal/SplineFitter.h"
#include "openmm/OpenMMException.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <thread>
#include <vector>
#include "ost_spline_axis.h"
using OpenMM::SplineFitter;

extern "C" {

int ost_spline1d(int n, const double* x, const double* y, int periodic, double* deriv_out) {
    if (n < 3) return -1;
    std::vector<double> X(x, x + n), Y(y, y + n), d;
    SplineFitter::createSpline(X, Y, periodic != 0, d);
    std::memcpy(deriv_out, d.data(), n * sizeof(double));
    return 0;
}

double ost_spline1d_eval(int n, const double* x, const double* y, const double* deriv, double t) {
    std::vector<double> X(x, x + n), Y(y, y + n), D(deriv, deriv + n);
    return SplineFitter::evaluateSpline(X, Y, D, t);
}

int ost_spline2d(int nx, int ny, const double* x, const double* y, const double* values, int periodic, double* c_out) {
    if (nx < 2 || ny < 2) return -1;
    std::vector<double> X(x, x + nx), Y(y, y + ny), V(values, values + nx * ny);
    std::vector<std::vector<double>> c;
    SplineFitter::create2DSpline(X, Y, V, periodic != 0, c);
    for (size_t i = 0; i < c.size(); i++) std::memcpy(c_out + 16 * i, c[i].data(), 16 * sizeof(double));
    return (int) c.size() == (nx - 1) * (ny - 1) ? 0 : -1;
}

// Multithreaded 2D (2026-11-05; user "修一修"; experiments/2026-11-05_spline_mt/RESULTS.md). OpenMM 8.5.2's
// create2DSpline (openmmapi/src/SplineFitter.cpp, copy in experiments/2026-11-05_spline_mt/upstream/) is single-threaded
// and was ~4 ms for 101x101, ~9.5 ms for 211x111 on the dev host, on the strict critical path at every table commit. Same
// algorithm, same arithmetic in the same order, so the result is bitwise OpenMM's (checked against ost_spline2d):
//  - the row / column 1-D splines and their node derivatives are OpenMM's createSpline / evaluateSplineDerivative code
//    (Axis1D below), with the axis-only quantities (matrix, sweep factors, Sherman-Morrison vector) computed once per
//    axis instead of once per line; rows / columns are independent, so they are spread over threads;
//  - the 16 coefficients of a cell are OpenMM's loop copied verbatim (int weights, sum over m = 0..15 in order),
//    written straight into the flat output. Built with -O3 -ffp-contract=off (libOpenMM's create2DSpline has no FMA).
// nthreads <= 1 runs everything on the calling thread.
static void parallel_for(int n, int nthreads, const std::function<void(int, int)>& body) {
    nthreads = std::max(1, std::min(nthreads, n));
    if (nthreads == 1) {
        body(0, n);
        return;
    }
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(nthreads);
    for (int t = 0; t < nthreads; t++) {
        int lo = (int) ((long long) n * t / nthreads), hi = (int) ((long long) n * (t + 1) / nthreads);
        pool.emplace_back([&, t, lo, hi] {
            try { body(lo, hi); } catch (...) { errors[t] = std::current_exception(); }
        });
    }
    for (auto& th : pool) th.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
}

// One axis of the 2D spline (Axis1D): ost_spline_axis.h (0.8.21: shared with the device fit of ost_geom_bias.cu).

int ost_spline2d_mt(int nx, int ny, const double* x, const double* y, const double* values, int periodic,
                    double* c_out, int nthreads) {
    const int xsize = nx, ysize = ny;
    if (periodic ? (xsize < 3 || ysize < 3) : (xsize < 2 || ysize < 2)) return -1;
    const bool per = periodic != 0;
    try {
        std::vector<double> X(x, x + nx), Y(y, y + ny);
        std::vector<double> d1(xsize * ysize), d2(xsize * ysize), d12(xsize * ysize);
        const Axis1D ax(X, per), ay(Y, per);
        // derivatives with respect to x (rows) and y (columns): independent, one parallel pass each
        parallel_for(ysize, nthreads, [&](int lo, int hi) {
            std::vector<double> deriv(xsize), w(xsize);
            for (int i = lo; i < hi; i++) {
                ax.node_derivatives(values + xsize * i, deriv.data(), w.data(), d1.data() + xsize * i, 1);
            }
        });
        parallel_for(xsize, nthreads, [&](int lo, int hi) {
            std::vector<double> t(ysize), deriv(ysize), w(ysize);
            for (int i = lo; i < hi; i++) {
                for (int j = 0; j < ysize; j++) t[j] = values[i + xsize * j];
                ay.node_derivatives(t.data(), deriv.data(), w.data(), d2.data() + i, xsize);
            }
        });
        // cross derivatives (x-spline of d2 along each row)
        parallel_for(ysize, nthreads, [&](int lo, int hi) {
            std::vector<double> deriv(xsize), w(xsize);
            for (int i = lo; i < hi; i++)
                ax.node_derivatives(d2.data() + xsize * i, deriv.data(), w.data(), d12.data() + xsize * i, 1);
        });
        static const int wt[] = {
            1, 0, -3, 2, 0, 0, 0, 0, -3, 0, 9, -6, 2, 0, -6, 4,
            0, 0, 0, 0, 0, 0, 0, 0, 3, 0, -9, 6, -2, 0, 6, -4,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, -6, 0, 0, -6, 4,
            0, 0, 3, -2, 0, 0, 0, 0, 0, 0, -9, 6, 0, 0, 6, -4,
            0, 0, 0, 0, 1, 0, -3, 2, -2, 0, 6, -4, 1, 0, -3, 2,
            0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 3, -2, 1, 0, -3, 2,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 2, 0, 0, 3, -2,
            0, 0, 0, 0, 0, 0, 3, -2, 0, 0, -6, 4, 0, 0, 3, -2,
            0, 1, -2, 1, 0, 0, 0, 0, 0, -3, 6, -3, 0, 2, -4, 2,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 3, -6, 3, 0, -2, 4, -2,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 3, 0, 0, 2, -2,
            0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 3, -3, 0, 0, -2, 2,
            0, 0, 0, 0, 0, 1, -2, 1, 0, -2, 4, -2, 0, 1, -2, 1,
            0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2, -1, 0, 1, -2, 1,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, -1, 1,
            0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 2, -2, 0, 0, -1, 1
        };
        // coefficients, cell (i, j) at i + j (xsize-1); threads over j
        parallel_for(ysize - 1, nthreads, [&](int lo, int hi) {
            double rhs[16];
            for (int j = lo; j < hi; j++) {
                for (int i = 0; i < xsize - 1; i++) {
                    int nexti = i + 1, nextj = j + 1;
                    double deltax = X[nexti] - X[i];
                    double deltay = Y[nextj] - Y[j];
                    double e[] = {values[i + j * xsize], values[nexti + j * xsize], values[nexti + nextj * xsize], values[i + nextj * xsize]};
                    double e1[] = {d1[i + j * xsize], d1[nexti + j * xsize], d1[nexti + nextj * xsize], d1[i + nextj * xsize]};
                    double e2[] = {d2[i + j * xsize], d2[nexti + j * xsize], d2[nexti + nextj * xsize], d2[i + nextj * xsize]};
                    double e12[] = {d12[i + j * xsize], d12[nexti + j * xsize], d12[nexti + nextj * xsize], d12[i + nextj * xsize]};
                    for (int k = 0; k < 4; k++) {
                        rhs[k] = e[k];
                        rhs[k + 4] = e1[k] * deltax;
                        rhs[k + 8] = e2[k] * deltay;
                        rhs[k + 12] = e12[k] * deltax * deltay;
                    }
                    double* coeff = c_out + 16 * ((size_t) i + (size_t) j * (xsize - 1));
                    for (int k = 0; k < 16; k++) {
                        double sum = 0.0;
                        for (int m = 0; m < 16; m++)
                            sum += wt[k + 16 * m] * rhs[m];
                        coeff[k] = sum;
                    }
                }
            }
        });
    } catch (...) {
        return -2;  // OpenMM refused the input (e.g. periodic ends not equal)
    }
    return 0;
}

double ost_spline2d_eval(int nx, int ny, const double* x, const double* y, const double* values, const double* c_in,
                         double u, double v) {
    std::vector<double> X(x, x + nx), Y(y, y + ny), V(values, values + nx * ny);
    std::vector<std::vector<double>> c((nx - 1) * (ny - 1), std::vector<double>(16));
    for (size_t i = 0; i < c.size(); i++) std::memcpy(c[i].data(), c_in + 16 * i, 16 * sizeof(double));
    return SplineFitter::evaluate2DSpline(X, Y, V, c, u, v);
}

int ost_spline3d(int nx, int ny, int nz, const double* x, const double* y, const double* z, const double* values,
                 int periodic, double* c_out) {
    if (nx < 2 || ny < 2 || nz < 2) return -1;
    std::vector<double> X(x, x + nx), Y(y, y + ny), Z(z, z + nz), V(values, values + nx * ny * nz);
    std::vector<std::vector<double>> c;
    SplineFitter::create3DSpline(X, Y, Z, V, periodic != 0, c);
    for (size_t i = 0; i < c.size(); i++) std::memcpy(c_out + 64 * i, c[i].data(), 64 * sizeof(double));
    return (int) c.size() == (nx - 1) * (ny - 1) * (nz - 1) ? 0 : -1;
}

double ost_spline3d_eval(int nx, int ny, int nz, const double* x, const double* y, const double* z, const double* values,
                         const double* c_in, double u, double v, double w) {
    std::vector<double> X(x, x + nx), Y(y, y + ny), Z(z, z + nz), V(values, values + nx * ny * nz);
    std::vector<std::vector<double>> c((nx - 1) * (ny - 1) * (nz - 1), std::vector<double>(64));
    for (size_t i = 0; i < c.size(); i++) std::memcpy(c[i].data(), c_in + 64 * i, 64 * sizeof(double));
    return SplineFitter::evaluate3DSpline(X, Y, Z, V, c, u, v, w);
}

} // extern "C"
