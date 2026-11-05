// M2 / K2 (a) probe (2026-11-05): the layout of OpenMM's SplineFitter 2D / 3D coefficients, found by comparing a
// candidate evaluation with SplineFitter::evaluate2DSpline / evaluate3DSpline on random points (natural and periodic).
// Candidate (Numerical Recipes bcuint layout): cell (i, j), t = (u - x_i) / (x_{i+1} - x_i), s likewise in y,
//   f = sum_{a,b} c[cell][a + 4 b] t^a s^b ... both index orders tried; the one matching to rounding is reported.
#include "openmm/internal/SplineFitter.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace OpenMM;

static double eval2(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::vector<double>>& c,
                    double u, double v, int order) {
    int nx = x.size(), ny = y.size();
    int i = 0, j = 0;
    while (i < nx - 2 && u > x[i + 1]) i++;
    while (j < ny - 2 && v > y[j + 1]) j++;
    double t = (u - x[i]) / (x[i + 1] - x[i]), s = (v - y[j]) / (y[j + 1] - y[j]);
    const std::vector<double>& cc = c[i + (nx - 1) * j];
    double f = 0;
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++)
            f += (order == 0 ? cc[a + 4 * b] : cc[4 * a + b]) * pow(t, a) * pow(s, b);
    return f;
}

int main() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> U(0, 1);
    for (int periodic = 0; periodic < 2; periodic++) {
        int nx = 9, ny = 7;
        std::vector<double> x(nx), y(ny), val(nx * ny);
        for (int i = 0; i < nx; i++) x[i] = -1.0 + 2.0 * i / (nx - 1);
        for (int j = 0; j < ny; j++) y[j] = 0.5 + 1.5 * j / (ny - 1);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) val[i + nx * j] = sin(3 * x[i]) * cos(2 * y[j]) + 0.3 * x[i] * y[j];
        if (periodic) {
            for (int j = 0; j < ny; j++) val[nx - 1 + nx * j] = val[nx * j];
            for (int i = 0; i < nx; i++) val[i + nx * (ny - 1)] = val[i];
        }
        std::vector<std::vector<double>> c;
        SplineFitter::create2DSpline(x, y, val, periodic, c);
        double worst[2] = {0, 0};
        for (int k = 0; k < 2000; k++) {
            double u = -1 + 2 * U(rng), v = 0.5 + 1.5 * U(rng);
            double ref = SplineFitter::evaluate2DSpline(x, y, val, c, u, v);
            for (int o = 0; o < 2; o++) worst[o] = fmax(worst[o], fabs(eval2(x, y, c, u, v, o) - ref));
        }
        printf("2D %s: %zu coefficient sets of %zu; max |candidate - evaluate2DSpline|: order a+4b %.2e, 4a+b %.2e\n",
               periodic ? "periodic" : "natural", c.size(), c[0].size(), worst[0], worst[1]);
    }
    return 0;
}
