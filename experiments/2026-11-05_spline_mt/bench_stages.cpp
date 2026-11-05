// Stage timing of the 2D spline (single thread): row splines, column splines, cross, coefficients; 211x111 periodic.
#include "openmm/internal/SplineFitter.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace OpenMM; using namespace std;
static double now() { return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    int nx = 211, ny = 111; vector<double> X(nx), Y(ny), V(nx * ny);
    for (int i = 0; i < nx; i++) X[i] = -M_PI + 2 * M_PI * i / (nx - 1);
    for (int i = 0; i < ny; i++) Y[i] = -M_PI + 2 * M_PI * i / (ny - 1);
    mt19937 g(1); normal_distribution<double> n;
    for (auto& v : V) v = n(g);
    for (int j = 0; j < ny; j++) V[nx - 1 + nx * j] = V[nx * j];
    for (int i = 0; i < nx; i++) V[i + nx * (ny - 1)] = V[i];
    for (int rep = 0; rep < 3; rep++) {
        vector<double> d1(nx * ny), t(nx), deriv(nx);
        double t0 = now(), tspline = 0, teval = 0;
        for (int i = 0; i < ny; i++) {
            for (int j = 0; j < nx; j++) t[j] = V[j + nx * i];
            double a = now(); SplineFitter::createSpline(X, t, true, deriv); double b = now();
            for (int j = 0; j < nx; j++) d1[j + nx * i] = SplineFitter::evaluateSplineDerivative(X, t, deriv, X[j]);
            tspline += b - a; teval += now() - b;
        }
        double t1 = now();
        vector<vector<double>> c; double t2 = now(); SplineFitter::create2DSpline(X, Y, V, true, c); double t3 = now();
        printf("rows: %.3f ms (createSpline %.3f, evaluateSplineDerivative %.3f) | full create2DSpline %.3f ms\n",
               t1 - t0, tspline, teval, t3 - t2);
    }
}
