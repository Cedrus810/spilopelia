// Interleaved wall time: OpenMM create2DSpline vs ost_spline2d_mt (nthreads 1/4/8/16), preallocated output, 60 reps,
// 211x111 and 101x101 periodic. Median and min, ms.
#include "openmm/internal/SplineFitter.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace OpenMM; using namespace std;
extern "C" int ost_spline2d_mt(int, int, const double*, const double*, const double*, int, double*, int);
static double now() { return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    for (auto sh : {make_pair(211, 111), make_pair(101, 101)}) {
        int nx = sh.first, ny = sh.second; vector<double> X(nx), Y(ny), V(nx * ny);
        for (int i = 0; i < nx; i++) X[i] = -M_PI + 2 * M_PI * i / (nx - 1);
        for (int i = 0; i < ny; i++) Y[i] = -M_PI + 2 * M_PI * i / (ny - 1);
        mt19937 g(1); normal_distribution<double> n;
        for (auto& v : V) v = n(g);
        for (int j = 0; j < ny; j++) V[nx - 1 + nx * j] = V[nx * j];
        for (int i = 0; i < nx; i++) V[i + nx * (ny - 1)] = V[i];
        vector<double> out(16 * (nx - 1) * (ny - 1));
        int nts[] = {1, 4, 8, 16};
        vector<vector<double>> t(5);
        for (int rep = 0; rep < 60; rep++) {
            vector<vector<double>> c; double a = now(); SplineFitter::create2DSpline(X, Y, V, true, c); t[0].push_back(now() - a);
            for (int k = 0; k < 4; k++) { a = now(); ost_spline2d_mt(nx, ny, X.data(), Y.data(), V.data(), 1, out.data(), nts[k]); t[k + 1].push_back(now() - a); }
        }
        printf("%dx%d:", nx, ny);
        const char* name[] = {"OpenMM", "mt1", "mt4", "mt8", "mt16"};
        for (int k = 0; k < 5; k++) { sort(t[k].begin(), t[k].end()); printf("  %s med %.2f min %.2f", name[k], t[k][30], t[k][0]); }
        printf("\n");
    }
}
