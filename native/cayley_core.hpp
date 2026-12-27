/* Reentrant Cayley / normal-mode / velocity-Verlet free-ring propagator core. */
#ifndef PYRPMD_CAYLEY_CORE_HPP
#define PYRPMD_CAYLEY_CORE_HPP

#include "py_compat.hpp"
#include "ring_fft.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

inline constexpr Py_ssize_t kCacheLineDoubles = 16;
inline constexpr Py_ssize_t kOmpMinCayleyElements = 16384;
inline constexpr Py_ssize_t kOmpCayleyWorkPerThread = 16384;
inline constexpr Py_ssize_t kOmpMinCoordWork = 16384;
inline constexpr Py_ssize_t kOmpMinSampleFreeElements = 4096;
inline constexpr Py_ssize_t kOmpMinKickElements = 131072;
inline constexpr const char* kCayleyCapsuleName = "pyrpmd.Cayley.v1";

struct Cayley {
    Py_ssize_t beads, nd;
    int threads, scheme; // 0: Cayley BCB; 1: exact normal-mode BAB; 2: full VV.
    double dt, alpha, omega2;
    std::vector<double> mass, invdiag, lower, z1, z2;
    // Per-Cartesian-coordinate copies of mass[j/3] and dt*m*omega2. They hold
    // exactly the values the original per-coordinate expressions computed.
    std::vector<double> coordinate_mass, spring_kick;
    std::vector<double> exact_a, exact_b, exact_c;
    std::vector<double> half_a, half_b, half_c;
    std::unique_ptr<RingFFT> fourier;
    bool spectral_exact = false;
    double si[4];

    Cayley(std::vector<double> m, double beta, Py_ssize_t p, double h, int nt, int mode = 0)
        : beads(p), nd(3 * static_cast<Py_ssize_t>(m.size())), threads(nt), scheme(mode),
          dt(h), alpha(.25 * h * h * (p / beta) * (p / beta)), omega2((p / beta) * (p / beta)),
          mass(std::move(m)), invdiag(static_cast<size_t>(p), 1.),
          lower(static_cast<size_t>(p), 0.), z1(static_cast<size_t>(p), 0.),
          z2(static_cast<size_t>(p), 0.) {
        si[0] = si[3] = 1.;
        si[1] = si[2] = 0.;
        coordinate_mass.resize(static_cast<size_t>(nd));
        spring_kick.resize(static_cast<size_t>(nd));
        for (Py_ssize_t j = 0; j < nd; ++j) {
            coordinate_mass[static_cast<size_t>(j)] = mass[static_cast<size_t>(j / 3)];
            spring_kick[static_cast<size_t>(j)] = dt * coordinate_mass[static_cast<size_t>(j)] * omega2;
        }
        if (scheme != 2) {
            fourier = std::make_unique<RingFFT>(p);
            half_a.resize(static_cast<size_t>(p));
            half_b.resize(static_cast<size_t>(p));
            half_c.resize(static_cast<size_t>(p));
            const double pi = std::acos(-1.);
            for (Py_ssize_t k = 0; k < p; ++k) {
                // Mirror frequencies explicitly, including the odd-P pair.
                const double w = 2. * p / beta * std::sin(pi * std::min(k, p - k) / p);
                const double theta = .5 * h * w;
                if (scheme == 1) {
                    half_a[static_cast<size_t>(k)] = std::cos(theta);
                    half_b[static_cast<size_t>(k)] = theta == 0. ? .5 * h : .5 * h * std::sin(theta) / theta;
                    half_c[static_cast<size_t>(k)] = w * std::sin(theta);
                } else {
                    const double den = std::sqrt(1. + theta * theta);
                    half_a[static_cast<size_t>(k)] = 1. / den;
                    half_b[static_cast<size_t>(k)] = .5 * h / den;
                    half_c[static_cast<size_t>(k)] = .5 * h * w * w / den;
                }
            }
        }
        if (scheme == 1) {
            // Keep the circulant sum for small rings and direct DFT plans.
            spectral_exact = p >= 32 && fourier->leaf_size < p;
            if (spectral_exact) {
                exact_a.resize(static_cast<size_t>(p));
                exact_b.resize(static_cast<size_t>(p));
                exact_c.resize(static_cast<size_t>(p));
                const double pi = std::acos(-1.);
                for (Py_ssize_t k = 0; k < p; ++k) {
                    const double w = 2. * p / beta * std::sin(pi * std::min(k, p - k) / p);
                    const double theta = h * w;
                    exact_a[static_cast<size_t>(k)] = std::cos(theta);
                    exact_b[static_cast<size_t>(k)] = theta == 0. ? h : h * std::sin(theta) / theta;
                    exact_c[static_cast<size_t>(k)] = w * std::sin(theta);
                }
                return;
            }
            exact_a.assign(static_cast<size_t>(p), 0.);
            exact_b.assign(static_cast<size_t>(p), 0.);
            exact_c.assign(static_cast<size_t>(p), 0.);
            const double pi = std::acos(-1.);
            for (Py_ssize_t delta = 0; delta < p; ++delta) {
                for (Py_ssize_t k = 0; k < p; ++k) {
                    const double w = 2. * p / beta * std::sin(pi * k / p), theta = h * w;
                    const double weight = std::cos(2. * pi * k * delta / p) / p;
                    const double b = theta == 0. ? h : h * (std::sin(theta) / theta);
                    exact_a[static_cast<size_t>(delta)] += weight * std::cos(theta);
                    exact_b[static_cast<size_t>(delta)] += weight * b;
                    exact_c[static_cast<size_t>(delta)] += weight * w * std::sin(theta);
                }
            }
            double sa = 0., sb = 0., sc = 0.;
            for (Py_ssize_t k = 0; k < p; ++k) {
                sa += exact_a[static_cast<size_t>(k)];
                sb += exact_b[static_cast<size_t>(k)];
                sc += exact_c[static_cast<size_t>(k)];
            }
            exact_a[0] += 1. - sa;
            exact_b[0] += h - sb;
            exact_c[0] -= sc;
            return;
        }
        if (scheme == 2) return;
        if (p < 3) return;
        const double d = 1. + 2. * alpha;
        invdiag[0] = 1. / d;
        for (Py_ssize_t k = 1; k < p; k++) {
            lower[static_cast<size_t>(k)] = -alpha * invdiag[static_cast<size_t>(k - 1)];
            invdiag[static_cast<size_t>(k)] = 1. / (d + alpha * lower[static_cast<size_t>(k)]);
        }
        z1[0] = -alpha;
        z2[static_cast<size_t>(p - 1)] = -alpha;
        solve(z1.data());
        solve(z2.data());
        const double a = 1. + z1[static_cast<size_t>(p - 1)], b = z2[static_cast<size_t>(p - 1)];
        const double c = z1[0], d2 = 1. + z2[0];
        const double det = a * d2 - b * c;
        if (!(det > 0.) || !std::isfinite(det)) throw std::runtime_error("Cayley factorization lost precision");
        si[0] = d2 / det;
        si[1] = -b / det;
        si[2] = -c / det;
        si[3] = a / det;
    }

    void solve(double* x) const {
        for (Py_ssize_t k = 1; k < beads; k++) x[k] -= lower[static_cast<size_t>(k)] * x[k - 1];
        x[beads - 1] *= invdiag[static_cast<size_t>(beads - 1)];
        for (Py_ssize_t k = beads - 1; k-- > 0;) x[k] = (x[k] + alpha * x[k + 1]) * invdiag[static_cast<size_t>(k)];
    }

    Py_ssize_t spectral_workspace() const {
        return (fourier->radix2 ? 4 : 6) * beads;
    }

    Py_ssize_t workspace_size() const {
        return (spectral_exact ? spectral_workspace() : scheme == 1 ? 2 * beads : scheme == 0 ? beads + 2 : beads) * nd;
    }

    void propagate(double* q, double* p, double* workspace) const { propagate(q, q, p, workspace); }

    void propagate_serial(const double* q0, double* q, double* p, double* workspace) const {
        if (scheme == 0 && beads >= 3) {
            cayley_rows(q0, q, p, workspace, 0, nd);
            return;
        }
        for (Py_ssize_t j = 0; j < nd; j++) propagate_coordinate(q0, q, p, workspace, j);
    }

    void propagate(const double* q0, double* q, double* p, double* workspace) const {
        if (scheme == 0 && beads >= 3) {
            const Py_ssize_t blocks = (nd + kCacheLineDoubles - 1) / kCacheLineDoubles;
            if (threads > 1 && beads * nd >= kOmpMinCayleyElements && blocks >= 2) {
                const Py_ssize_t work_threads = std::max<Py_ssize_t>(2, (beads * nd) / kOmpCayleyWorkPerThread);
                const int nthreads = static_cast<int>(std::min<Py_ssize_t>({threads, blocks, work_threads}));
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#else
                (void)nthreads;
#endif
                {
#ifdef _OPENMP
                    const Py_ssize_t team = omp_get_num_threads(), rank = omp_get_thread_num();
#else
                    const Py_ssize_t team = 1, rank = 0;
#endif
                    const Py_ssize_t b0 = (rank * blocks) / team, b1 = ((rank + 1) * blocks) / team;
                    const Py_ssize_t j0 = b0 * kCacheLineDoubles, j1 = std::min(nd, b1 * kCacheLineDoubles);
                    if (j0 < j1) cayley_rows(q0, q, p, workspace, j0, j1);
                }
            } else {
                cayley_rows(q0, q, p, workspace, 0, nd);
            }
            return;
        }
        const Py_ssize_t coord_work = (scheme == 1 && !spectral_exact) ? beads * beads * nd : beads * nd;
        const Py_ssize_t blocks = (nd + kCacheLineDoubles - 1) / kCacheLineDoubles;
        if (threads > 1 && coord_work >= kOmpMinCoordWork && blocks >= 2) {
            const Py_ssize_t work_threads = std::max<Py_ssize_t>(2, coord_work / kOmpMinCoordWork);
            const int nthreads = static_cast<int>(std::min<Py_ssize_t>({threads, blocks, work_threads}));
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#else
            (void)nthreads;
#endif
            {
#ifdef _OPENMP
                const Py_ssize_t team = omp_get_num_threads(), rank = omp_get_thread_num();
#else
                const Py_ssize_t team = 1, rank = 0;
#endif
                const Py_ssize_t b0 = (rank * blocks) / team, b1 = ((rank + 1) * blocks) / team;
                const Py_ssize_t j0 = b0 * kCacheLineDoubles, j1 = std::min(nd, b1 * kCacheLineDoubles);
                for (Py_ssize_t j = j0; j < j1; j++) propagate_coordinate(q0, q, p, workspace, j);
            }
        } else {
            for (Py_ssize_t j = 0; j < nd; j++) propagate_coordinate(q0, q, p, workspace, j);
        }
    }

    void cayley_rows(const double* q0, double* q, double* p, double* x, Py_ssize_t j0, Py_ssize_t j1) const {
        const Py_ssize_t n = beads, dims = nd;
        double* lx = x + (n + 2) * j0;
        for (Py_ssize_t jb = j0; jb < j1; jb += kCacheLineDoubles) {
            const Py_ssize_t w = std::min(kCacheLineDoubles, j1 - jb);
            double* c1 = lx + n * w;
            double* c2 = c1 + w;
            const double* m = coordinate_mass.data() + jb;
            for (Py_ssize_t k = 0; k < n; k++) {
                const double* qk = q0 + k * dims + jb;
                const double* pk = p + k * dims + jb;
                double* xk = lx + k * w;
                for (Py_ssize_t jj = 0; jj < w; jj++) xk[jj] = qk[jj] + .5 * dt * pk[jj] / m[jj];
            }
            for (Py_ssize_t k = 1; k < n; k++) {
                const double l = lower[static_cast<size_t>(k)];
                double* xk = lx + k * w;
                const double* xp = xk - w;
                for (Py_ssize_t jj = 0; jj < w; jj++) xk[jj] -= l * xp[jj];
            }
            {
                const double d = invdiag[static_cast<size_t>(n - 1)];
                double* xk = lx + (n - 1) * w;
                for (Py_ssize_t jj = 0; jj < w; jj++) xk[jj] *= d;
            }
            for (Py_ssize_t k = n - 1; k-- > 0;) {
                const double d = invdiag[static_cast<size_t>(k)];
                double* xk = lx + k * w;
                const double* xn = xk + w;
                for (Py_ssize_t jj = 0; jj < w; jj++) xk[jj] = (xk[jj] + alpha * xn[jj]) * d;
            }
            {
                const double* last = lx + (n - 1) * w;
                for (Py_ssize_t jj = 0; jj < w; jj++) {
                    c1[jj] = si[0] * last[jj] + si[1] * lx[jj];
                    c2[jj] = si[2] * last[jj] + si[3] * lx[jj];
                }
            }
            for (Py_ssize_t k = 0; k < n; k++) {
                const double a = z1[static_cast<size_t>(k)], b = z2[static_cast<size_t>(k)];
                double* xk = lx + k * w;
                for (Py_ssize_t jj = 0; jj < w; jj++) xk[jj] -= a * c1[jj] + b * c2[jj];
            }
            const double* f = spring_kick.data() + jb;
            for (Py_ssize_t k = 0; k < n; k++) {
                const double* xk = lx + k * w;
                const double* xm = lx + (k == 0 ? n - 1 : k - 1) * w;
                const double* xp = lx + (k + 1 == n ? 0 : k + 1) * w;
                const double* qk0 = q0 + k * dims + jb;
                double* qk = q + k * dims + jb;
                double* pk = p + k * dims + jb;
                for (Py_ssize_t jj = 0; jj < w; jj++) {
                    qk[jj] = 2. * xk[jj] - qk0[jj];
                    pk[jj] -= f[jj] * (2. * xk[jj] - xm[jj] - xp[jj]);
                }
            }
        }
    }

    void propagate_coordinate(const double* q0, double* q, double* p, double* workspace, Py_ssize_t j) const {
        const Py_ssize_t n = beads, dims = nd;
        const double m = mass[static_cast<size_t>(j / 3)];
        if (n == 1) { q[j] = q0[j] + dt * p[j] / m; return; }
        if (scheme == 1) {
            if (spectral_exact) {
                double* qr = workspace + j * spectral_workspace();
                double* qi = qr + n;
                double* pr = qi + n;
                double* pi = pr + n;
                double* temporary = pi + n;
                for (Py_ssize_t b = 0; b < n; ++b) { qr[b] = q0[b * dims + j]; pr[b] = p[b * dims + j]; qi[b] = pi[b] = 0.; }
                fourier->transform(qr, qi, temporary);
                fourier->transform(pr, pi, temporary);
                for (Py_ssize_t k = 0; k < n; ++k) {
                    const size_t kk = static_cast<size_t>(k);
                    const double xr = qr[k], xi = qi[k], vr = pr[k], vi = pi[k];
                    qr[k] = exact_a[kk] * xr + exact_b[kk] * vr / m;
                    qi[k] = exact_a[kk] * xi + exact_b[kk] * vi / m;
                    pr[k] = exact_a[kk] * vr - exact_c[kk] * m * xr;
                    pi[k] = exact_a[kk] * vi - exact_c[kk] * m * xi;
                }
                fourier->transform(qr, qi, temporary, true);
                fourier->transform(pr, pi, temporary, true);
                for (Py_ssize_t b = 0; b < n; ++b) { q[b * dims + j] = qr[b]; p[b * dims + j] = pr[b]; }
                return;
            }
            double* qnew = workspace + 2 * j * n;
            double* pnew = qnew + n;
            for (Py_ssize_t b = 0; b < n; ++b) {
                double x = 0., v = 0.;
                for (Py_ssize_t k = 0; k < n; ++k) {
                    const size_t d = static_cast<size_t>(b >= k ? b - k : b + n - k);
                    const Py_ssize_t index = k * dims + j;
                    x += exact_a[d] * q0[index] + exact_b[d] * p[index] / m;
                    v += exact_a[d] * p[index] - exact_c[d] * m * q0[index];
                }
                qnew[b] = x;
                pnew[b] = v;
            }
            for (Py_ssize_t b = 0; b < n; ++b) { q[b * dims + j] = qnew[b]; p[b * dims + j] = pnew[b]; }
            return;
        }
        if (scheme == 2) {
            double* qnew = workspace + j * n;
            const double factor = .5 * dt * m * omega2;
            for (Py_ssize_t b = 0; b < n; ++b) {
                const Py_ssize_t index = b * dims + j;
                const Py_ssize_t before = b == 0 ? n - 1 : b - 1, after = b + 1 == n ? 0 : b + 1;
                p[index] -= factor * (2. * q0[index] - q0[before * dims + j] - q0[after * dims + j]);
                qnew[b] = q0[index] + dt * p[index] / m;
            }
            for (Py_ssize_t b = 0; b < n; ++b) {
                const Py_ssize_t index = b * dims + j;
                const Py_ssize_t before = b == 0 ? n - 1 : b - 1, after = b + 1 == n ? 0 : b + 1;
                q[index] = qnew[b];
                p[index] -= factor * (2. * qnew[b] - qnew[before] - qnew[after]);
            }
            return;
        }
        // Cayley P=2; P>=3 uses cayley_rows.
        double* x = workspace + j * n;
        for (Py_ssize_t k = 0; k < n; k++) x[k] = q0[k * dims + j] + .5 * dt * p[k * dims + j] / m;
        const double a = x[0], b = x[1], den = 1. + 4. * alpha;
        x[0] = ((1. + 2. * alpha) * a + 2. * alpha * b) / den;
        x[1] = (2. * alpha * a + (1. + 2. * alpha) * b) / den;
        for (Py_ssize_t k = 0; k < n; k++) {
            q[k * dims + j] = 2. * x[k] - q0[k * dims + j];
            p[k * dims + j] -= dt * m * omega2 * (2. * x[k] - x[(k + n - 1) % n] - x[(k + 1) % n]);
        }
    }

    void sample_free(double* q, double* p, const double* noise, const double* decay,
                     const double* amplitude, const unsigned char* fixed, double* work) const {
        sample_free(q, q, p, noise, decay, amplitude, fixed, work);
    }

    void sample_free(const double* q0, double* q, double* p, const double* noise, const double* decay,
                     const double* amplitude, const unsigned char* fixed, double* work) const {
        const Py_ssize_t n = beads, dims = nd;
        const double scale0 = std::sqrt(static_cast<double>(n)), scale = std::sqrt(.5 * n);
        const auto run_coordinate = [&](Py_ssize_t j) {
            if (fixed[j / 3]) {
                if (q != q0) for (Py_ssize_t b = 0; b < n; ++b) q[b * dims + j] = q0[b * dims + j];
                return;
            }
            const double m = mass[static_cast<size_t>(j / 3)];
            double* qr = work + 6 * j * n;
            double* qi = qr + n;
            double* pr = qi + n;
            double* pi = pr + n;
            double* temporary = pi + n;
            for (Py_ssize_t b = 0; b < n; ++b) { qr[b] = q0[b * dims + j]; pr[b] = p[b * dims + j]; qi[b] = pi[b] = 0.; }
            fourier->transform(qr, qi, temporary);
            fourier->transform(pr, pi, temporary);
            for (Py_ssize_t k = 0; k < n; ++k) {
                const size_t kk = static_cast<size_t>(k);
                const double xr = qr[k], xi = qi[k], vr = pr[k], vi = pi[k];
                const double x = half_a[kk] * xr + half_b[kk] * vr / m;
                const double y = half_a[kk] * xi + half_b[kk] * vi / m;
                double u = half_a[kk] * vr - half_c[kk] * m * xr;
                double v = half_a[kk] * vi - half_c[kk] * m * xi;
                Py_ssize_t mode;
                double nr, ni;
                if (k == 0) { mode = 0; nr = scale0 * noise[j]; ni = 0.; }
                else if (n % 2 == 0 && k == n / 2) { mode = n - 1; nr = scale0 * noise[(n - 1) * dims + j]; ni = 0.; }
                else {
                    const Py_ssize_t frequency = std::min(k, n - k);
                    mode = 2 * frequency - 1;
                    nr = scale * noise[mode * dims + j];
                    ni = (k < n - k ? -scale : scale) * noise[(mode + 1) * dims + j];
                }
                const Py_ssize_t sine_mode = (k == 0 || (n % 2 == 0 && k == n / 2)) ? mode : mode + 1;
                u = decay[mode] * u + amplitude[mode] * nr;
                v = decay[sine_mode] * v + amplitude[sine_mode] * ni;
                qr[k] = half_a[kk] * x + half_b[kk] * u / m;
                qi[k] = half_a[kk] * y + half_b[kk] * v / m;
                pr[k] = half_a[kk] * u - half_c[kk] * m * x;
                pi[k] = half_a[kk] * v - half_c[kk] * m * y;
            }
            fourier->transform(qr, qi, temporary, true);
            fourier->transform(pr, pi, temporary, true);
            for (Py_ssize_t b = 0; b < n; ++b) { q[b * dims + j] = qr[b]; p[b * dims + j] = pr[b]; }
        };
        const Py_ssize_t blocks = (dims + kCacheLineDoubles - 1) / kCacheLineDoubles;
        if (threads > 1 && n * dims >= kOmpMinSampleFreeElements && blocks >= 2) {
            const int nthreads = static_cast<int>(std::min<Py_ssize_t>(threads, blocks));
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#else
            (void)nthreads;
#endif
            {
#ifdef _OPENMP
                const Py_ssize_t team = omp_get_num_threads(), rank = omp_get_thread_num();
#else
                const Py_ssize_t team = 1, rank = 0;
#endif
                const Py_ssize_t b0 = (rank * blocks) / team, b1 = ((rank + 1) * blocks) / team;
                const Py_ssize_t j0 = b0 * kCacheLineDoubles, j1 = std::min(dims, b1 * kCacheLineDoubles);
                for (Py_ssize_t j = j0; j < j1; ++j) run_coordinate(j);
            }
        } else {
            for (Py_ssize_t j = 0; j < dims; ++j) run_coordinate(j);
        }
    }
};

#endif // PYRPMD_CAYLEY_CORE_HPP
