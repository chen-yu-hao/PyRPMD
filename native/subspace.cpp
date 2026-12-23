// Cubic tensor splines and independent subspace ring polymers. MIT license.
// Python owns random draws, adaptation and statistical analysis; no callbacks
// occur in this module. No fast-math: Metropolis decisions need finite checks.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "py_compat.hpp"
#include "ring_fft.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using pyrpmd_native::Buffer;
using pyrpmd_native::ReleaseGIL;

// Cox-de Boor basis and its exact first derivative, using the very same
// not-a-knot knots/coefficient tensor as scipy.interpolate.NdBSpline.
void basis(const std::vector<double>& t, int span, double x, int degree, double* out) {
    double left[4]{}, right[4]{};
    out[0] = 1.;
    for (int j = 1; j <= degree; ++j) {
        left[j] = x - t[static_cast<size_t>(span + 1 - j)];
        right[j] = t[static_cast<size_t>(span + j)] - x;
        double saved = 0.;
        for (int r = 0; r < j; ++r) {
            const double den = right[r + 1] + left[j - r];
            const double term = den == 0. ? 0. : out[r] / den;
            out[r] = saved + right[r + 1] * term;
            saved = left[j - r] * term;
        }
        out[j] = saved;
    }
}

struct Spline {
    int d = 0;
    std::array<std::vector<double>, 3> knots;
    std::array<Py_ssize_t, 3> shape{1, 1, 1};
    std::vector<double> coefficients;

    bool evaluate(const double* raw, double& energy, double* gradient, long long& outside) const {
        double b[3][4]{}, deriv[3][4]{};
        int first[3]{};
        bool clipped = false;
        for (int a = 0; a < d; ++a) {
            const size_t aa = static_cast<size_t>(a);
            if (!std::isfinite(raw[a])) return false;
            const auto& t = knots[aa];
            const double x = std::clamp(raw[a], t[3], t[static_cast<size_t>(shape[aa])]);
            const bool clamp = x != raw[a];
            clipped |= clamp;
            const auto upper_idx = static_cast<Py_ssize_t>(std::upper_bound(t.begin(), t.end(), x) - t.begin()) - 1;
            const int span = static_cast<int>(std::clamp<Py_ssize_t>(upper_idx, 3, shape[aa] - 1));
            first[a] = span - 3;
            basis(t, span, x, 3, b[a]);
            double lower[4]{};
            basis(t, span, x, 2, lower);
            if (!clamp) {
                for (int j = 0; j < 4; ++j) {
                    const size_t i = static_cast<size_t>(first[a] + j);
                    const double l = t[i + 3] - t[i], r = t[i + 4] - t[i + 1];
                    deriv[a][j] = (j > 0 && l > 0 ? 3. * lower[j - 1] / l : 0.)
                                - (j < 3 && r > 0 ? 3. * lower[j] / r : 0.);
                }
            }
        }
        outside += clipped;
        energy = 0.;
        std::fill(gradient, gradient + d, 0.);
        const int count = 1 << (2 * d);
        for (int k = 0; k < count; ++k) {
            const int j[3]{k & 3, (k >> 2) & 3, (k >> 4) & 3};
            Py_ssize_t index = 0;
            double weight = 1.;
            for (int a = 0; a < d; ++a) {
                index = index * shape[static_cast<size_t>(a)] + first[a] + j[a];
                weight *= b[a][j[a]];
            }
            const double c = coefficients[static_cast<size_t>(index)];
            energy += c * weight;
            for (int a = 0; a < d; ++a) {
                double dw = deriv[a][j[a]];
                for (int other = 0; other < d; ++other) if (other != a) dw *= b[other][j[other]];
                gradient[a] += c * dw;
            }
        }
        return std::isfinite(energy) && std::all_of(gradient, gradient + d, [](double x) { return std::isfinite(x); });
    }
};

struct Ring {
    Spline spline;
    int p, d;
    RingFFT fft;
    explicit Ring(int beads, int dimension) : p(beads), d(dimension), fft(beads) {}
    void transform(const double* input, double* output, double* scratch, bool to_beads) const {
        double* real = scratch;
        double* imag = real + p;
        double* temp = imag + p;
        const double root = std::sqrt(static_cast<double>(p)), pair = std::sqrt(p / 2.);
        for (int a = 0; a < d; ++a) {
            std::fill(imag, imag + p, 0.);
            if (to_beads) {
                real[0] = root * input[a];
                for (int k = 1; 2 * k < p; ++k) {
                    real[k] = real[p - k] = pair * input[k * d + a];
                    imag[k] = pair * input[(p - k) * d + a];
                    imag[p - k] = -imag[k];
                }
                if (p % 2 == 0) real[p / 2] = root * input[(p / 2) * d + a];
            } else {
                for (int k = 0; k < p; ++k) real[k] = input[k * d + a];
            }
            fft.transform(real, imag, temp, to_beads);
            if (to_beads) {
                for (int k = 0; k < p; ++k) output[k * d + a] = real[k];
            } else {
                output[a] = real[0] / root;
                for (int k = 1; k < p; ++k) {
                    output[k * d + a] = 2 * k < p ? real[k] / pair
                        : (2 * k == p ? real[k] / root : -imag[k] / pair);
                }
            }
        }
    }
};

constexpr const char* capsule_name = "pyrpmd.subspace.Ring";

Ring* ring_from(PyObject* obj) {
    auto* ring = static_cast<Ring*>(PyCapsule_GetPointer(obj, capsule_name));
    if (!ring) {
        PyErr_Clear();
        throw std::invalid_argument("invalid subspace ring");
    }
    return ring;
}

void destroy(PyObject* obj) {
    auto* ring = static_cast<Ring*>(PyCapsule_GetPointer(obj, capsule_name));
    if (ring) delete ring;
    else PyErr_Clear();
}

int threads_for(int threads, Py_ssize_t batch) {
    if (threads < 1) throw std::invalid_argument("threads must be positive");
#ifndef _OPENMP
    (void)batch;
    return 1;
#else
    return static_cast<int>(std::min<Py_ssize_t>(threads, batch));
#endif
}

PyObject* stats(long long evaluations, long long outside, int threads) {
    return Py_BuildValue("{s:L,s:L,s:i}", "evaluations", evaluations, "outside", outside, "threads", threads);
}

PyObject* create(PyObject*, PyObject* args) {
    PyObject *ko, *co;
    int p;
    if (!PyArg_ParseTuple(args, "OOi", &ko, &co, &p)) return nullptr;
    try {
        if (!PyTuple_Check(ko) || PyTuple_Size(ko) < 1 || PyTuple_Size(ko) > 3 || p < 1) {
            throw std::invalid_argument("one to three knot arrays and positive beads required");
        }
        if (p > std::numeric_limits<int>::max() / 16) {
            throw std::overflow_error("bead count overflows subspace scratch dimensions");
        }
        const int d = static_cast<int>(PyTuple_Size(ko));
        Buffer c(co);
        if (c.view.ndim != d || !c.is_real64()) {
            throw std::invalid_argument("float64 spline coefficient tensor required");
        }
        auto r = std::make_unique<Ring>(p, d);
        r->spline.d = d;
        for (int a = 0; a < d; ++a) {
            Buffer t(PyTuple_GetItem(ko, a));
            if (c.view.shape[a] < 4) {
                throw std::invalid_argument("at least four spline coefficients per axis required");
            }
            if (c.view.shape[a] > std::numeric_limits<int>::max() - 4) {
                throw std::overflow_error("spline axis length exceeds supported index range");
            }
            t.check({c.view.shape[a] + 4}, "d", "subspace buffer dtype or rank mismatch");
            r->spline.shape[static_cast<size_t>(a)] = c.view.shape[a];
            auto& knots = r->spline.knots[static_cast<size_t>(a)];
            knots.assign(t.data(), t.data() + t.view.shape[0]);
            if (!std::all_of(knots.begin(), knots.end(), [](double x) { return std::isfinite(x); })
                    || !std::is_sorted(knots.begin(), knots.end())
                    || !(knots[3] < knots[static_cast<size_t>(c.view.shape[a])])) {
                throw std::invalid_argument("invalid cubic spline knots");
            }
        }
        r->spline.coefficients.assign(c.data(), c.data() + c.size_doubles());
        if (!std::all_of(r->spline.coefficients.begin(), r->spline.coefficients.end(),
                         [](double x) { return std::isfinite(x); })) {
            throw std::invalid_argument("nonfinite spline coefficients");
        }
        PyObject* capsule = PyCapsule_New(r.get(), capsule_name, destroy);
        if (capsule) r.release();
        return capsule;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* evaluate(PyObject*, PyObject* args) {
    PyObject *ro, *xo, *eo, *go;
    int nt;
    if (!PyArg_ParseTuple(args, "OOOOi", &ro, &xo, &eo, &go, &nt)) return nullptr;
    try {
        const auto& r = *ring_from(ro);
        Buffer x(xo), e(eo, true), g(go, true);
        if (x.view.ndim != 2) throw std::invalid_argument("points must have shape (n, dimension)");
        const auto n = x.view.shape[0];
        x.check({n, r.d}, "d", "subspace buffer dtype or rank mismatch");
        e.check({n}, "d", "subspace buffer dtype or rank mismatch");
        g.check({n, r.d}, "d", "subspace buffer dtype or rank mismatch");
        pyrpmd_native::require_disjoint({&x, &e, &g}, "native subspace buffers must not alias");
        nt = threads_for(nt, n);
        long long outside = 0;
        int bad = 0, used = 1;
        {
            ReleaseGIL release;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:outside) reduction(|:bad)
#endif
            {
#ifdef _OPENMP
#pragma omp single
                used = omp_get_num_threads();
#pragma omp for schedule(static)
#endif
                for (Py_ssize_t i = 0; i < n; ++i) {
                    bad |= !r.spline.evaluate(
                        x.data() + i * r.d, e.doubles()[i], g.doubles() + i * r.d, outside);
                }
            }
        }
        if (bad) {
            PyErr_SetString(PyExc_FloatingPointError, "nonfinite subspace spline evaluation");
            return nullptr;
        }
        return stats(n, outside, used);
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* advance(PyObject*, PyObject* args) {
    PyObject *ro, *qo, *po, *fo, *eo, *go, *propo, *so;
    double dt, surface;
    int steps, constrained, nt;
    if (!PyArg_ParseTuple(args, "OOOOOOOdiiiOd", &ro, &qo, &po, &fo, &eo, &go, &propo,
                          &dt, &steps, &constrained, &nt, &so, &surface)) {
        return nullptr;
    }
    try {
        const auto& r = *ring_from(ro);
        Buffer q(qo, true), p(po, true), f(fo, true), e(eo, true), g(go, true), prop(propo);
        if (q.view.ndim != 3 || steps < 1 || steps > std::numeric_limits<int>::max() - 1
                || !std::isfinite(dt) || dt <= 0 || !std::isfinite(surface)) {
            throw std::invalid_argument("invalid propagation shape, steps or time step");
        }
        const auto batch = q.view.shape[0];
        const Py_ssize_t width_ss = pyrpmd_native::checked_mul(
            static_cast<Py_ssize_t>(r.p), static_cast<Py_ssize_t>(r.d), "subspace ring width overflow");
        if (width_ss > std::numeric_limits<int>::max()) {
            throw std::overflow_error("subspace ring width exceeds int range");
        }
        const int width = static_cast<int>(width_ss);
        q.check({batch, r.p, r.d}, "d", "subspace buffer dtype or rank mismatch");
        p.check({batch, r.p, r.d}, "d", "subspace buffer dtype or rank mismatch");
        f.check({batch, r.p, r.d}, "d", "subspace buffer dtype or rank mismatch");
        e.check({batch}, "d", "subspace buffer dtype or rank mismatch");
        g.check({batch, r.p, r.d}, "d", "subspace buffer dtype or rank mismatch");
        prop.check({3, r.p, r.d}, "d", "subspace buffer dtype or rank mismatch");
        std::unique_ptr<Buffer> side;
        if (so != Py_None) {
            side = std::make_unique<Buffer>(so, true);
            side->check({static_cast<Py_ssize_t>(steps) + 1, batch}, "?",
                        "subspace buffer dtype or rank mismatch");
        }
        pyrpmd_native::require_disjoint(
            {&q, &p, &f, &e, &g, &prop, side.get()},
            "native subspace buffers must not alias");
        nt = threads_for(nt, batch);
        const size_t scratch_size = static_cast<size_t>(width) + 4 * static_cast<size_t>(r.p);
        const size_t work_size = pyrpmd_native::checked_mul_size(
            static_cast<size_t>(nt), scratch_size, "subspace scratch overflow");
        std::vector<double> work(work_size);
        const double* cosine = prop.data();
        const double* a = cosine + width;
        const double* b = a + width;
        const double root = std::sqrt(static_cast<double>(r.p));
        long long outside = 0, evaluations = 0;
        int bad = 0, used = 1;
        {
            ReleaseGIL release;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) reduction(+:outside,evaluations) reduction(|:bad)
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#pragma omp single
                used = omp_get_num_threads();
#endif
                double* beads = work.data() + static_cast<size_t>(tid) * scratch_size;
                double* fft_work = beads + width;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Py_ssize_t i = 0; i < batch; ++i) {
                    const Py_ssize_t row_off = i * width_ss;
                    double* qi = q.doubles() + row_off;
                    double* pi = p.doubles() + row_off;
                    double* fi = f.doubles() + row_off;
                    double* gi = g.doubles() + row_off;
                    auto* si = side ? static_cast<bool*>(side->raw()) : nullptr;
                    if (si) si[i] = qi[0] / root > surface;
                    for (int step = 1; step <= steps; ++step) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                        for (int k = 0; k < width; ++k) {
                            const double momentum = pi[k] + .5 * dt * fi[k];
                            const double position = qi[k];
                            qi[k] = cosine[k] * position + a[k] * momentum;
                            pi[k] = b[k] * position + cosine[k] * momentum;
                        }
                        r.transform(qi, beads, fft_work, true);
                        double energy = 0.;
                        bool valid = true;
                        for (int j = 0; j < r.p; ++j) {
                            double value = 0.;
                            valid &= r.spline.evaluate(beads + j * r.d, value, gi + j * r.d, outside);
                            energy += value;
                        }
                        evaluations += r.p;
                        if (!valid) { bad = 1; break; }
                        e.doubles()[i] = energy;
                        r.transform(gi, fi, fft_work, false);
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                        for (int k = 0; k < width; ++k) fi[k] = -fi[k];
                        if (constrained) fi[0] = 0.;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                        for (int k = 0; k < width; ++k) pi[k] += .5 * dt * fi[k];
                        if (si) si[static_cast<Py_ssize_t>(step) * batch + i] = qi[0] / root > surface;
                    }
                }
            }
        }
        if (bad) {
            PyErr_SetString(PyExc_FloatingPointError, "nonfinite subspace trajectory");
            return nullptr;
        }
        return stats(evaluations, outside, used);
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* has_openmp(PyObject*, PyObject*) {
#ifdef _OPENMP
    Py_RETURN_TRUE;
#else
    Py_RETURN_FALSE;
#endif
}

PyMethodDef methods[] = {
    {"create", create, METH_VARARGS, "Create an immutable spline/ring plan."},
    {"evaluate", evaluate, METH_VARARGS, "Evaluate a spline and its analytic gradient."},
    {"advance", advance, METH_VARARGS, "Propagate independent polymers without Python callbacks."},
    {"has_openmp", has_openmp, METH_NOARGS, "Whether this build supports OpenMP."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_subspace", nullptr, -1, methods, nullptr, nullptr, nullptr, nullptr
};

} // namespace

PyMODINIT_FUNC PyInit__subspace() {
    PyObject* m = PyModule_Create(&module);
    if (!m) return nullptr;
#ifdef _OPENMP
    if (PyModule_AddIntConstant(m, "openmp", 1) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
#else
    if (PyModule_AddIntConstant(m, "openmp", 0) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
#endif
    return m;
}
