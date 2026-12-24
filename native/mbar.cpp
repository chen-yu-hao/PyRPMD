// Streaming MBAR reductions. No NumPy C ABI, no global OpenMP configuration.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "py_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using pyrpmd_native::Buffer;
using pyrpmd_native::ReleaseGIL;

struct Accumulator {
    std::vector<double> potentials, probabilities, maximum, scaled, totals, compensation, matrix;
    double objective = 0, objective_compensation = 0;
    Accumulator(size_t k, bool gram)
        : potentials(k),
          probabilities(k),
          maximum(k, -std::numeric_limits<double>::infinity()),
          scaled(k),
          totals(k),
          compensation(k),
          matrix(gram ? k * k : 0) {}
};

void add(double value, double& sum, double& compensation) {
    const double corrected = value - compensation;
    const double next = sum + corrected;
    compensation = (next - sum) - corrected;
    sum = next;
}

void log_add(double value, double& maximum, double& sum) {
    if (value > maximum) {
        sum = sum * std::exp(maximum - value) + 1;
        maximum = value;
    } else {
        sum += std::exp(value - maximum);
    }
}

PyObject* bytes(const std::vector<double>& value) {
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(value.data()),
        static_cast<Py_ssize_t>(value.size() * sizeof(double)));
}

void check_mbar_buffer(const Buffer& buf, int dimensions, bool integer = false) {
    const bool format = buf.view.format && (integer
        ? (!std::strcmp(buf.view.format, "q") || !std::strcmp(buf.view.format, "l"))
        : !std::strcmp(buf.view.format, "d"));
    if (buf.view.ndim != dimensions || buf.view.itemsize != 8 || !format) {
        throw std::invalid_argument("MBAR requires native float64/int64 arrays with the documented ranks");
    }
}

PyObject* reduce(PyObject*, PyObject* args) {
    PyObject *av, *ac, *ak, *ap, *ar, *ai, *af, *an, *at;
    double beta;
    int mode, threads;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOdii",
                          &av, &ac, &ak, &ap, &ar, &ai, &af, &an, &at, &beta, &mode, &threads)) {
        return nullptr;
    }
    try {
        Buffer values(av, false, "MBAR requires contiguous arrays");
        Buffer centers(ac, false, "MBAR requires contiguous arrays");
        Buffer stiffness(ak, false, "MBAR requires contiguous arrays");
        Buffer periods(ap, false, "MBAR requires contiguous arrays");
        Buffer rows(ar, false, "MBAR requires contiguous arrays");
        Buffer indices(ai, false, "MBAR requires contiguous arrays");
        Buffer free(af, false, "MBAR requires contiguous arrays");
        Buffer counts(an, false, "MBAR requires contiguous arrays");
        Buffer target(at, false, "MBAR requires contiguous arrays");

        check_mbar_buffer(values, 2);
        check_mbar_buffer(centers, 2);
        check_mbar_buffer(stiffness, 3);
        check_mbar_buffer(periods, 1);
        check_mbar_buffer(rows, 1, true);
        check_mbar_buffer(indices, 1, true);
        check_mbar_buffer(free, 1);
        check_mbar_buffer(counts, 1);
        check_mbar_buffer(target, 1);

        const bool umbrella = centers.size_doubles() != 0;
        const Py_ssize_t k = rows.size_doubles();
        const Py_ssize_t d = umbrella ? values.view.shape[1] : 0;
        const Py_ssize_t source_n = values.view.shape[umbrella ? 0 : 1];
        const Py_ssize_t n = indices.size_doubles() ? indices.size_doubles() : source_n;
        const Py_ssize_t source_k = umbrella ? centers.view.shape[0] : values.view.shape[0];

        if (k < 1 || n < 1 || mode < 0 || mode > 3 || threads < 1 || threads > 1024
                || free.size_doubles() != k || counts.size_doubles() != k || target.size_doubles() != n
                || !std::isfinite(beta) || beta <= 0) {
            throw std::invalid_argument("invalid MBAR reduction dimensions/options");
        }
        if (k > PY_SSIZE_T_MAX / k / 8 || (mode == 3 && n > PY_SSIZE_T_MAX / k / 8)) {
            throw std::overflow_error("MBAR output size overflow");
        }
        if (umbrella && (d < 1 || d > 3 || centers.view.shape[1] != d || periods.size_doubles() != d
                || stiffness.view.shape[0] != source_k
                || stiffness.view.shape[1] != d
                || stiffness.view.shape[2] != d)) {
            throw std::invalid_argument("invalid harmonic umbrella dimensions");
        }
        for (Py_ssize_t j = 0; j < k; ++j) {
            if (rows.ints()[j] < 0 || rows.ints()[j] >= source_k || counts.data()[j] <= 0
                    || !std::isfinite(counts.data()[j]) || !std::isfinite(free.data()[j])) {
                throw std::invalid_argument("invalid MBAR state index/count/free energy");
            }
        }
        for (Py_ssize_t j = 0; j < indices.size_doubles(); ++j) {
            if (indices.ints()[j] < 0 || indices.ints()[j] >= source_n) {
                throw std::invalid_argument("MBAR sample index out of range");
            }
        }
        for (Py_ssize_t j = 0; j < periods.size_doubles(); ++j) {
            if (!std::isfinite(periods.data()[j]) || periods.data()[j] < 0) {
                throw std::invalid_argument("invalid MBAR period");
            }
        }
        // Never create more workers than samples; each owns only O(K^2) scratch.
        threads = std::min<int>(threads, static_cast<int>(std::min<Py_ssize_t>(n, 1024)));
#ifndef _OPENMP
        threads = 1;
#endif
        const size_t ks = static_cast<size_t>(k);
        const size_t ns = static_cast<size_t>(n);
        std::vector<Accumulator> local;
        local.reserve(static_cast<size_t>(threads));
        for (int i = 0; i < threads; ++i) local.emplace_back(ks, mode > 0);
        std::vector<double> logn(ks), update(ks), gradient(ks);
        std::vector<double> matrix(mode > 0 ? ks * ks : 0);
        std::vector<double> logweights(mode >= 2 ? ns : 0);
        std::vector<double> state_weights(mode == 3 ? ns * ks : 0);
        for (Py_ssize_t i = 0; i < k; ++i) logn[static_cast<size_t>(i)] = std::log(counts.data()[i]);
        std::atomic<bool> invalid{false};
        int actual_threads = 1;
        double objective = 0;
        {
            ReleaseGIL release;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
            {
                int thread = 0;
#ifdef _OPENMP
                thread = omp_get_thread_num();
#pragma omp single
                actual_threads = omp_get_num_threads();
#endif
                auto& acc = local[static_cast<size_t>(thread)];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Py_ssize_t sample = 0; sample < n; ++sample) {
                    const Py_ssize_t index = indices.size_doubles() ? indices.ints()[sample] : sample;
                    double common = std::numeric_limits<double>::infinity();
                    for (Py_ssize_t i = 0; i < k; ++i) {
                        const size_t ii = static_cast<size_t>(i);
                        const auto state = rows.ints()[i];
                        double energy = 0;
                        if (umbrella) {
                            double delta[3];
                            for (Py_ssize_t axis = 0; axis < d; ++axis) {
                                double v = values.data()[index * d + axis] - centers.data()[state * d + axis];
                                const double period = periods.data()[axis];
                                if (period > 0) v -= period * std::floor(v / period + .5);
                                delta[axis] = v;
                            }
                            for (Py_ssize_t a = 0; a < d; ++a) {
                                for (Py_ssize_t b = 0; b < d; ++b) {
                                    energy += delta[a] * stiffness.data()[(state * d + a) * d + b] * delta[b];
                                }
                            }
                            energy *= .5 * beta;
                        } else {
                            energy = values.data()[state * source_n + index];
                        }
                        if (!std::isfinite(energy)) invalid = true;
                        acc.potentials[ii] = energy;
                        common = std::min(common, energy);
                    }
                    double maximum = -std::numeric_limits<double>::infinity();
                    for (Py_ssize_t i = 0; i < k; ++i) {
                        const size_t ii = static_cast<size_t>(i);
                        maximum = std::max(maximum, logn[ii] + free.data()[i] - (acc.potentials[ii] - common));
                    }
                    double denominator = 0;
                    for (Py_ssize_t i = 0; i < k; ++i) {
                        const size_t ii = static_cast<size_t>(i);
                        acc.probabilities[ii] = std::exp(logn[ii] + free.data()[i] - (acc.potentials[ii] - common) - maximum);
                        denominator += acc.probabilities[ii];
                    }
                    const double logd = maximum + std::log(denominator);
                    add(logd, acc.objective, acc.objective_compensation);
                    for (Py_ssize_t i = 0; i < k; ++i) {
                        const size_t ii = static_cast<size_t>(i);
                        log_add(-(acc.potentials[ii] - common) - logd, acc.maximum[ii], acc.scaled[ii]);
                        const double p = acc.probabilities[ii] / denominator;
                        add(p, acc.totals[ii], acc.compensation[ii]);
                        acc.probabilities[ii] = mode >= 2 ? p / counts.data()[i] : p;
                        if (mode == 3) state_weights[static_cast<size_t>(sample) * ks + ii] = acc.probabilities[ii];
                    }
                    if (mode > 0) {
                        for (Py_ssize_t i = 0; i < k; ++i) {
                            const size_t ii = static_cast<size_t>(i);
                            const double p = acc.probabilities[ii];
                            // Exact zeros need no outer-product work; no probability cutoff.
                            if (p == 0) continue;
                            double* row = acc.matrix.data() + ii * ks;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                            for (Py_ssize_t j = 0; j <= i; ++j) row[j] += p * acc.probabilities[static_cast<size_t>(j)];
                        }
                    }
                    if (mode >= 2) {
                        if (!std::isfinite(target.data()[sample])) invalid = true;
                        logweights[static_cast<size_t>(sample)] = -target.data()[sample] + common - logd;
                    }
                }
            }
            for (Py_ssize_t i = 0; i < k; ++i) {
                const size_t ii = static_cast<size_t>(i);
                double maximum = -std::numeric_limits<double>::infinity(), sum = 0, total = 0;
                for (int t = 0; t < actual_threads; ++t) {
                    const size_t ts = static_cast<size_t>(t);
                    log_add(local[ts].maximum[ii] + std::log(local[ts].scaled[ii]), maximum, sum);
                    total += local[ts].totals[ii];
                }
                update[ii] = -maximum - std::log(sum);
                gradient[ii] = total - counts.data()[i];
                if (mode > 0) {
                    for (Py_ssize_t j = 0; j <= i; ++j) {
                        const size_t jj = static_cast<size_t>(j);
                        double value = 0;
                        for (int t = 0; t < actual_threads; ++t) {
                            value += local[static_cast<size_t>(t)].matrix[ii * ks + jj];
                        }
                        if (mode == 1) value = (i == j ? total : 0) - value;
                        matrix[ii * ks + jj] = matrix[jj * ks + ii] = value;
                    }
                }
            }
            for (int t = 0; t < actual_threads; ++t) objective += local[static_cast<size_t>(t)].objective;
            for (Py_ssize_t i = 0; i < k; ++i) objective -= counts.data()[i] * free.data()[i];
            const double gauge = update[0];
            for (auto& value : update) value -= gauge;
        }
        if (invalid || !std::isfinite(objective)) {
            throw std::invalid_argument("nonfinite MBAR reduced potentials or reduction");
        }
        PyObject* result = PyTuple_New(7);
        if (!result) return nullptr;
        const std::vector<double>* arrays[] = {&update, &gradient, &matrix, &logweights, &state_weights};
        for (int i = 0; i < 5; ++i) {
            PyObject* value = bytes(*arrays[i]);
            if (!value) { Py_DECREF(result); return nullptr; }
            PyTuple_SET_ITEM(result, i, value);
        }
        PyObject* obj_float = PyFloat_FromDouble(objective);
        if (!obj_float) { Py_DECREF(result); return nullptr; }
        PyTuple_SET_ITEM(result, 5, obj_float);
        PyObject* threads_long = PyLong_FromLong(actual_threads);
        if (!threads_long) { Py_DECREF(result); return nullptr; }
        PyTuple_SET_ITEM(result, 6, threads_long);
        return result;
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
    {"reduce", reduce, METH_VARARGS,
     "Bounded MBAR fixed-point/Newton/overlap reduction; releases the GIL."},
    {"has_openmp", has_openmp, METH_NOARGS,
     "Whether this build supports OpenMP."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_mbar", nullptr, -1, methods, nullptr, nullptr, nullptr, nullptr
};

} // namespace

PyMODINIT_FUNC PyInit__mbar() {
    PyObject* result = PyModule_Create(&module);
    if (!result) return nullptr;
#ifdef _OPENMP
    if (PyModule_AddIntConstant(result, "OPENMP", 1) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
#else
    if (PyModule_AddIntConstant(result, "OPENMP", 0) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
#endif
    return result;
}
