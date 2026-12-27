/* PyRPMD reentrant real-mass ring-polymer propagation.
 * Cyclic midpoint/Thomas + rank-two correction follows chen-yu-hao/RPMDrate
 * commit 19ba2602bad5b2145b0d0ba0716d7ba3d90a1003, _main.f90, and the
 * thermal-dRPMD implementation at 9a44d6b378d8bf835d67e1b3b7f78b27bdc84a78.
 * Original RPMDrate copyright (c) 2012 Joshua W. Allen, William H. Green,
 * Yury V. Suleimanov. Licensed under MIT; see THIRD_PARTY_NOTICES.md.
 * This implementation uses the PyRPMD [bead, atom, xyz] C-contiguous layout.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "cayley_core.hpp"
#include "builtin_pes.hpp"
#include "fused.hpp"
#include "propagation.h"
#include "py_compat.hpp"
#include "sampling_block.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using pyrpmd_native::Buffer;
using pyrpmd_native::PyRef;
using pyrpmd_native::ReleaseGIL;
using pyrpmd_native::overlaps;

void destroy(PyObject* capsule) {
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (c) delete c;
    else PyErr_Clear();
}

PyObject* create(PyObject*, PyObject* args) {
    PyObject* masses;
    double beta, dt;
    Py_ssize_t beads;
    int threads;
    const char* scheme = "cayley-bcb";
    if (!PyArg_ParseTuple(args, "Odndi|s", &masses, &beta, &beads, &dt, &threads, &scheme)) return nullptr;
    const std::string name(scheme);
    const int mode = name == "cayley-bcb" ? 0 : name == "normal-mode-bab" ? 1 : name == "velocity-verlet" ? 2 : -1;
    if (mode < 0) {
        PyErr_SetString(PyExc_ValueError, "unknown native integration scheme");
        return nullptr;
    }
    if (!(beta > 0.) || !std::isfinite(beta) || !std::isfinite(dt) || beads < 1 || threads < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid Cayley parameters");
        return nullptr;
    }
#ifndef _OPENMP
    if (threads > 1) {
        PyErr_SetString(PyExc_RuntimeError, "native kernel has no OpenMP support");
        return nullptr;
    }
#endif
    try {
        PyRef seq(PySequence_Fast(masses, "masses must be a sequence"), "masses must be a sequence");
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
        const Py_ssize_t width = 3 * static_cast<Py_ssize_t>(sizeof(double));
        if (n < 1 || n > PY_SSIZE_T_MAX / (6 * width) || beads > PY_SSIZE_T_MAX / (6 * width * n)) {
            PyErr_SetString(PyExc_ValueError, "invalid dimensions");
            return nullptr;
        }
        std::vector<double> m(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; i++) {
            m[static_cast<size_t>(i)] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq.p, i));
            if (PyErr_Occurred()) return nullptr;
            if (!(m[static_cast<size_t>(i)] > 0.) || !std::isfinite(m[static_cast<size_t>(i)])) {
                PyErr_SetString(PyExc_ValueError, "masses must be finite and positive");
                return nullptr;
            }
        }
        const double omega = static_cast<double>(beads) / beta;
        const double alpha = .25 * dt * dt * omega * omega;
        if (!std::isfinite(omega * omega) || !std::isfinite(4. * alpha)) {
            PyErr_SetString(PyExc_ValueError, "Cayley coefficients overflow");
            return nullptr;
        }
        const double maximum = 2. * omega * std::sin(std::acos(-1.) * static_cast<double>(beads / 2) / static_cast<double>(beads));
        if (mode == 2 && std::abs(dt) * maximum >= 2.) {
            PyErr_SetString(PyExc_ValueError, "velocity-Verlet ring stability requires abs(dt)*max(omega_k) < 2");
            return nullptr;
        }
        auto ctx = std::make_unique<Cayley>(std::move(m), beta, beads, dt, threads, mode);
        PyObject* cap = PyCapsule_New(ctx.get(), kCayleyCapsuleName, destroy);
        if (cap) ctx.release();
        return cap;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* free_step(PyObject*, PyObject* args) {
    PyObject *capsule, *qo, *po;
    if (!PyArg_ParseTuple(args, "OOO", &capsule, &qo, &po)) return nullptr;
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (!c) return nullptr;
    try {
        const Py_ssize_t bytes = c->beads * c->nd * static_cast<Py_ssize_t>(sizeof(double));
        Buffer q(qo, bytes, "d", true,
                 "expected a C-contiguous native float64 array of the correct size",
                 "expected a C-contiguous native float64 array of the correct size");
        Buffer p(po, bytes, "d", true,
                 "expected a C-contiguous native float64 array of the correct size",
                 "expected a C-contiguous native float64 array of the correct size");
        if (overlaps(q, p)) throw std::invalid_argument("q and p must not alias");
        std::vector<double> work(static_cast<size_t>(c->workspace_size()));
        {
            ReleaseGIL release;
            c->propagate(q.doubles(), p.doubles(), work.data());
        }
        Py_RETURN_NONE;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* free_step_batch(PyObject*, PyObject* args) {
    PyObject *capsule, *qo, *po;
    if (!PyArg_ParseTuple(args, "OOO", &capsule, &qo, &po)) return nullptr;
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (!c) return nullptr;
    try {
        const Py_ssize_t elems = c->beads * c->nd;
        const Py_ssize_t stride_bytes = elems * static_cast<Py_ssize_t>(sizeof(double));
        Buffer q(qo, true, "expected C-contiguous float64 [K,P,N,3] arrays");
        Buffer p(po, true, "expected C-contiguous float64 [K,P,N,3] arrays");
        if (q.len() <= 0 || q.len() != p.len() || q.len() % stride_bytes != 0
                || !q.is_real64() || !p.is_real64()) {
            throw std::invalid_argument("expected C-contiguous float64 [K,P,N,3] arrays");
        }
        if (overlaps(q, p)) throw std::invalid_argument("q and p must not alias");
        const Py_ssize_t count = q.len() / stride_bytes;
        q.check_shape({count, c->beads, c->nd / 3, 3});
        p.check_shape({count, c->beads, c->nd / 3, 3});
        auto* qb = q.doubles();
        auto* pb = p.doubles();
        const Py_ssize_t wsize = c->workspace_size();
        if (count == 1) {
            std::vector<double> work(static_cast<size_t>(wsize));
            ReleaseGIL release;
            c->propagate(qb, pb, work.data());
        } else if (c->threads > 1 && count * elems >= kOmpMinCayleyElements) {
            // Only subdivide underfilled batches of large cyclic Cayley rings.
            // Every coordinate tile retains the entire periodic bead chain.
            const Py_ssize_t tiles = (c->nd + kCacheLineDoubles - 1) / kCacheLineDoubles;
            const Py_ssize_t slices = count < c->threads && c->scheme == 0 && c->beads >= 3
                ? std::min({c->threads / count, tiles, elems / kOmpCayleyWorkPerThread}) : 1;
            const Py_ssize_t jobs = slices > 1 ? count * slices : count;
            const int nthreads = static_cast<int>(std::min<Py_ssize_t>(c->threads, jobs));
            const size_t total_work = pyrpmd_native::checked_mul_size(
                static_cast<size_t>(std::min<Py_ssize_t>(count, nthreads)), static_cast<size_t>(wsize),
                "cayley batch workspace overflow");
            std::vector<double> work(total_work);
            ReleaseGIL release;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
            {
#ifdef _OPENMP
                const Py_ssize_t tid = omp_get_thread_num();
#else
                const Py_ssize_t tid = 0;
#endif
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Py_ssize_t i = 0; i < jobs; ++i) {
                    if (slices > 1) {
                        const Py_ssize_t k = i / slices, part = i % slices;
                        const Py_ssize_t j0 = (part * tiles / slices) * kCacheLineDoubles;
                        const Py_ssize_t j1 = ((part + 1) * tiles / slices) * kCacheLineDoubles;
                        // cayley_rows offsets its scratch by (beads + 2) * j0.
                        c->cayley_rows(qb + k * elems, qb + k * elems, pb + k * elems,
                                       work.data() + k * wsize, j0, std::min(j1, c->nd));
                    } else {
                        c->propagate_serial(qb + i * elems, qb + i * elems, pb + i * elems,
                                            work.data() + tid * wsize);
                    }
                }
            }
        } else {
            std::vector<double> work(static_cast<size_t>(wsize));
            ReleaseGIL release;
            for (Py_ssize_t k = 0; k < count; ++k) {
                c->propagate_serial(qb + k * elems, qb + k * elems, pb + k * elems, work.data());
            }
        }
        Py_RETURN_NONE;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyObject* kick(PyObject*, PyObject* args) {
    PyObject *po, *fo;
    double h;
    int threads;
    if (!PyArg_ParseTuple(args, "OOdi", &po, &fo, &h, &threads)) return nullptr;
    if (!std::isfinite(h) || threads < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid kick parameters");
        return nullptr;
    }
    try {
        Buffer p(po, true, "p must be float64");
        if (!p.is_real64()) throw std::invalid_argument("p must be float64");
        Buffer f(fo, p.len(), "d", false,
                 "expected a C-contiguous native float64 array of the correct size",
                 "expected a C-contiguous native float64 array of the correct size");
        // A3.4: reject overlapping momentum/force buffers before writing.
        if (overlaps(p, f)) throw std::invalid_argument("p and f must not alias");
        const Py_ssize_t n = p.size_doubles();
        auto* dst = p.doubles();
        const auto* src = f.data();
        {
            ReleaseGIL release;
            if (threads > 1 && n >= kOmpMinKickElements) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
                for (Py_ssize_t i = 0; i < n; i++) dst[i] += h * src[i];
            } else {
                for (Py_ssize_t i = 0; i < n; i++) dst[i] += h * src[i];
            }
        }
        Py_RETURN_NONE;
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

PyObject* integrator_schemes(PyObject*, PyObject*) {
    return Py_BuildValue("(sss)", "cayley-bcb", "normal-mode-bab", "velocity-verlet");
}

PyObject* sample_free(PyObject*, PyObject* args) {
    PyObject *capsule, *qo, *po, *no, *co, *ao, *fo;
    if (!PyArg_ParseTuple(args, "OOOOOOO", &capsule, &qo, &po, &no, &co, &ao, &fo)) return nullptr;
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (!c) return nullptr;
    if (c->scheme == 2) {
        PyErr_SetString(PyExc_ValueError, "PILE-L requires Cayley or exact normal modes");
        return nullptr;
    }
    try {
        const Py_ssize_t bytes = c->beads * c->nd * static_cast<Py_ssize_t>(sizeof(double));
        const Py_ssize_t modes = c->beads * static_cast<Py_ssize_t>(sizeof(double));
        Buffer q(qo, bytes, "d", true), p(po, bytes, "d", true),
               noise(no, bytes, "d", false), decay(co, modes, "d", false),
               amplitude(ao, modes, "d", false);
        Buffer fixed(fo, c->nd / 3, "B", false,
                     "fixed mask must be a uint8 array with one entry per atom",
                     "fixed mask must be a uint8 array with one entry per atom");
        for (const Buffer* destination : {&q, &p}) {
            if (overlaps(*destination, noise) || overlaps(*destination, decay)
                    || overlaps(*destination, amplitude) || overlaps(*destination, fixed)) {
                throw std::invalid_argument("PILE-L input and output buffers must not alias");
            }
        }
        if (overlaps(q, p)) throw std::invalid_argument("q and p must not alias");
        const auto* mask = static_cast<const unsigned char*>(fixed.raw());
        for (Py_ssize_t j = 0; j < c->nd / 3; ++j) {
            if (mask[j] > 1) throw std::invalid_argument("fixed mask entries must be 0 or 1");
        }
        for (Py_ssize_t k = 0; k < c->beads; ++k) {
            if (!std::isfinite(decay.doubles()[k]) || decay.doubles()[k] < 0. || decay.doubles()[k] > 1.
                    || !std::isfinite(amplitude.doubles()[k]) || amplitude.doubles()[k] < 0.) {
                throw std::invalid_argument("invalid PILE-L damping or noise amplitude");
            }
        }
        std::vector<double> work(static_cast<size_t>(6 * c->beads * c->nd));
        {
            ReleaseGIL release;
            c->sample_free(q.doubles(), p.doubles(), noise.doubles(),
                           decay.doubles(), amplitude.doubles(), mask, work.data());
        }
        Py_RETURN_NONE;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

PyMethodDef methods[] = {
    {"builtin_pes", builtin_pes::create, METH_VARARGS,
     "Create an immutable built-in C ABI PES context and export its addresses."},
    {"bind_pes", fused::bind_pes, METH_VARARGS,
     "Bind a trusted native PES; retain its lifetime owner."},
    {"run_block", fused::run_block, METH_VARARGS,
     "Transactional fused RPMD with the selected native integrator."},
    {"advance", fused_blocks::advance, METH_VARARGS,
     "RPMD blocks with the selected integrator, native RATTLE and valid-prefix failure results."},
    {"advance_sampling", fused_blocks::advance_sampling, METH_VARARGS,
     "PILE-L/TRPMD sampling blocks with externally supplied noise."},
    {"create", create, METH_VARARGS, "Create an immutable independent ring-propagator context."},
    {"free_step", free_step, METH_VARARGS, "Update q,p using the selected full-ring free step."},
    {"free_step_batch", free_step_batch, METH_VARARGS, "Update batched [K,P,N,3] q,p in place without transposing."},
    {"sample_free", sample_free, METH_VARARGS, "Fused half-free/PILE-L/half-free with externally supplied real-mode noise."},
    {"kick", kick, METH_VARARGS, "p += h*physical_force."},
    {"has_openmp", has_openmp, METH_NOARGS, "Whether this build supports OpenMP."},
    {"integrator_schemes", integrator_schemes, METH_NOARGS, "Canonical real-time schemes supported by all native paths."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", "PyRPMD C++17/OpenMP kernels", -1,
    methods, nullptr, nullptr, nullptr, nullptr
};

} // namespace

PyMODINIT_FUNC PyInit__native() {
    PyObject* result = PyModule_Create(&module);
    if (!result) return nullptr;
    if (PyModule_AddIntConstant(result, "DRPMD_OUTCOMES_API", 1) < 0
            || PyModule_AddIntConstant(result, "BLOCK_ENERGY_CHECK_API", 1) < 0
            || PyModule_AddIntConstant(result, "BLOCK_DIAGNOSTICS_API", 1) < 0
            || PyModule_AddIntConstant(result, "BLOCK_STEP_ENERGIES_API", 1) < 0
            || PyModule_AddIntConstant(result, "MOMENTUM_REFRESH_API", 1) < 0
            || PyModule_AddIntConstant(result, "MIXED_RADIX_FFT_API", 1) < 0
            || PyModule_AddIntConstant(result, "SAMPLING_FREE_API", 1) < 0
            || PyModule_AddIntConstant(result, "SAMPLING_BLOCK_API", 1) < 0
            || PyModule_AddIntConstant(result, "CENTROID_FRICTION_API", 1) < 0
            || PyModule_AddIntConstant(result, "FIXED_ATOMS_API", 1) < 0
            || PyModule_AddIntConstant(result, "NATIVE_HISTORY_BIAS_API", 1) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
