/* Fused BCB propagation translation unit. */
#include "fused.hpp"
#include "cayley_core.hpp"
#include "cv_core.hpp"
#include "fixed_atoms.hpp"
#include "pes_helpers.hpp"
#include "py_compat.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace fused {
using native_cv::numeric::Failure;
using native_cv::numeric::ensure;
using native_cv::tagged::field;
using native_cv::tagged::number;
using native_cv::tagged::vector;
using CV = native_cv::Coordinate<false>;
using Bias = native_cv::Bias<false>;
using pyrpmd_native::Buffer;
using pyrpmd_native::centroid;

static constexpr const char* PES_CAPSULE = "pyrpmd.NativePES.v1";

struct Binding {
    int kind;
    uintptr_t address, context;
    Py_ssize_t natoms;
    PyObject* owner;
    ~Binding() { Py_XDECREF(owner); } // Destructor invoked with GIL held.
};

static void destroy_binding(PyObject* capsule) {
    auto* b = static_cast<Binding*>(PyCapsule_GetPointer(capsule, PES_CAPSULE));
    if (b) delete b;
    else PyErr_Clear();
}

PyObject* bind_pes(PyObject*, PyObject* args) {
    int kind;
    unsigned long long addr, context;
    Py_ssize_t n;
    PyObject* owner;
    if (!PyArg_ParseTuple(args, "iKKnO", &kind, &addr, &context, &n, &owner)) return nullptr;
    if ((kind != 0 && kind != 1) || !addr || n < 1 || n > PY_SSIZE_T_MAX / 3) {
        PyErr_SetString(PyExc_ValueError, "invalid native PES binding");
        return nullptr;
    }
    auto* b = new (std::nothrow) Binding{
        kind, static_cast<uintptr_t>(addr), static_cast<uintptr_t>(context), n, nullptr
    };
    if (!b) return PyErr_NoMemory();
    Py_INCREF(owner);
    b->owner = owner;
    PyObject* cap = PyCapsule_New(b, PES_CAPSULE, destroy_binding);
    if (!cap) delete b;
    return cap;
}

struct PES {
    Binding& binding;
    Py_ssize_t P, d;
    std::vector<double> energy, force;
    std::vector<int32_t> status;

    PES(Binding& b, Py_ssize_t p, Py_ssize_t dims)
        : binding(b), P(p), d(dims),
          energy(static_cast<size_t>(p)),
          force(static_cast<size_t>(p * dims)),
          status(static_cast<size_t>(p)) {
        ensure(binding.natoms * 3 == d, "PES atom count differs from integrator");
        ensure(binding.kind != 1 || P <= INT32_MAX, "Fortran batch exceeds int32");
    }

    void evaluate(const double* q) {
        pyrpmd_native::evaluate_pes_v1(
            binding.kind, binding.address, binding.context,
            P, binding.natoms, q, energy.data(), force.data(), status.data());
    }
};

struct Fragment {
    std::vector<size_t> atoms;
    std::array<double, 3> ref{};
    double mass = 0.;
};

PyObject* run_block(PyObject*, PyObject* args) {
    PyObject *context, *binding, *qo, *po, *eo, *co, *vo, *spec;
    Py_ssize_t steps, stride;
    if (!PyArg_ParseTuple(args, "OOOOnnOOOO", &context, &binding, &qo, &po, &steps, &stride, &eo, &co, &vo, &spec)) {
        return nullptr;
    }
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(context, kCayleyCapsuleName));
    if (!c) return nullptr;
    auto* binding_ptr = static_cast<Binding*>(PyCapsule_GetPointer(binding, PES_CAPSULE));
    if (!binding_ptr) return nullptr;
    try {
        ensure(steps > 0 && stride > 0, "steps and stride must be positive");
        const Py_ssize_t P = c->beads, d = c->nd;
        const Py_ssize_t size = pyrpmd_native::checked_mul(P, d);
        const Py_ssize_t rows = 1 + (steps - 1) / stride;
        const Py_ssize_t sizeof_d = static_cast<Py_ssize_t>(sizeof(double));
        NativeFixedAtoms fixed(spec, static_cast<size_t>(d / 3));
        ensure(rows <= PY_SSIZE_T_MAX / d, "observation size overflow");
        PyObject* obs = field(spec, "observers");
        ensure(PyList_Check(obs), "observers must be a list");
        const Py_ssize_t ncv = PyList_Size(obs);
        ensure(ncv == 0 || rows <= PY_SSIZE_T_MAX / ncv, "CV output size overflow");
        std::vector<CV> cvs;
        std::vector<native_cv::CoordinateScratch> cv_scratch;
        cvs.reserve(static_cast<size_t>(ncv));
        cv_scratch.reserve(static_cast<size_t>(ncv));
        for (Py_ssize_t i = 0; i < ncv; ++i) {
            cvs.emplace_back(PyList_GetItem(obs, i), static_cast<size_t>(d));
            cv_scratch.push_back(cvs.back().make_scratch());
        }
        std::vector<Bias> biases;
        std::vector<native_cv::BiasScratch> bias_scratch;
        PyObject* bs = field(spec, "biases");
        ensure(PyList_Check(bs), "biases must be a list");
        const Py_ssize_t nbias = PyList_Size(bs);
        biases.reserve(static_cast<size_t>(nbias));
        bias_scratch.reserve(static_cast<size_t>(nbias));
        for (Py_ssize_t i = 0; i < nbias; ++i) {
            biases.emplace_back(PyList_GetItem(bs, i), static_cast<size_t>(d));
            bias_scratch.push_back(biases.back().make_scratch(static_cast<size_t>(P)));
        }
        std::vector<Fragment> fragments;
        PyObject* fs = field(spec, "fragments");
        ensure(PyList_Check(fs), "fragments must be a list");
        for (Py_ssize_t i = 0; i < PyList_Size(fs); ++i) {
            PyObject* f = PyList_GetItem(fs, i);
            Fragment item;
            PyObject* indices = field(f, "atoms");
            ensure(PyList_Check(indices) && PyList_Size(indices) > 0, "empty fragment");
            for (Py_ssize_t j = 0; j < PyList_Size(indices); ++j) {
                const long a = PyLong_AsLong(PyList_GetItem(indices, j));
                ensure(!PyErr_Occurred() && a >= 0 && a < d / 3, "fragment index out of range");
                ensure(!fixed.mask[static_cast<size_t>(a)], "fragment COM constraints cannot include fixed atoms");
                item.atoms.push_back(static_cast<size_t>(a));
                item.mass += c->mass[static_cast<size_t>(a)];
            }
            auto r = vector(field(f, "reference"), size_t{3});
            std::copy(r.begin(), r.end(), item.ref.begin());
            fragments.push_back(std::move(item));
        }

        Buffer qb(qo, pyrpmd_native::checked_mul(size, sizeof_d), "d", true);
        Buffer pb(po, pyrpmd_native::checked_mul(size, sizeof_d), "d", true);
        Buffer eb(eo, pyrpmd_native::checked_mul(rows, sizeof_d), "d", true);
        std::unique_ptr<Buffer> cb, vb;
        if (co != Py_None) {
            cb = std::make_unique<Buffer>(
                co, pyrpmd_native::checked_mul(pyrpmd_native::checked_mul(rows, d), sizeof_d), "d", true);
        }
        if (vo != Py_None) {
            vb = std::make_unique<Buffer>(
                vo, pyrpmd_native::checked_mul(pyrpmd_native::checked_mul(rows, ncv), sizeof_d), "d", true);
        }
        ensure(ncv == 0 || vb != nullptr, "CV output required");
        pyrpmd_native::require_disjoint(
            {&qb, &pb, &eb, cb.get(), vb.get()},
            "native state and output buffers must not alias");

        std::vector<double> q(qb.doubles(), qb.doubles() + size);
        std::vector<double> p(pb.doubles(), pb.doubles() + size);
        std::vector<double> work(static_cast<size_t>(c->workspace_size()));
        std::vector<double> center(static_cast<size_t>(d));
        for (double v : q) ensure(std::isfinite(v), "nonfinite q");
        for (double v : p) ensure(std::isfinite(v), "nonfinite p");
        fixed.validate(q.data(), p.data(), static_cast<size_t>(P));
        PES pes(*binding_ptr, P, d);
        double initial = 0., minimum = std::numeric_limits<double>::infinity(), maximum = -minimum;
        double clock = number(field(spec, "time"));
        PyObject* beta_obj = PyDict_GetItemString(spec, "beta");
        const double bias_beta = beta_obj ? number(beta_obj) : static_cast<double>(P) / std::sqrt(c->omega2);
        ensure(std::isfinite(bias_beta) && bias_beta > 0., "invalid native beta");
        PyObject* reuse_obj = PyDict_GetItemString(spec, "reuse_forces");
        const int reuse_flag = reuse_obj ? PyObject_IsTrue(reuse_obj) : 0;
        ensure(reuse_flag >= 0, "invalid reuse_forces option");
        const bool reuse = reuse_flag && fragments.empty();
        Py_ssize_t step = 0, sample = 0;
        std::exception_ptr failure;

        auto project = [&]() {
            for (const auto& f : fragments) {
                double com[3] = {0, 0, 0}, vel[3] = {0, 0, 0};
                for (Py_ssize_t b = 0; b < P; ++b) {
                    for (size_t a : f.atoms) {
                        for (int k = 0; k < 3; ++k) {
                            const size_t idx = static_cast<size_t>(b * d) + 3 * a + static_cast<size_t>(k);
                            com[k] += q[idx] * c->mass[a];
                            vel[k] += p[idx];
                        }
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    com[k] = com[k] / (static_cast<double>(P) * f.mass) - f.ref[static_cast<size_t>(k)];
                    vel[k] /= static_cast<double>(P) * f.mass;
                }
                for (Py_ssize_t b = 0; b < P; ++b) {
                    for (size_t a : f.atoms) {
                        for (int k = 0; k < 3; ++k) {
                            const size_t idx = static_cast<size_t>(b * d) + 3 * a + static_cast<size_t>(k);
                            q[idx] -= com[k];
                            p[idx] -= c->mass[a] * vel[k];
                        }
                    }
                }
            }
            fixed.project(q.data(), p.data(), static_cast<size_t>(P));
        };

        auto force = [&]() {
            pes.evaluate(q.data());
            double bias_energy = 0.;
            if (!biases.empty()) {
                centroid(q.data(), center.data(), P, d);
                for (size_t i = 0; i < biases.size(); ++i) {
                    bias_energy += biases[i].apply(
                        q.data(), center.data(), pes.force.data(),
                        static_cast<size_t>(P), c->mass, bias_beta, bias_scratch[i]);
                }
            }
            for (double v : pes.force) ensure(std::isfinite(v), "nonfinite biased force");
            fixed.clear_force(pes.force.data(), static_cast<size_t>(P));
            return bias_energy;
        };

        auto energy = [&](double bias_energy) {
            double e = bias_energy;
            for (double v : pes.energy) e += v;
            for (Py_ssize_t b = 0; b < P; ++b) {
                for (Py_ssize_t j = 0; j < d; ++j) {
                    const double dq = q[static_cast<size_t>(b * d + j)] - q[static_cast<size_t>(((b + 1) % P) * d + j)];
                    const double m = c->mass[static_cast<size_t>(j / 3)];
                    const double pj = p[static_cast<size_t>(b * d + j)];
                    e += pj * pj / (2 * m) + .5 * c->omega2 * m * dq * dq;
                }
            }
            ensure(std::isfinite(e), "nonfinite ring-polymer energy");
            return e;
        };

        {
            pyrpmd_native::ReleaseGIL release;
            try {
                bool force_valid = false;
                double bias_energy = 0.;
                for (step = 0; step < steps; ++step) {
                    if (!force_valid) bias_energy = force();
                    if (step == 0) initial = energy(bias_energy);
                    for (Py_ssize_t j = 0; j < size; ++j) {
                        p[static_cast<size_t>(j)] += .5 * c->dt * pes.force[static_cast<size_t>(j)];
                    }
                    project();
                    c->propagate(q.data(), p.data(), work.data());
                    project();
                    bias_energy = force();
                    for (Py_ssize_t j = 0; j < size; ++j) {
                        p[static_cast<size_t>(j)] += .5 * c->dt * pes.force[static_cast<size_t>(j)];
                    }
                    project();
                    for (double v : p) ensure(std::isfinite(v), "nonfinite momentum");
                    clock += c->dt;
                    ensure(std::isfinite(clock), "state clock overflow");
                    const double e = energy(bias_energy);
                    minimum = std::min(minimum, e);
                    maximum = std::max(maximum, e);
                    force_valid = reuse;
                    if ((step + 1) % stride == 0 || step + 1 == steps) {
                        eb.doubles()[sample] = e;
                        if (cb || ncv) {
                            centroid(q.data(), center.data(), P, d);
                            if (cb) std::copy(center.begin(), center.end(), cb->doubles() + sample * d);
                            if (vb) {
                                for (Py_ssize_t k = 0; k < ncv; ++k) {
                                    const double v = cvs[static_cast<size_t>(k)].observe(
                                        q.data(), center.data(), static_cast<size_t>(P), cv_scratch[static_cast<size_t>(k)]);
                                    ensure(std::isfinite(v), "nonfinite CV observation");
                                    vb->doubles()[sample * ncv + k] = v;
                                }
                            }
                        }
                        ++sample;
                    }
                }
            } catch (...) {
                failure = std::current_exception();
            }
        }
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& e) {
                throw Failure("fused propagation failed at block step " + std::to_string(step + 1) + ": " + e.what());
            } catch (...) {
                throw Failure("unknown native exception");
            }
        }
        if (PyErr_CheckSignals() < 0) return nullptr;
        PyObject* result = Py_BuildValue("(dddd)", initial, minimum, maximum, clock);
        if (!result) return nullptr;
        std::copy(q.begin(), q.end(), qb.doubles());
        std::copy(p.begin(), p.end(), pb.doubles());
        return result;
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_RuntimeError);
    }
}

} // namespace fused
