/* Fused BCB propagation, native PES calls and synchronous observations.
 * MIT; CV/flux/RATTLE definitions follow the Python reference implementation.
 * No Python API is used in the hot loop.
 */
#ifndef PYRPMD_PROPAGATION_H
#define PYRPMD_PROPAGATION_H

#include "cayley_core.hpp"
#include "cv_core.hpp"
#include "fixed_atoms.hpp"
#include "pes_helpers.hpp"
#include "py_compat.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fused_blocks {

using native_cv::Diff;
using native_cv::Vec;
using native_cv::tagged::PyRef;
using native_cv::tagged::field;
using native_cv::tagged::finite;
using native_cv::tagged::number;
using native_cv::tagged::text;
using native_cv::tagged::vector;
using CV = native_cv::BlockCV;
using Bias = native_cv::Bias<false>;
using pyrpmd_native::Buffer;
using pyrpmd_native::ReleaseGIL;
using pyrpmd_native::centroid;
using pyrpmd_native::checked_mul;
using pyrpmd_native::finite_values;
using pyrpmd_native::overlaps;

inline Py_ssize_t product(Py_ssize_t a, Py_ssize_t b) {
    return checked_mul(a, b, "native array size overflow");
}

inline double numpy_sum(const double* values, Py_ssize_t n) noexcept {
    return pyrpmd_native::pairwise_sum(values, n);
}

inline bool overlap(const Buffer& a, const Buffer& b) noexcept {
    return overlaps(a, b);
}

inline std::vector<CV> cvs(PyObject* obj, Py_ssize_t nd) {
    PyRef seq(PySequence_Fast(obj, "CVs must be a sequence"));
    std::vector<CV> out;
    out.reserve(static_cast<size_t>(PySequence_Fast_GET_SIZE(seq.p)));
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq.p); ++i) {
        out.emplace_back(PySequence_Fast_GET_ITEM(seq.p, i), static_cast<size_t>(nd));
    }
    return out;
}

inline void project(double* q, double* p, const std::vector<struct Fragment>& fragments, const Cayley& c);

struct Fragment {
    Vec weights, reference;
};

inline void project(double* q, double* p, const std::vector<Fragment>& fragments, const Cayley& c) {
    for (const auto& f : fragments) {
        const double total = std::accumulate(f.weights.begin(), f.weights.end(), 0.);
        double center[3] = {0, 0, 0}, velocity[3] = {0, 0, 0};
        for (Py_ssize_t b = 0; b < c.beads; ++b) {
            for (size_t a = 0; a < f.weights.size(); ++a) {
                if (f.weights[a] > 0) {
                    for (int k = 0; k < 3; ++k) {
                        const size_t idx = static_cast<size_t>(b * c.nd) + 3 * a + static_cast<size_t>(k);
                        center[k] += f.weights[a] * q[idx];
                        velocity[k] += p[idx];
                    }
                }
            }
        }
        for (int k = 0; k < 3; ++k) {
            center[k] /= static_cast<double>(c.beads) * total;
            velocity[k] /= static_cast<double>(c.beads) * total;
        }
        for (Py_ssize_t b = 0; b < c.beads; ++b) {
            for (size_t a = 0; a < f.weights.size(); ++a) {
                if (f.weights[a] > 0) {
                    for (int k = 0; k < 3; ++k) {
                        const size_t idx = static_cast<size_t>(b * c.nd) + 3 * a + static_cast<size_t>(k);
                        q[idx] -= center[k] - f.reference[static_cast<size_t>(k)];
                        p[idx] -= f.weights[a] * velocity[k];
                    }
                }
            }
        }
    }
}

struct PES {
    uintptr_t address = 0, context = 0;
    std::string kind;
    int kind_code = 0;
    Vec energies, force;
    std::vector<int32_t> status;
    Py_ssize_t natoms, beads;

    PES(PyObject* obj, const Cayley& c)
        : energies(static_cast<size_t>(c.beads)),
          force(static_cast<size_t>(c.beads * c.nd)),
          status(static_cast<size_t>(c.beads)),
          natoms(c.nd / 3),
          beads(c.beads) {
        PyRef seq(PySequence_Fast(obj, "invalid native PES binding"));
        if (PySequence_Fast_GET_SIZE(seq.p) != 4) {
            throw std::invalid_argument("native binding must have four items");
        }
        kind = text(PySequence_Fast_GET_ITEM(seq.p, 0));
        address = reinterpret_cast<uintptr_t>(PyLong_AsVoidPtr(PySequence_Fast_GET_ITEM(seq.p, 1)));
        context = reinterpret_cast<uintptr_t>(PyLong_AsVoidPtr(PySequence_Fast_GET_ITEM(seq.p, 2)));
        const auto n = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(seq.p, 3));
        if (PyErr_Occurred() || !address || n != natoms
                || (kind != "cabi-v1" && kind != "fortran-batch-v1")
                || (kind == "fortran-batch-v1" && beads > INT32_MAX)) {
            throw std::invalid_argument("invalid native PES address, kind, or atom count");
        }
        kind_code = (kind == "fortran-batch-v1") ? 1 : 0;
    }

    void evaluate(const double* q) {
        pyrpmd_native::evaluate_pes_v1(
            kind_code, address, context, beads, natoms, q,
            energies.data(), force.data(), status.data());
    }
    void evaluate(const Vec& q) { evaluate(q.data()); }
};

inline void kick(double* p, const double* f, const Cayley& c) {
    const Py_ssize_t n = c.beads * c.nd;
    const double h = .5 * c.dt;
    if (c.threads > 1 && n >= kOmpMinKickElements) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(c.threads) schedule(static)
#endif
        for (Py_ssize_t i = 0; i < n; ++i) p[i] += h * f[i];
    } else {
        for (Py_ssize_t i = 0; i < n; ++i) p[i] += h * f[i];
    }
}

inline void kick(double* p, const double* p0, const double* f, const Cayley& c) {
    const Py_ssize_t n = c.beads * c.nd;
    const double h = .5 * c.dt;
    if (c.threads > 1 && n >= kOmpMinKickElements) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(c.threads) schedule(static)
#endif
        for (Py_ssize_t i = 0; i < n; ++i) p[i] = p0[i] + h * f[i];
    } else {
        for (Py_ssize_t i = 0; i < n; ++i) p[i] = p0[i] + h * f[i];
    }
}

inline double metric(const Diff& d, const Cayley& c, Vec& terms) {
    if (terms.size() < static_cast<size_t>(c.nd)) terms.resize(static_cast<size_t>(c.nd));
    for (Py_ssize_t i = 0; i < c.nd; ++i) {
        const size_t ii = static_cast<size_t>(i);
        terms[ii] = (d.g[ii] * d.g[ii]) / c.mass[static_cast<size_t>(i / 3)];
    }
    const double z = numpy_sum(terms.data(), c.nd);
    if (!std::isfinite(z) || z <= 1e-28) throw std::runtime_error("singular constrained dividing surface");
    return z;
}

inline void project_centroid_constraint_momenta(
    double* p, const double* pc, const Diff& d, double z, Py_ssize_t P, const Cayley& c, Vec& work) {
    const Py_ssize_t nd = c.nd;
    for (Py_ssize_t i = 0; i < nd; ++i) {
        const size_t ii = static_cast<size_t>(i);
        work[ii] = (d.g[ii] * pc[ii]) / c.mass[static_cast<size_t>(i / 3)];
    }
    const double scale = numpy_sum(work.data(), nd) / z;
    for (Py_ssize_t i = 0; i < nd; ++i) {
        const size_t ii = static_cast<size_t>(i);
        work[ii] = scale * d.g[ii];
    }
    for (Py_ssize_t b = 0; b < P; ++b) {
        for (Py_ssize_t i = 0; i < nd; ++i) p[b * nd + i] -= work[static_cast<size_t>(i)];
    }
}

inline long long integer(PyObject* value, const char* name, long long minimum) {
    if (PyBool_Check(value) || !PyLong_Check(value)) {
        throw std::invalid_argument(std::string(name) + " must be an integer");
    }
    const long long result = PyLong_AsLongLong(value);
    if (PyErr_Occurred() || result < minimum) {
        throw std::invalid_argument(std::string("invalid ") + name);
    }
    return result;
}

inline std::vector<std::string> strings(PyObject* value) {
    PyRef seq(PySequence_Fast(value, "expected a string sequence"));
    std::vector<std::string> result;
    result.reserve(static_cast<size_t>(PySequence_Fast_GET_SIZE(seq.p)));
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq.p); ++i) {
        result.push_back(text(PySequence_Fast_GET_ITEM(seq.p, i)));
    }
    return result;
}

struct Outcome {
    std::string kind;
    Vec masses, cutoffs;
    std::vector<std::string> symbols, reactants, labels;
    std::vector<std::vector<std::string>> channels;
    double exit_distance = 0., bond_cutoff = 0.;
    long long start = 0, interval = 1, persistence = 0, candidate_since = -1, checks = 0;
    int candidate = -1, resolved = -1;
    bool pending_check = false;
    Py_ssize_t natoms = 0;

    Outcome(PyObject* spec, Py_ssize_t n, Py_ssize_t steps) : natoms(n) {
        auto* d = field(spec, "descriptor");
        kind = text(field(d, "kind"));
        if (kind != "connectivity" && kind != "h3_exchange") {
            throw std::invalid_argument("unsupported native outcome classifier");
        }
        masses = vector(field(d, "masses"), n);
        for (double mass : masses) if (!(mass > 0)) throw std::invalid_argument("outcome masses must be positive");
        exit_distance = number(field(d, "exit_distance"));
        if (!(exit_distance > 0)) throw std::invalid_argument("outcome exit distance must be positive");
        labels = strings(field(d, "channel_labels"));
        if (labels.size() > static_cast<size_t>(INT32_MAX)) throw std::invalid_argument("too many outcome channels");
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels[i].empty()) throw std::invalid_argument("empty outcome channel label");
            for (size_t j = 0; j < i; ++j) if (labels[i] == labels[j]) {
                throw std::invalid_argument("duplicate outcome channel label");
            }
        }
        if (kind == "connectivity") {
            symbols = strings(field(d, "symbols"));
            if (symbols.size() != static_cast<size_t>(n)) throw std::invalid_argument("outcome symbol count mismatch");
            cutoffs = vector(field(d, "pair_cutoffs"), product(n, n - 1) / 2);
            for (double cutoff : cutoffs) if (!(cutoff > 0 && cutoff < exit_distance)) {
                throw std::invalid_argument("outcome cutoffs must lie below exit distance");
            }
            reactants = strings(field(d, "reactants"));
            if (reactants.size() != 2 || !std::is_sorted(reactants.begin(), reactants.end())) {
                throw std::invalid_argument("outcome reactants must be two sorted formulas");
            }
            PyRef seq(PySequence_Fast(field(d, "channels"), "outcome channels must be sequences"));
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(seq.p); ++i) {
                auto signature = strings(PySequence_Fast_GET_ITEM(seq.p, i));
                if (signature.size() < 2 || !std::is_sorted(signature.begin(), signature.end()) || signature == reactants) {
                    throw std::invalid_argument("invalid outcome channel signature");
                }
                for (const auto& known : channels) if (signature == known) {
                    throw std::invalid_argument("duplicate outcome channel signature");
                }
                channels.push_back(std::move(signature));
            }
            if (channels.size() != labels.size()) throw std::invalid_argument("outcome channel label count mismatch");
        } else {
            bond_cutoff = number(field(d, "bond_cutoff"));
            if (n != 3 || !(bond_cutoff > 0 && bond_cutoff < exit_distance)
                    || labels != std::vector<std::string>{"H2[0,1]+H", "H2[0,2]+H"}) {
                throw std::invalid_argument("invalid H3 outcome descriptor");
            }
        }
        start = integer(field(spec, "start_step"), "outcome start_step", 0);
        if (start > std::numeric_limits<long long>::max() - steps) {
            throw std::invalid_argument("outcome step counter overflow");
        }
        interval = integer(field(spec, "check_interval"), "outcome check_interval", 1);
        persistence = integer(field(spec, "persistence_steps"), "outcome persistence_steps", 0);
        const auto code = integer(field(spec, "candidate_code"), "outcome candidate_code", -1);
        if (code > static_cast<long long>(labels.size())) throw std::invalid_argument("unknown outcome candidate code");
        candidate = static_cast<int>(code);
        candidate_since = integer(field(spec, "candidate_since"), "outcome candidate_since", -1);
        if ((candidate < 0) != (candidate_since < 0) || candidate_since > start) {
            throw std::invalid_argument("inconsistent outcome persistence state");
        }
    }

    static double distance(const Vec& q, Py_ssize_t a, Py_ssize_t b) {
        double square = 0;
        for (int k = 0; k < 3; ++k) {
            const double delta = q[static_cast<size_t>(3 * a + k)] - q[static_cast<size_t>(3 * b + k)];
            square += delta * delta;
        }
        return std::sqrt(square);
    }

    int classify(const Vec& q, const Vec& p, double roundoff) const {
        if (!finite(q) || !finite(p)) return -2;
        double coordinate_scale = 0, velocity_scale = 0;
        for (Py_ssize_t atom = 0; atom < natoms; ++atom) {
            for (int k = 0; k < 3; ++k) {
                const size_t idx = static_cast<size_t>(3 * atom + k);
                coordinate_scale = std::max(coordinate_scale, std::abs(q[idx]));
                velocity_scale = std::max(velocity_scale, std::abs(p[idx] / masses[static_cast<size_t>(atom)]));
            }
        }
        auto uncertain = [&](double value, double threshold, double scale) {
            if (!std::isfinite(value) || !std::isfinite(scale)) return true;
            const double tolerance = roundoff * std::max({std::abs(value), std::abs(threshold), scale});
            return std::abs(value - threshold) <= tolerance;
        };
        if (kind == "h3_exchange") {
            const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
            int selected = -1;
            for (int pair = 0; pair < 3; ++pair) {
                const double length = distance(q, pairs[pair][0], pairs[pair][1]);
                if (uncertain(length, bond_cutoff, coordinate_scale)) return -2;
                if (length < bond_cutoff) {
                    if (selected >= 0) return -1;
                    selected = pair;
                }
            }
            if (selected < 0) return -1;
            const size_t a = static_cast<size_t>(pairs[selected][0]);
            const size_t b = static_cast<size_t>(pairs[selected][1]);
            const size_t atom = 3 - a - b;
            const double total = masses[a] + masses[b];
            double square = 0, outward = 0;
            for (size_t k = 0; k < 3; ++k) {
                const double r = q[3 * atom + k] - (q[3 * a + k] * masses[a] + q[3 * b + k] * masses[b]) / total;
                const double v = p[3 * atom + k] / masses[atom] - (p[3 * a + k] + p[3 * b + k]) / total;
                square += r * r;
                outward += r * v;
            }
            const double separation = std::sqrt(square);
            if (uncertain(separation, exit_distance, coordinate_scale)) return -2;
            if (separation < exit_distance) return -1;
            if (uncertain(outward, 0., coordinate_scale * velocity_scale)) return -2;
            if (outward / separation <= 0) return -1;
            return selected == 2 ? 0 : selected + 1;
        }

        std::vector<Py_ssize_t> parent(static_cast<size_t>(natoms));
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](Py_ssize_t atom) {
            while (parent[static_cast<size_t>(atom)] != atom) {
                parent[static_cast<size_t>(atom)] = parent[static_cast<size_t>(parent[static_cast<size_t>(atom)])];
                atom = parent[static_cast<size_t>(atom)];
            }
            return atom;
        };
        size_t pair = 0;
        for (Py_ssize_t a = 0; a < natoms; ++a) {
            for (Py_ssize_t b = a + 1; b < natoms; ++b, ++pair) {
                const double length = distance(q, a, b);
                if (uncertain(length, cutoffs[pair], coordinate_scale)) return -2;
                if (length < cutoffs[pair]) parent[static_cast<size_t>(root(b))] = root(a);
            }
        }
        std::vector<std::vector<Py_ssize_t>> groups;
        std::vector<Py_ssize_t> roots;
        for (Py_ssize_t atom = 0; atom < natoms; ++atom) {
            const auto r = root(atom);
            const auto known = std::find(roots.begin(), roots.end(), r);
            if (known == roots.end()) {
                roots.push_back(r);
                groups.push_back({atom});
            } else {
                groups[static_cast<size_t>(known - roots.begin())].push_back(atom);
            }
        }
        if (groups.size() < 2) return -1;
        std::vector<std::array<double, 3>> centers(groups.size()), velocities(groups.size());
        std::vector<std::string> signature;
        for (size_t i = 0; i < groups.size(); ++i) {
            double total = 0;
            std::map<std::string, Py_ssize_t> counts;
            for (auto atom : groups[i]) {
                total += masses[static_cast<size_t>(atom)];
                ++counts[symbols[static_cast<size_t>(atom)]];
                for (size_t k = 0; k < 3; ++k) {
                    const size_t idx = static_cast<size_t>(3 * atom) + k;
                    centers[i][k] += masses[static_cast<size_t>(atom)] * q[idx];
                    velocities[i][k] += p[idx];
                }
            }
            for (size_t k = 0; k < 3; ++k) {
                centers[i][k] /= total;
                velocities[i][k] /= total;
            }
            std::string formula;
            for (const auto& entry : counts) {
                formula += entry.first;
                if (entry.second != 1) formula += std::to_string(entry.second);
            }
            signature.push_back(std::move(formula));
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            for (size_t j = i + 1; j < groups.size(); ++j) {
                double square = 0, outward = 0;
                for (size_t k = 0; k < 3; ++k) {
                    const double r = centers[j][k] - centers[i][k];
                    const double v = velocities[j][k] - velocities[i][k];
                    square += r * r;
                    outward += r * v;
                }
                const double separation = std::sqrt(square);
                if (uncertain(separation, exit_distance, coordinate_scale)) return -2;
                if (separation < exit_distance) return -1;
                if (uncertain(outward, 0., coordinate_scale * velocity_scale)) return -2;
                if (outward <= 0) return -1;
            }
        }
        std::sort(signature.begin(), signature.end());
        if (signature == reactants) return 0;
        for (size_t i = 0; i < channels.size(); ++i) {
            if (signature == channels[i]) return static_cast<int>(i + 1);
        }
        return -1;
    }

    bool check(const double* q, const double* p, Vec& center, Vec& momentum,
               Py_ssize_t beads, Py_ssize_t nd, Py_ssize_t step) {
        const long long now = start + step + 1;
        if (now % interval) return false;
        centroid(q, center.data(), beads, nd);
        centroid(p, momentum.data(), beads, nd);
        const int label = classify(center, momentum,
                                   64 * std::numeric_limits<double>::epsilon() * static_cast<double>(beads + natoms + 1));
        if (label == -2) { pending_check = true; return true; }
        if (label != candidate) { candidate = label; candidate_since = label < 0 ? -1 : now; }
        ++checks;
        if (label >= 0 && now - candidate_since >= persistence) { resolved = label; return true; }
        return false;
    }

    PyObject* result() const {
        return Py_BuildValue("{s:i,s:L,s:i,s:L,s:O}",
                             "candidate_code", candidate,
                             "candidate_since", candidate_since,
                             "resolved_code", resolved,
                             "checks", checks,
                             "pending_check", pending_check ? Py_True : Py_False);
    }
};

struct NuclearDiagnostics {
    std::unique_ptr<Buffer> energy_parts, ring_radii;

    NuclearDiagnostics(PyObject* spec, Py_ssize_t rows, Py_ssize_t natoms) {
        if (!spec || spec == Py_None) return;
        if (!PyDict_Check(spec)) throw std::invalid_argument("diagnostics must be a buffer dictionary");
        Py_ssize_t position = 0;
        PyObject *key, *value;
        while (PyDict_Next(spec, &position, &key, &value)) {
            const auto name = text(key);
            if (name == "energy_parts") {
                energy_parts = std::make_unique<Buffer>(
                    value, product(product(rows, 4), static_cast<Py_ssize_t>(sizeof(double))), "d", true);
            } else if (name == "ring_radii") {
                ring_radii = std::make_unique<Buffer>(
                    value, product(product(rows, natoms), static_cast<Py_ssize_t>(sizeof(double))), "d", true);
            } else {
                throw std::invalid_argument("unsupported nuclear diagnostic");
            }
        }
    }

    void write(Py_ssize_t row, const double* q, const double* p, const Vec& center,
               const Vec& momentum, const PES& pes, const Cayley& c) const {
        const auto P = c.beads, nd = c.nd;
        if (energy_parts) {
            double centroid_energy = 0, internal_energy = 0, spring_energy = 0;
            for (Py_ssize_t i = 0; i < nd; ++i) {
                const size_t ii = static_cast<size_t>(i);
                centroid_energy += momentum[ii] * momentum[ii] / (2 * c.mass[static_cast<size_t>(i / 3)]);
            }
            for (Py_ssize_t b = 0; b < P; ++b) {
                for (Py_ssize_t i = 0; i < nd; ++i) {
                    const size_t j = static_cast<size_t>(b * nd + i);
                    const double dp = p[j] - momentum[static_cast<size_t>(i)];
                    const double dq = q[j] - q[static_cast<size_t>(((b + 1) % P) * nd + i)];
                    const double m = c.mass[static_cast<size_t>(i / 3)];
                    internal_energy += dp * dp / (2 * m);
                    spring_energy += .5 * c.omega2 * m * dq * dq;
                }
            }
            auto* values = energy_parts->doubles() + 4 * row;
            values[0] = std::accumulate(pes.energies.begin(), pes.energies.end(), 0.) / static_cast<double>(P);
            values[1] = centroid_energy;
            values[2] = internal_energy / static_cast<double>(P);
            values[3] = spring_energy / static_cast<double>(P);
            for (int i = 0; i < 4; ++i) {
                if (!std::isfinite(values[i])) throw std::runtime_error("nonfinite nuclear energy diagnostics");
            }
        }
        if (ring_radii) {
            auto* values = ring_radii->doubles() + row * (nd / 3);
            for (Py_ssize_t a = 0; a < nd / 3; ++a) {
                double square = 0;
                for (Py_ssize_t b = 0; b < P; ++b) {
                    for (int k = 0; k < 3; ++k) {
                        const double dq = q[b * nd + 3 * a + k] - center[static_cast<size_t>(3 * a + k)];
                        square += dq * dq;
                    }
                }
                values[a] = std::sqrt(square / static_cast<double>(P));
                if (!std::isfinite(values[a])) throw std::runtime_error("nonfinite ring radius diagnostics");
            }
        }
    }
};

struct SharedCoordinate {
    const native_cv::Coordinate<false>* cv;
    bool metric = false;
    double value = 0., z = 0.;
    Vec gradient, direction, hvp;
    native_cv::CoordinateScratch scratch;

    SharedCoordinate(const native_cv::Coordinate<false>* coordinate, Py_ssize_t nd)
        : cv(coordinate),
          gradient(static_cast<size_t>(nd)),
          direction(static_cast<size_t>(nd)),
          hvp(static_cast<size_t>(nd)),
          scratch(coordinate->make_scratch()) {}

    void evaluate(const double* center, const std::vector<double>& mass) {
        if (metric) {
            z = cv->metric(center, gradient.data(), direction.data(), hvp.data(), mass, scratch, &value);
        } else {
            value = cv->eval(center, scratch, gradient.data());
        }
    }
};

inline bool same_descriptor(PyObject* a, PyObject* b) {
    if (a == b) return true;
    const int equal = PyObject_RichCompareBool(a, b, Py_EQ);
    if (equal < 0) { PyErr_Clear(); return false; }
    return equal == 1;
}

struct BiasStack {
    struct Route { int kind = -1; std::vector<size_t> entries; };
    struct RowTerm { const double* vector; double scale; bool add; };
    std::vector<Bias> biases;
    std::vector<native_cv::BiasScratch> bias_scratch;
    std::vector<SharedCoordinate> shared;
    std::vector<PyObject*> descriptors;
    std::vector<std::unique_ptr<PyRef>> owners;
    std::vector<Route> routes;
    Vec values;
    std::vector<const double*> gradients;
    std::vector<RowTerm> terms;
    bool generic = false;
    Py_ssize_t nd;

    BiasStack(PyObject* specs, Py_ssize_t dims, Py_ssize_t beads = 1) : nd(dims) {
        owners.push_back(std::make_unique<PyRef>(PySequence_Fast(specs, "biases must be a sequence")));
        auto* list = owners.back()->p;
        const Py_ssize_t nbias = PySequence_Fast_GET_SIZE(list);
        biases.reserve(static_cast<size_t>(nbias));
        bias_scratch.reserve(static_cast<size_t>(nbias));
        for (Py_ssize_t i = 0; i < nbias; ++i) {
            biases.emplace_back(PySequence_Fast_GET_ITEM(list, i), static_cast<size_t>(nd));
            bias_scratch.push_back(biases.back().make_scratch(static_cast<size_t>(beads)));
        }
        routes.resize(biases.size());
        size_t widest = 0;
        for (size_t i = 0; i < biases.size(); ++i) {
            const auto& b = biases[i];
            bool centroid_only = (b.kind == 0 || b.kind == 1) && !b.cv.empty();
            for (const auto& coordinate : b.cv) centroid_only = centroid_only && !coordinate.bead_average;
            if (!centroid_only) { generic = true; continue; }
            owners.push_back(std::make_unique<PyRef>(PySequence_Fast(
                native_cv::tagged::field(PySequence_Fast_GET_ITEM(list, static_cast<Py_ssize_t>(i)), "cvs"),
                "CVs must be a sequence")));
            auto* cvs_obj = owners.back()->p;
            if (PySequence_Fast_GET_SIZE(cvs_obj) != static_cast<Py_ssize_t>(b.cv.size())) {
                generic = true;
                continue;
            }
            routes[i].kind = b.kind;
            for (size_t k = 0; k < b.cv.size(); ++k) {
                const size_t entry = share(PySequence_Fast_GET_ITEM(cvs_obj, static_cast<Py_ssize_t>(k)), &b.cv[k]);
                if (b.kind == 1) shared[entry].metric = true;
                routes[i].entries.push_back(entry);
            }
            widest = std::max(widest, b.cv.size());
        }
        values.resize(widest);
        gradients.resize(widest);
        terms.reserve(biases.size() * std::max<size_t>(widest, 1));
    }

    size_t share(PyObject* descriptor, const native_cv::Coordinate<false>* coordinate) {
        for (size_t i = 0; i < shared.size(); ++i) if (same_descriptor(descriptors[i], descriptor)) return i;
        shared.emplace_back(coordinate, nd);
        descriptors.push_back(descriptor);
        return shared.size() - 1;
    }

    bool empty() const { return biases.empty(); }

    std::vector<long long> observations(PyObject* specs, const std::vector<CV>& cvs_vec) {
        std::vector<long long> entry(cvs_vec.size(), -1);
        if (shared.empty()) return entry;
        owners.push_back(std::make_unique<PyRef>(PySequence_Fast(specs, "CVs must be a sequence")));
        auto* list = owners.back()->p;
        for (size_t i = 0; i < cvs_vec.size() && static_cast<Py_ssize_t>(i) < PySequence_Fast_GET_SIZE(list); ++i) {
            if (cvs_vec[i].bead_average) continue;
            for (size_t e = 0; e < shared.size(); ++e) {
                if (same_descriptor(descriptors[e], PySequence_Fast_GET_ITEM(list, static_cast<Py_ssize_t>(i)))) {
                    entry[i] = static_cast<long long>(e);
                    break;
                }
            }
        }
        return entry;
    }

    bool apply_terms(double* force, Py_ssize_t P, bool check) {
        bool finite_ok = true;
        if (!terms.empty()) {
            for (Py_ssize_t b = 0; b < P; ++b) {
                double* row = force + b * nd;
                for (const auto& term : terms) {
                    const double* v = term.vector;
                    if (term.add) {
                        for (Py_ssize_t i = 0; i < nd; ++i) row[i] += v[i];
                    } else {
                        const double scale = term.scale;
                        for (Py_ssize_t i = 0; i < nd; ++i) row[i] -= scale * v[i];
                    }
                }
                if (check) finite_ok = finite_values(row, nd) && finite_ok;
            }
        }
        terms.clear();
        return finite_ok;
    }

    double add(const double* x, const double* center, double* force, Py_ssize_t P,
               const std::vector<double>& mass, double beta) {
        for (auto& entry : shared) entry.evaluate(center, mass);
        double eb = 0;
        for (size_t i = 0; i < biases.size(); ++i) {
            const auto& b = biases[i];
            const auto& route = routes[i];
            auto& scratch = bias_scratch[i];
            if (route.kind == 0) {
                for (size_t k = 0; k < route.entries.size(); ++k) {
                    values[k] = shared[route.entries[k]].value;
                    gradients[k] = shared[route.entries[k]].gradient.data();
                }
                eb += b.umbrella_terms(values.data(), gradients.data(), static_cast<size_t>(P), scratch);
                for (size_t k = 0; k < route.entries.size(); ++k) {
                    terms.push_back({scratch.grad.data() + k * static_cast<size_t>(nd), scratch.row_scale[k], false});
                }
            } else if (route.kind == 1) {
                const auto& entry = shared[route.entries[0]];
                eb += b.flux_terms(entry.z, entry.hvp.data(), static_cast<size_t>(P), beta, scratch);
                terms.push_back({scratch.direction.data(), 0., true});
            } else {
                apply_terms(force, P, false);
                eb += b.apply(x, center, force, static_cast<size_t>(P), mass, beta, scratch);
            }
        }
        const bool finite_ok = apply_terms(force, P, !generic);
        if (!std::isfinite(eb) || !finite_ok || (generic && !finite_values(force, P * nd))) {
            throw std::runtime_error("nonfinite biased forces/energy");
        }
        return eb;
    }
};

PyObject* advance(PyObject* self, PyObject* args);

} // namespace fused_blocks

#endif // PYRPMD_PROPAGATION_H
