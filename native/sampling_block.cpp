/* Native PILE-L/TRPMD sampling blocks translation unit. */
#include "sampling_block.h"
#include "propagation.h"

namespace fused_blocks {

PyObject* advance_sampling(PyObject*, PyObject* args) {
    PyObject *capsule, *binding, *qo, *po, *no, *decay_o, *amplitude_o, *fixed_o,
             *mask_o, *records_o, *spec;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOO", &capsule, &binding, &qo, &po, &no,
                          &decay_o, &amplitude_o, &fixed_o, &mask_o, &records_o, &spec)) {
        return nullptr;
    }
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (!c) return nullptr;
    try {
        // A3.1: velocity-verlet leaves Cayley::fourier null; reject before ReleaseGIL.
        if (c->scheme == 2) {
            throw std::invalid_argument("PILE-L requires Cayley or exact normal modes");
        }
        if (!PyDict_Check(spec)) throw std::invalid_argument("sampling spec must be a dictionary");
        const auto P = c->beads, nd = c->nd, S = product(P, nd), natoms = nd / 3;
        const Py_ssize_t sizeof_d = static_cast<Py_ssize_t>(sizeof(double));
        const auto steps = PyObject_Length(mask_o);
        if (steps < 0 || steps > 4096) {
            throw std::invalid_argument("native sampling blocks are limited to 4096 steps");
        }
        Buffer q(qo, product(S, sizeof_d), "d", true);
        Buffer p(po, product(S, sizeof_d), "d", true);
        Buffer noise(no, product(product(steps, S), sizeof_d), "d", false);
        Buffer decay(decay_o, product(P, sizeof_d), "d", false);
        Buffer amplitude(amplitude_o, product(P, sizeof_d), "d", false);
        Buffer mask(mask_o, steps, "B", false);
        Buffer fixed_buf(fixed_o, natoms, "B", false,
                         "fixed mask must be a contiguous uint8 array",
                         "fixed mask must have one uint8 entry per atom");

        const auto* fixed = static_cast<const unsigned char*>(fixed_buf.raw());
        for (Py_ssize_t atom = 0; atom < natoms; ++atom) {
            if (fixed[atom] > 1) throw std::invalid_argument("fixed mask entries must be 0 or 1");
        }
        const auto* observed = static_cast<const unsigned char*>(mask.raw());
        Py_ssize_t rows = 0;
        for (Py_ssize_t i = 0; i < steps; ++i) {
            if (observed[i] > 1) throw std::invalid_argument("observation mask must be binary");
            rows += observed[i];
        }
        auto observations = cvs(field(spec, "cvs"), nd);
        std::vector<native_cv::CoordinateScratch> obs_scratch;
        obs_scratch.reserve(observations.size());
        for (const auto& cv : observations) obs_scratch.push_back(cv.make_scratch());

        const Py_ssize_t width = 2 + 2 * nd + static_cast<Py_ssize_t>(observations.size());
        Buffer records(records_o, product(product(rows, width), sizeof_d), "d", true);

        std::unique_ptr<Buffer> step_energies;
        auto* step_obj = PyDict_GetItemString(spec, "step_energies");
        if (step_obj && step_obj != Py_None) {
            step_energies = std::make_unique<Buffer>(step_obj, product(steps, sizeof_d), "d", true);
        }
        const Py_ssize_t energy_rows = step_energies ? steps : rows;
        std::unique_ptr<Buffer> energy_potentials;
        auto* pot_obj = PyDict_GetItemString(spec, "energy_potentials");
        if (pot_obj && pot_obj != Py_None) {
            energy_potentials = std::make_unique<Buffer>(
                pot_obj, product(energy_rows, product(P + 1, sizeof_d)), "d", true);
        }
        std::unique_ptr<Buffer> energy_states;
        auto* states_obj = PyDict_GetItemString(spec, "energy_states");
        if (states_obj && states_obj != Py_None) {
            const Py_ssize_t state_rows = energy_potentials ? energy_rows : steps;
            energy_states = std::make_unique<Buffer>(
                states_obj, product(state_rows, product(2 * S, sizeof_d)), "d", true);
        }
        std::unique_ptr<Buffer> final_potential;
        auto* final_pot_obj = PyDict_GetItemString(spec, "final_potential_energies");
        if (final_pot_obj && final_pot_obj != Py_None) {
            final_potential = std::make_unique<Buffer>(final_pot_obj, product(2, sizeof_d), "d", true);
        }

        // A3.4: include fixed_buf in the full aliasing table.
        pyrpmd_native::require_disjoint(
            {&q, &p, &noise, &decay, &amplitude, &mask, &fixed_buf, &records,
             step_energies.get(), energy_states.get(), energy_potentials.get(), final_potential.get()},
            "native sampling buffers must not overlap");

        const double beta = number(field(spec, "beta")), clock0 = number(field(spec, "time"));
        if (!(beta > 0.) || !std::isfinite(beta)
                || std::abs((P / beta) * (P / beta) - c->omega2) > 1e-14 * std::max(1., c->omega2)) {
            throw std::invalid_argument("native beta mismatch");
        }
        if (!std::isfinite(clock0)) throw std::invalid_argument("invalid sampling clock");
        for (Py_ssize_t k = 0; k < P; ++k) {
            if (!std::isfinite(decay.doubles()[k]) || decay.doubles()[k] < 0. || decay.doubles()[k] > 1.
                    || !std::isfinite(amplitude.doubles()[k]) || amplitude.doubles()[k] < 0.) {
                throw std::invalid_argument("invalid PILE-L damping or noise amplitude");
            }
        }
        const int record_energy = PyObject_IsTrue(field(spec, "record_energy"));
        if (record_energy < 0) throw std::invalid_argument("invalid energy option");
        auto* check_obj = PyDict_GetItemString(spec, "check_energy");
        const int check_energy = check_obj ? PyObject_IsTrue(check_obj) : 0;
        if (check_energy < 0) throw std::invalid_argument("invalid energy checking option");
        auto* reuse_obj = PyDict_GetItemString(spec, "reuse_forces");
        const int reuse_forces = reuse_obj ? PyObject_IsTrue(reuse_obj) : 0;
        if (reuse_forces < 0) throw std::invalid_argument("invalid reuse_forces option");

        PES pes(binding, *c);
        BiasStack biases(field(spec, "biases"), nd, P);
        const auto observation_entry = biases.observations(field(spec, "cvs"), observations);
        std::vector<Py_ssize_t> fixed_coordinates;
        for (Py_ssize_t i = 0; i < nd; ++i) if (fixed[i / 3]) fixed_coordinates.push_back(i);

        Vec alternate_q(static_cast<size_t>(S)), alternate_p(static_cast<size_t>(S));
        Vec sample_work(static_cast<size_t>(6 * S));
        double *cq = q.doubles(), *cp = p.doubles(), *tq = alternate_q.data(), *tp = alternate_p.data();
        Vec center(static_cast<size_t>(nd)), centroid_p(static_cast<size_t>(nd));
        Vec observed_values(observations.size()), kinetic(static_cast<size_t>(S)), spring_products(static_cast<size_t>(S));
        bool force_valid = false;
        double clock = clock0;
        std::string failure;
        Py_ssize_t completed = 0, written = 0;
        double bias_energy = 0.;
        double last_pot_energy = std::numeric_limits<double>::quiet_NaN();
        double last_bias_energy = 0.;
        const double* shared_point = nullptr;

        auto evaluate = [&](const double* x) {
            shared_point = nullptr;
            pes.evaluate(x);
            double eb = 0.;
            if (!biases.empty()) {
                centroid(x, center.data(), P, nd);
                eb = biases.add(x, center.data(), pes.force.data(), P, c->mass, beta);
                shared_point = x;
            }
            for (Py_ssize_t b = 0; b < P; ++b) {
                for (auto i : fixed_coordinates) pes.force[static_cast<size_t>(b * nd + i)] = 0.;
            }
            return eb;
        };

        auto total_energy = [&](const double* x, const double* momentum, double eb) {
            const double* cm = c->coordinate_mass.data();
            for (Py_ssize_t b = 0; b < P; ++b) {
                const double* xb = x + b * nd;
                const double* xn = x + (b + 1 == P ? 0 : b + 1) * nd;
                const double* pb = momentum + b * nd;
                double* kb = kinetic.data() + b * nd;
                double* sb = spring_products.data() + b * nd;
                for (Py_ssize_t i = 0; i < nd; ++i) {
                    const double dq = xb[i] - xn[i];
                    kb[i] = pb[i] * pb[i] / (2 * cm[i]);
                    sb[i] = cm[i] * dq * dq;
                }
            }
            double energy = numpy_sum(pes.energies.data(), static_cast<Py_ssize_t>(pes.energies.size()));
            energy += numpy_sum(kinetic.data(), S);
            energy += .5 * c->omega2 * numpy_sum(spring_products.data(), S);
            energy += eb;
            if (!std::isfinite(energy)) throw std::runtime_error("nonfinite total ring energy");
            return energy;
        };

        if (!finite_values(cq, S) || !finite_values(cp, S)) {
            throw std::invalid_argument("nonfinite initial state");
        }
        for (Py_ssize_t atom = 0; atom < natoms; ++atom) {
            if (fixed[atom]) {
                for (Py_ssize_t b = 0; b < P; ++b) {
                    for (int k = 0; k < 3; ++k) {
                        if (cp[b * nd + 3 * atom + k] != 0.) {
                            throw std::invalid_argument("fixed atoms must have zero momenta");
                        }
                    }
                }
            }
        }
        {
            ReleaseGIL release;
            for (Py_ssize_t step = 0; step < steps; ++step) {
                try {
                    if (!force_valid) bias_energy = evaluate(cq);
                    if (check_energy && step == 0) total_energy(cq, cp, bias_energy);
                    kick(tp, cp, pes.force.data(), *c);
                    c->sample_free(cq, tq, tp,
                                   noise.doubles() + step * S, decay.doubles(), amplitude.doubles(),
                                   fixed, sample_work.data());
                    bias_energy = evaluate(tq);
                    kick(tp, pes.force.data(), *c);
                    if (!finite_values(tp, S)) throw std::runtime_error("nonfinite integration state");
                    double energy = std::numeric_limits<double>::quiet_NaN();
                    if (check_energy || step_energies || (record_energy && observed[step])) {
                        energy = total_energy(tq, tp, bias_energy);
                    }
                    const double next_clock = clock + c->dt;
                    if (!std::isfinite(next_clock)) throw std::runtime_error("nonfinite integration clock");
                    if (observed[step]) {
                        centroid(tq, center.data(), P, nd);
                        centroid(tp, centroid_p.data(), P, nd);
                        for (size_t i = 0; i < observations.size(); ++i) {
                            const auto entry = observation_entry[i];
                            const double value = (entry >= 0 && shared_point == tq)
                                ? biases.shared[static_cast<size_t>(entry)].value
                                : observations[i].observe(tq, center.data(), static_cast<size_t>(P), obs_scratch[i]);
                            if (!std::isfinite(value)) throw std::runtime_error("nonfinite CV observation");
                            observed_values[i] = value;
                        }
                    }
                    if (step_energies) step_energies->doubles()[step] = energy;
                    if (observed[step]) {
                        auto* row = records.doubles() + written * width;
                        row[0] = next_clock;
                        row[1] = record_energy ? energy : std::numeric_limits<double>::quiet_NaN();
                        std::copy(center.begin(), center.end(), row + 2);
                        std::copy(centroid_p.begin(), centroid_p.end(), row + 2 + nd);
                        std::copy(observed_values.begin(), observed_values.end(), row + 2 + 2 * nd);
                    }
                    if (energy_potentials) {
                        if (step_energies || observed[step]) {
                            const Py_ssize_t slot = step_energies ? step : written;
                            auto* pot_row = energy_potentials->doubles() + slot * (P + 1);
                            std::copy(pes.energies.begin(), pes.energies.end(), pot_row);
                            pot_row[P] = bias_energy;
                            if (energy_states) {
                                auto* snapshot = energy_states->doubles() + slot * 2 * S;
                                std::copy(tq, tq + S, snapshot);
                                std::copy(tp, tp + S, snapshot + S);
                            }
                        }
                    } else if (energy_states) {
                        auto* snapshot = energy_states->doubles() + step * 2 * S;
                        std::copy(tq, tq + S, snapshot);
                        std::copy(tp, tp + S, snapshot + S);
                    }
                    if (final_potential) {
                        last_pot_energy = numpy_sum(pes.energies.data(), static_cast<Py_ssize_t>(pes.energies.size()));
                        last_bias_energy = bias_energy;
                    }
                    std::swap(cq, tq);
                    std::swap(cp, tp);
                    ++completed;
                    if (observed[step]) ++written;
                    clock = next_clock;
                    force_valid = bool(reuse_forces);
                } catch (const std::exception& e) {
                    failure = e.what();
                    break;
                }
            }
            if (final_potential && completed) {
                final_potential->doubles()[0] = last_pot_energy;
                final_potential->doubles()[1] = last_bias_energy;
            }
            if (cq != q.doubles()) {
                std::copy(cq, cq + S, q.doubles());
                std::copy(cp, cp + S, p.doubles());
            }
        }
        return Py_BuildValue("nnds", completed, written, clock, failure.c_str());
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

} // namespace fused_blocks
