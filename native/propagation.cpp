/* Fused BCB propagation with native RATTLE and valid-prefix transaction handling. */
#include "propagation.h"
#include "centroid_friction.h"

namespace fused_blocks {

PyObject* advance(PyObject*, PyObject* args) {
    PyObject *capsule, *binding, *qo, *po, *options, *mo, *ro, *so;
    if (!PyArg_ParseTuple(args, "OOOOOOOO", &capsule, &binding, &qo, &po, &options, &mo, &ro, &so)) {
        return nullptr;
    }
    auto* c = static_cast<Cayley*>(PyCapsule_GetPointer(capsule, kCayleyCapsuleName));
    if (!c) return nullptr;
    try {
        const auto P = c->beads, nd = c->nd, S = product(P, nd);
        const Py_ssize_t sizeof_d = static_cast<Py_ssize_t>(sizeof(double));
        NativeFixedAtoms fixed(options, static_cast<size_t>(nd / 3));
        const double beta = number(field(options, "beta"));
        double clock = number(field(options, "time"));
        if (!(beta > 0) || std::abs((P / beta) * (P / beta) - c->omega2) > 1e-14 * std::max(1., c->omega2)) {
            throw std::invalid_argument("native beta mismatch");
        }
        const auto steps = PyObject_Length(mo);
        if (steps < 0 || steps > 4096) {
            throw std::invalid_argument("native blocks are limited to 4096 steps");
        }
        Buffer q(qo, product(S, sizeof_d), "d", true);
        Buffer p(po, product(S, sizeof_d), "d", true);
        Buffer mask(mo, steps, "B", false);
        const auto* observed = static_cast<const unsigned char*>(mask.raw());
        Py_ssize_t rows = 0;
        for (Py_ssize_t i = 0; i < steps; ++i) {
            if (observed[i] > 1) throw std::invalid_argument("observation mask must be binary");
            rows += observed[i];
        }
        auto observations = cvs(field(options, "cvs"), nd);
        std::vector<native_cv::CoordinateScratch> obs_scratch;
        obs_scratch.reserve(observations.size());
        for (const auto& cv : observations) obs_scratch.push_back(cv.make_scratch());

        const Py_ssize_t width = 2 + 2 * nd + static_cast<Py_ssize_t>(observations.size());
        Buffer records(ro, product(product(rows, width), sizeof_d), "d", true);
        std::unique_ptr<Buffer> states, previous;
        if (so != Py_None) {
            states = std::make_unique<Buffer>(so, product(product(product(rows, 2), S), sizeof_d), "d", true);
        }
        auto* previous_obj = PyDict_GetItemString(options, "previous");
        if (previous_obj && previous_obj != Py_None) {
            previous = std::make_unique<Buffer>(previous_obj, product(product(2, S), sizeof_d), "d", true);
        }
        std::unique_ptr<Buffer> step_energies;
        auto* step_energies_obj = PyDict_GetItemString(options, "step_energies");
        if (step_energies_obj && step_energies_obj != Py_None) {
            step_energies = std::make_unique<Buffer>(step_energies_obj, product(steps, sizeof_d), "d", true);
        }
        NuclearDiagnostics diagnostics(PyDict_GetItemString(options, "diagnostics"), rows, nd / 3);
        pyrpmd_native::require_disjoint(
            {&q, &p, &mask, &records, states.get(), previous.get(),
             diagnostics.energy_parts.get(), diagnostics.ring_radii.get(), step_energies.get()},
            "native buffers must not overlap");

        std::unique_ptr<Outcome> outcome;
        auto* outcome_obj = PyDict_GetItemString(options, "outcome");
        if (outcome_obj && outcome_obj != Py_None) {
            outcome = std::make_unique<Outcome>(outcome_obj, nd / 3, steps);
        }
        PES pes(binding, *c);
        BiasStack biases(field(options, "biases"), nd, P);
        std::unique_ptr<CV> constraint;
        native_cv::CoordinateScratch constraint_scratch;
        if (field(options, "constraint") != Py_None) {
            constraint = std::make_unique<CV>(field(options, "constraint"), static_cast<size_t>(nd));
            constraint_scratch = constraint->make_scratch();
        }
        if (constraint && (constraint->bead_average || c->dt == 0 || !biases.empty())) {
            throw std::invalid_argument("native constraints require centroid, nonzero dt and no bias");
        }
        const double tolerance = number(field(options, "constraint_tolerance"));
        if (!(tolerance > 0)) throw std::invalid_argument("invalid constraint tolerance");
        const int record_energy = PyObject_IsTrue(field(options, "record_energy"));
        if (record_energy < 0) throw std::invalid_argument("invalid energy option");
        auto* check_obj = PyDict_GetItemString(options, "check_energy");
        const int check_energy = check_obj ? PyObject_IsTrue(check_obj) : 0;
        if (check_energy < 0) throw std::invalid_argument("invalid energy checking option");

        std::vector<Fragment> fragments;
        PyRef fs(PySequence_Fast(field(options, "fragments"), "fragments must be a sequence"));
        Vec used(static_cast<size_t>(nd / 3), 0);
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fs.p); ++i) {
            auto* f = PySequence_Fast_GET_ITEM(fs.p, i);
            Fragment frag{vector(field(f, "weights"), nd / 3), vector(field(f, "reference"), size_t{3})};
            double total = 0;
            for (Py_ssize_t a = 0; a < nd / 3; ++a) {
                const size_t aa = static_cast<size_t>(a);
                const double w = frag.weights[aa];
                if (w < 0 || (w > 0 && (used[aa] || w != c->mass[aa]))) {
                    throw std::invalid_argument("invalid fragment mass/overlap");
                }
                if (w > 0) {
                    if (fixed.mask[aa]) throw std::invalid_argument("fragment COM constraints cannot include fixed atoms");
                    used[aa] = 1;
                    total += w;
                }
            }
            if (!(total > 0)) throw std::invalid_argument("empty native fragment");
            fragments.push_back(std::move(frag));
        }
        if (constraint && !fragments.empty()) {
            throw std::invalid_argument("combined centroid constraints are unsupported");
        }

        std::unique_ptr<CentroidFriction> friction;
        auto* friction_obj = PyDict_GetItemString(options, "centroid_friction");
        if (friction_obj && friction_obj != Py_None) {
            if (constraint || !fragments.empty() || !biases.empty() || outcome) {
                throw std::invalid_argument("centroid friction blocks require unbiased unconstrained dynamics");
            }
            if (!(c->dt > 0.)) throw std::invalid_argument("centroid friction requires a positive timestep");
            friction = std::make_unique<CentroidFriction>(friction_obj, *c, steps);
            for (Py_ssize_t i = 0; i < nd; ++i) {
                if (fixed.mask[static_cast<size_t>(i / 3)]
                        && (friction->decay[static_cast<size_t>(i)] != 1. || friction->amplitude[static_cast<size_t>(i)] != 0.)) {
                    throw std::invalid_argument("fixed coordinates cannot receive centroid friction");
                }
            }
        }

        std::vector<long long> refresh_offsets;
        std::unique_ptr<Buffer> refresh_momenta;
        std::string refresh_projection = "none";
        auto* refresh_obj = PyDict_GetItemString(options, "refresh");
        if (friction && refresh_obj && refresh_obj != Py_None) {
            throw std::invalid_argument("centroid friction does not combine momentum refreshes");
        }
        if (refresh_obj && refresh_obj != Py_None) {
            if (!PyDict_Check(refresh_obj)) throw std::invalid_argument("refresh must be a dictionary");
            PyRef os(PySequence_Fast(field(refresh_obj, "offsets"), "refresh offsets must be a sequence"));
            const auto count = PySequence_Fast_GET_SIZE(os.p);
            refresh_offsets.reserve(static_cast<size_t>(count));
            for (Py_ssize_t i = 0; i < count; ++i) {
                auto* item = PySequence_Fast_GET_ITEM(os.p, i);
                if (PyBool_Check(item)) throw std::invalid_argument("refresh offsets must be int64");
                auto* index = PyNumber_Index(item);
                if (!index) { PyErr_Clear(); throw std::invalid_argument("refresh offsets must be int64"); }
                const auto value = PyLong_AsLongLong(index);
                Py_DECREF(index);
                if (PyErr_Occurred() || value < 0 || value >= steps) {
                    throw std::invalid_argument("refresh offsets must lie in the block");
                }
                if (!refresh_offsets.empty() && value <= refresh_offsets.back()) {
                    throw std::invalid_argument("refresh offsets must be strictly increasing");
                }
                refresh_offsets.push_back(value);
            }
            refresh_projection = text(field(refresh_obj, "projection"));
            if (refresh_projection != "none"
                    && refresh_projection != "centroid_constraint"
                    && refresh_projection != "fragments") {
                throw std::invalid_argument("invalid momentum refresh projection");
            }
            if (refresh_projection == "centroid_constraint" && !constraint) {
                throw std::invalid_argument("centroid constraint refresh requires a constraint");
            }
            if (refresh_projection == "fragments" && fragments.empty()) {
                throw std::invalid_argument("fragment refresh requires fragments");
            }
            auto* momentum_obj = field(refresh_obj, "momenta");
            PyRef shape(PyObject_GetAttrString(momentum_obj, "shape"));
            PyRef shape_seq(PySequence_Fast(shape.p, "refresh momenta must have a shape"));
            if (PySequence_Fast_GET_SIZE(shape_seq.p) != 4
                    || PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(shape_seq.p, 0)) != count
                    || PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(shape_seq.p, 1)) != P
                    || PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(shape_seq.p, 2)) != nd / 3
                    || PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(shape_seq.p, 3)) != 3
                    || PyErr_Occurred()) {
                throw std::invalid_argument("refresh momenta must have shape [R,P,N,3]");
            }
            refresh_momenta = std::make_unique<Buffer>(
                momentum_obj, product(product(count, S), sizeof_d), "d", false);
            if (!finite_values(refresh_momenta->doubles(), product(count, S))) {
                throw std::invalid_argument("refresh momenta must be finite");
            }
        }

        const double* refresh_source = refresh_momenta ? refresh_momenta->doubles() : nullptr;
        Vec refresh_copy;
        if (refresh_momenta) {
            bool aliased = false;
            for (const Buffer* written_buf : {&q, &p, &records, states.get(), previous.get(),
                                              diagnostics.energy_parts.get(), diagnostics.ring_radii.get(),
                                              step_energies.get()}) {
                aliased = aliased || (written_buf && overlap(*refresh_momenta, *written_buf));
            }
            if (aliased) {
                const Py_ssize_t total_refresh = product(static_cast<Py_ssize_t>(refresh_offsets.size()), S);
                refresh_copy.assign(refresh_source, refresh_source + total_refresh);
                refresh_source = refresh_copy.data();
            }
        }

        auto* reuse_obj = PyDict_GetItemString(options, "reuse_forces");
        const int reuse = reuse_obj ? PyObject_IsTrue(reuse_obj) : 0;
        if (reuse < 0) throw std::invalid_argument("invalid reuse_forces option");
        const bool reuse_forces = reuse && fragments.empty();
        bool force_valid = false;

        const auto observation_entry = biases.observations(field(options, "cvs"), observations);
        Vec alternate_q(static_cast<size_t>(S)), alternate_p(static_cast<size_t>(S));
        Vec work(static_cast<size_t>(c->workspace_size())), center(static_cast<size_t>(nd)), pc(static_cast<size_t>(nd)), free_q;
        if (constraint) free_q.resize(static_cast<size_t>(S));
        double *cq = q.doubles(), *cp = p.doubles(), *tq = alternate_q.data(), *tp = alternate_p.data();
        Vec ou_momenta(friction ? static_cast<size_t>(S) : 0);
        Vec refresh_backup_q, refresh_backup_p;
        if (!refresh_offsets.empty()) {
            refresh_backup_q.resize(static_cast<size_t>(S));
            refresh_backup_p.resize(static_cast<size_t>(S));
        }
        Vec kinetic_mass(static_cast<size_t>(nd)), spring_mass(static_cast<size_t>(nd));
        for (Py_ssize_t i = 0; i < nd; ++i) {
            const double m = c->mass[static_cast<size_t>(i / 3)];
            kinetic_mass[static_cast<size_t>(i)] = 2 * m;
            spring_mass[static_cast<size_t>(i)] = .5 * c->omega2 * m;
        }
        // Hoist RATTLE and projection scratch out of the per-step integration loop.
        const size_t rattle_dim = constraint ? static_cast<size_t>(nd) : size_t{0};
        Diff old_normal(rattle_dim), rattle_d(rattle_dim);
        Vec direction(rattle_dim), rattle_work(rattle_dim), proj_work(rattle_dim);

        Vec& forces = pes.force;
        if (!finite_values(cq, S) || !finite_values(cp, S)) {
            throw std::invalid_argument("nonfinite initial state");
        }
        fixed.validate(cq, cp, static_cast<size_t>(P));

        auto project_state = [&](double* x, double* momentum) {
            project(x, momentum, fragments, *c);
            fixed.project(x, momentum, static_cast<size_t>(P));
        };
        auto check_constraint_fixed = [&](const Diff& d) {
            if (!fixed.any) return;
            for (size_t a = 0; a < fixed.atoms; ++a) {
                if (fixed.mask[a]) {
                    for (int k = 0; k < 3; ++k) {
                        if (d.g[3 * a + static_cast<size_t>(k)] != 0.) {
                            throw std::runtime_error("constrained surface gradients must exclude fixed atoms");
                        }
                    }
                }
            }
        };

        Py_ssize_t completed = 0, written = 0;
        std::string failure;
        size_t next_refresh = 0;
        Py_ssize_t refreshes_completed = 0;
        double previous_clock = clock;
        const double* shared_point = nullptr;

        auto evaluate = [&](const double* x) {
            shared_point = nullptr;
            pes.evaluate(x);
            double eb = 0;
            if (!biases.empty()) {
                centroid(x, center.data(), P, nd);
                eb = biases.add(x, center.data(), forces.data(), P, c->mass, beta);
                shared_point = x;
            }
            fixed.clear_force(forces.data(), static_cast<size_t>(P));
            return eb;
        };

        auto total_energy = [&](const double* x, const double* momentum, double eb) {
            double energy = std::accumulate(pes.energies.begin(), pes.energies.end(), 0.) + eb;
            for (Py_ssize_t b = 0; b < P; ++b) {
                const double* xb = x + b * nd;
                const double* xn = x + (b + 1 == P ? 0 : b + 1) * nd;
                const double* pb = momentum + b * nd;
                for (Py_ssize_t i = 0; i < nd; ++i) {
                    const size_t ii = static_cast<size_t>(i);
                    const double dq = xb[i] - xn[i];
                    energy += pb[i] * pb[i] / kinetic_mass[ii] + spring_mass[ii] * dq * dq;
                }
            }
            if (!std::isfinite(energy)) throw std::runtime_error("nonfinite total ring energy");
            return energy;
        };

        {
            ReleaseGIL release;
            for (Py_ssize_t step = 0; step < steps; ++step) {
                bool refreshed_this_step = false;
                try {
                    if (next_refresh < refresh_offsets.size() && refresh_offsets[next_refresh] == step) {
                        std::copy(cq, cq + S, refresh_backup_q.begin());
                        std::copy(cp, cp + S, refresh_backup_p.begin());
                        refreshed_this_step = true;
                        const auto* source = refresh_source + static_cast<Py_ssize_t>(next_refresh) * S;
                        std::copy(source, source + S, cp);
                        if (refresh_projection == "centroid_constraint") {
                            centroid(cq, center.data(), P, nd);
                            constraint->eval_into(center.data(), constraint_scratch, rattle_d);
                            check_constraint_fixed(rattle_d);
                            const double z = metric(rattle_d, *c, rattle_work);
                            centroid(cp, pc.data(), P, nd);
                            project_centroid_constraint_momenta(cp, pc.data(), rattle_d, z, P, *c, proj_work);
                            fixed.project(cq, cp, static_cast<size_t>(P));
                        } else if (refresh_projection == "fragments") {
                            project(cq, cp, fragments, *c);
                            fixed.project(cq, cp, static_cast<size_t>(P));
                            force_valid = false;
                        } else {
                            fixed.project(cq, cp, static_cast<size_t>(P));
                        }
                    }
                    if (constraint) {
                        centroid(cq, center.data(), P, nd);
                        constraint->eval_into(center.data(), constraint_scratch, old_normal);
                        check_constraint_fixed(old_normal);
                        metric(old_normal, *c, rattle_work);
                        if (std::abs(old_normal.v) > std::max(1e-8, 10 * tolerance)) {
                            throw std::runtime_error("parent state is not on dividing surface");
                        }
                    }
                    if (!force_valid) {
                        const double eb = evaluate(cq);
                        if (check_energy && step == 0) total_energy(cq, cp, eb);
                    }
                    const double* input_p = cp;
                    if (friction) {
                        std::copy(cp, cp + S, ou_momenta.begin());
                        friction->apply(ou_momenta.data(), step, 0);
                        input_p = ou_momenta.data();
                    }
                    if (fragments.empty()) {
                        kick(tp, input_p, forces.data(), *c);
                        fixed.project_momenta(tp, static_cast<size_t>(P));
                        c->propagate(cq, tq, tp, work.data());
                    } else {
                        std::copy(cq, cq + S, tq);
                        kick(tp, cp, forces.data(), *c);
                        project_state(tq, tp);
                        c->propagate(tq, tp, work.data());
                    }
                    project_state(tq, tp);
                    if (constraint) {
                        std::copy(tq, tq + S, free_q.begin());
                        double lambda = 0;
                        bool converged = false;
                        for (Py_ssize_t i = 0; i < nd; ++i) {
                            const size_t ii = static_cast<size_t>(i);
                            direction[ii] = old_normal.g[ii] / c->mass[static_cast<size_t>(i / 3)];
                        }
                        for (int iteration = 0; iteration < 50; ++iteration) {
                            centroid(tq, center.data(), P, nd);
                            constraint->eval_into(center.data(), constraint_scratch, rattle_d);
                            check_constraint_fixed(rattle_d);
                            metric(rattle_d, *c, rattle_work);
                            if (std::abs(rattle_d.v) < tolerance) { converged = true; break; }
                            for (Py_ssize_t i = 0; i < nd; ++i) {
                                const size_t ii = static_cast<size_t>(i);
                                rattle_work[ii] = rattle_d.g[ii] * direction[ii];
                            }
                            const double derivative = numpy_sum(rattle_work.data(), nd);
                            if (std::abs(derivative) < 1e-25) {
                                throw std::runtime_error("RATTLE normals became orthogonal");
                            }
                            lambda -= rattle_d.v / derivative;
                            for (Py_ssize_t i = 0; i < nd; ++i) {
                                const size_t ii = static_cast<size_t>(i);
                                rattle_work[ii] = lambda * direction[ii];
                            }
                            for (Py_ssize_t b = 0; b < P; ++b) {
                                for (Py_ssize_t i = 0; i < nd; ++i) {
                                    tq[b * nd + i] = free_q[static_cast<size_t>(b * nd + i)] + rattle_work[static_cast<size_t>(i)];
                                }
                            }
                        }
                        if (!converged) throw std::runtime_error("centroid RATTLE constraint failed to converge");
                        const double kick_scale = lambda / c->dt;
                        for (Py_ssize_t i = 0; i < nd; ++i) {
                            const size_t ii = static_cast<size_t>(i);
                            rattle_work[ii] = kick_scale * old_normal.g[ii];
                        }
                        for (Py_ssize_t b = 0; b < P; ++b) {
                            for (Py_ssize_t i = 0; i < nd; ++i) {
                                tp[b * nd + i] += rattle_work[static_cast<size_t>(i)];
                            }
                        }
                    }
                    double eb = evaluate(tq);
                    kick(tp, forces.data(), *c);
                    project_state(tq, tp);
                    if (friction) {
                        friction->apply(tp, step, 1);
                        fixed.project_momenta(tp, static_cast<size_t>(P));
                    }
                    if (!fragments.empty()) shared_point = nullptr;
                    if (constraint) {
                        centroid(tq, center.data(), P, nd);
                        constraint->eval_into(center.data(), constraint_scratch, rattle_d);
                        check_constraint_fixed(rattle_d);
                        const double z = metric(rattle_d, *c, rattle_work);
                        centroid(tp, pc.data(), P, nd);
                        project_centroid_constraint_momenta(tp, pc.data(), rattle_d, z, P, *c, proj_work);
                        fixed.project(tq, tp, static_cast<size_t>(P));
                    }
                    if ((!fragments.empty() && !finite_values(tq, S)) || !finite_values(tp, S)) {
                        throw std::runtime_error("nonfinite integration state");
                    }
                    double energy = std::numeric_limits<double>::quiet_NaN();
                    if (check_energy || step_energies || ((record_energy || diagnostics.energy_parts) && observed[step])) {
                        if (!fragments.empty()) eb = evaluate(tq);
                        energy = total_energy(tq, tp, eb);
                        if (step_energies) step_energies->doubles()[step] = energy;
                    }
                    if (observed[step]) {
                        centroid(tq, center.data(), P, nd);
                        centroid(tp, pc.data(), P, nd);
                        auto* row = records.doubles() + written * width;
                        row[0] = clock + c->dt;
                        row[1] = record_energy ? energy : std::numeric_limits<double>::quiet_NaN();
                        std::copy(center.begin(), center.end(), row + 2);
                        std::copy(pc.begin(), pc.end(), row + 2 + nd);
                        diagnostics.write(written, tq, tp, center, pc, pes, *c);
                        for (size_t i = 0; i < observations.size(); ++i) {
                            const auto entry = observation_entry[i];
                            const double value = (entry >= 0 && shared_point == tq)
                                ? biases.shared[static_cast<size_t>(entry)].value
                                : observations[i].observe(tq, center.data(), static_cast<size_t>(P), obs_scratch[i]);
                            if (!std::isfinite(value)) throw std::runtime_error("nonfinite CV observation");
                            row[2 + 2 * static_cast<size_t>(nd) + i] = value;
                        }
                        if (states) {
                            auto* dest = states->doubles() + written * 2 * S;
                            std::copy(tq, tq + S, dest);
                            std::copy(tp, tp + S, dest + S);
                        }
                    }
                    if (!std::isfinite(clock + c->dt)) throw std::runtime_error("nonfinite integration clock");
                    const bool resolved = outcome && outcome->check(tq, tp, center, pc, P, nd, step);
                    previous_clock = clock;
                    std::swap(cq, tq);
                    std::swap(cp, tp);
                    ++completed;
                    if (observed[step]) ++written;
                    clock += c->dt;
                    if (refreshed_this_step) { ++next_refresh; ++refreshes_completed; }
                    force_valid = reuse_forces;
                    if (resolved) break;
                } catch (const std::exception& e) {
                    if (refreshed_this_step) {
                        std::copy(refresh_backup_q.begin(), refresh_backup_q.end(), cq);
                        std::copy(refresh_backup_p.begin(), refresh_backup_p.end(), cp);
                    }
                    failure = e.what();
                    break;
                }
            }
            if (previous && completed && failure.empty()) {
                std::copy(tq, tq + S, previous->doubles());
                std::copy(tp, tp + S, previous->doubles() + S);
            }
            if (cq != q.doubles()) {
                std::copy(cq, cq + S, q.doubles());
                std::copy(cp, cp + S, p.doubles());
            }
        }
        if (outcome || previous || (refresh_obj && refresh_obj != Py_None)) {
            auto* result = outcome ? outcome->result() : PyDict_New();
            if (!result) return nullptr;
            if (previous && completed && failure.empty()) {
                auto* value = PyFloat_FromDouble(previous_clock);
                if (!value || PyDict_SetItemString(result, "previous_time", value) < 0) {
                    Py_XDECREF(value);
                    Py_DECREF(result);
                    return nullptr;
                }
                Py_DECREF(value);
            }
            auto* refresh_count = PyLong_FromSsize_t(refreshes_completed);
            if (!refresh_count || PyDict_SetItemString(result, "refreshes_completed", refresh_count) < 0) {
                Py_XDECREF(refresh_count);
                Py_DECREF(result);
                return nullptr;
            }
            Py_DECREF(refresh_count);
            return Py_BuildValue("nndsN", completed, written, clock, failure.c_str(), result);
        }
        return Py_BuildValue("nnds", completed, written, clock, failure.c_str());
    } catch (...) {
        return pyrpmd_native::translate_exception(PyExc_ValueError);
    }
}

} // namespace fused_blocks
