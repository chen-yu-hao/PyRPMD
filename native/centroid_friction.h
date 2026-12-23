/* Constant diagonal centroid OU operator inside the complete native step loop.
 * NumPy supplies the historical random stream; no Python callback or RNG is
 * used while the propagation loop releases the GIL.
 */
#ifndef PYRPMD_CENTROID_FRICTION_H
#define PYRPMD_CENTROID_FRICTION_H

#include "cayley_core.hpp"
#include "cv_core.hpp"
#include "pes_helpers.hpp"
#include "py_compat.hpp"
#include <cmath>
#include <stdexcept>

namespace fused_blocks {

struct CentroidFriction {
    native_cv::Vec decay, amplitude, sqrt_mass, noise, center;
    Py_ssize_t nd, beads;
    bool active = false;

    CentroidFriction(PyObject* spec, const Cayley& c, Py_ssize_t steps)
        : nd(c.nd), beads(c.beads) {
        if (!PyDict_Check(spec)) throw std::invalid_argument("centroid friction must be a dictionary");
        decay = native_cv::tagged::vector(native_cv::tagged::field(spec, "decay"), nd);
        amplitude = native_cv::tagged::vector(native_cv::tagged::field(spec, "amplitude"), nd);
        sqrt_mass.resize(static_cast<size_t>(nd));
        center.resize(static_cast<size_t>(nd));
        for (Py_ssize_t i = 0; i < nd; ++i) {
            const size_t ii = static_cast<size_t>(i);
            if (!std::isfinite(decay[ii]) || decay[ii] < 0. || decay[ii] > 1.
                    || !std::isfinite(amplitude[ii]) || amplitude[ii] < 0.) {
                throw std::invalid_argument("invalid centroid OU coefficients");
            }
            sqrt_mass[ii] = std::sqrt(c.mass[static_cast<size_t>(i / 3)]);
            active = active || decay[ii] != 1. || amplitude[ii] != 0.;
        }
        const Py_ssize_t count = pyrpmd_native::checked_mul(
            pyrpmd_native::checked_mul(steps, 2), nd);
        const Py_ssize_t byte_count = pyrpmd_native::checked_mul(
            count, static_cast<Py_ssize_t>(sizeof(double)));
        pyrpmd_native::Buffer source(
            native_cv::tagged::field(spec, "noise"), byte_count, "d", false);
        if (!pyrpmd_native::finite_values(source.doubles(), count)) {
            throw std::invalid_argument("nonfinite centroid OU noise");
        }
        // Own the noise so caller output buffers cannot alias future draws.
        noise.assign(source.doubles(), source.doubles() + count);
    }

    void apply(double* p, Py_ssize_t step, int half) {
        if (!active) return;
        pyrpmd_native::centroid(p, center.data(), beads, nd);
        const auto* draw = noise.data() + (2 * step + half) * nd;
        for (Py_ssize_t i = 0; i < nd; ++i) {
            const size_t ii = static_cast<size_t>(i);
            const double weighted = center[ii] / sqrt_mass[ii];
            const double changed = decay[ii] * weighted + amplitude[ii] * draw[ii];
            const double increment = sqrt_mass[ii] * (changed - weighted);
            for (Py_ssize_t b = 0; b < beads; ++b) p[b * nd + i] += increment;
        }
    }
};

} // namespace fused_blocks

#endif
