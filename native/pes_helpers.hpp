/* Shared native PES C ABI v1 / Fortran-batch invocation, finiteness scan, and centroid helpers.
 * No Python API calls in evaluation helpers.
 */
#ifndef PYRPMD_PES_HELPERS_HPP
#define PYRPMD_PES_HELPERS_HPP

#include "include/pyrpmd/pes_api_v1.h"
#include "py_compat.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace pyrpmd_native {

using CABIFn = pyrpmd_rc_v1 (*)(pyrpmd_pes_context_v1*, const pyrpmd_pes_input_v1*,
                                pyrpmd_pes_output_v1*, pyrpmd_error_v1*);
using FortranBatchFn = void (*)(int32_t, const double*, double*, double*, int32_t*);

// A double is nonfinite exactly when all exponent bits are set. Adding one
// exponent unit then carries into the sign bit. This branch-free integer
// reduction vectorizes cleanly without fast-math.
inline bool finite_values(const double* x, Py_ssize_t n) noexcept {
    constexpr uint64_t exponent = 0x7ff0000000000000ULL;
    constexpr uint64_t unit = 0x0010000000000000ULL;
    constexpr uint64_t sign = 0x8000000000000000ULL;
    for (Py_ssize_t start = 0; start < n; start += 1024) {
        const Py_ssize_t end = std::min(n, start + 1024);
        uint64_t carry = 0;
        for (Py_ssize_t i = start; i < end; ++i) {
            uint64_t bits = 0;
            std::memcpy(&bits, x + i, sizeof(bits));
            carry |= (bits & exponent) + unit;
        }
        if (carry & sign) return false;
    }
    return true;
}

inline void centroid(const double* q, double* out, Py_ssize_t P, Py_ssize_t d) noexcept {
    std::fill(out, out + d, 0.);
    for (Py_ssize_t b = 0; b < P; ++b) {
        const double* row = q + b * d;
        for (Py_ssize_t j = 0; j < d; ++j) out[j] += row[j];
    }
    for (Py_ssize_t j = 0; j < d; ++j) out[j] /= static_cast<double>(P);
}

inline void evaluate_pes_v1(int kind_code, uintptr_t address, uintptr_t context,
                            Py_ssize_t beads, Py_ssize_t natoms, const double* q,
                            double* energies, double* forces, int32_t* status) {
    const Py_ssize_t dims = 3 * natoms;
    const Py_ssize_t size = beads * dims;
    if (!finite_values(q, size)) {
        throw std::runtime_error("PES received nonfinite coordinates");
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::fill(energies, energies + beads, nan);
    std::fill(forces, forces + size, nan);
    std::fill(status, status + beads, -1);

    if (kind_code == 1) {
        reinterpret_cast<FortranBatchFn>(address)(
            static_cast<int32_t>(beads), q, energies, forces, status);
    } else {
        pyrpmd_pes_input_v1 in{
            PYRPMD_PES_ABI_VERSION_V1,
            static_cast<int32_t>(sizeof(pyrpmd_pes_input_v1)),
            PYRPMD_LAYOUT_BNC_V1,
            PYRPMD_SCALAR_FLOAT64_V1,
            static_cast<int64_t>(beads),
            static_cast<int64_t>(natoms),
            q,
            static_cast<int64_t>(size),
        };
        pyrpmd_pes_output_v1 out{
            PYRPMD_PES_ABI_VERSION_V1,
            static_cast<int32_t>(sizeof(pyrpmd_pes_output_v1)),
            energies,
            static_cast<int64_t>(beads),
            forces,
            static_cast<int64_t>(size),
            status,
            static_cast<int64_t>(beads),
            nullptr,
            0,
            0,
        };
        char message[4096] = {0};
        pyrpmd_error_v1 error{message, static_cast<int64_t>(sizeof(message)), 0};
        const int32_t rc = reinterpret_cast<CABIFn>(address)(
            reinterpret_cast<pyrpmd_pes_context_v1*>(context), &in, &out, &error);
        message[sizeof(message) - 1] = 0;
        if (rc != PYRPMD_OK_V1) {
            throw std::runtime_error(
                std::string("native PES global status ") + std::to_string(rc) + ": " + message);
        }
    }

    int32_t any = 0;
    for (Py_ssize_t b = 0; b < beads; ++b) any |= status[b];
    if (any != 0) {
        for (Py_ssize_t b = 0; b < beads; ++b) {
            if (status[b] != 0) {
                throw std::runtime_error(
                    std::string("native PES frame ") + std::to_string(b)
                    + " status " + std::to_string(status[b]));
            }
        }
    }
    if (!finite_values(energies, beads) || !finite_values(forces, size)) {
        throw std::runtime_error("native PES returned nonfinite energy or forces");
    }
}

} // namespace pyrpmd_native

#endif // PYRPMD_PES_HELPERS_HPP
