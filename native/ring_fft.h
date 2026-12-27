/* Immutable Fourier plans for independent real ring coordinates.
 * Radix-2 butterflies combine short, strided DFTs for composite rings.
 * Small and large-prime rings retain a direct DFT.
 * Scratch buffers belong to the caller, so plans are reentrant and immutable.
 */
#ifndef PYRPMD_RING_FFT_H
#define PYRPMD_RING_FFT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

struct RingFFT {
    std::ptrdiff_t size, leaf_size;
    bool radix2;
    std::vector<std::ptrdiff_t> reverse;
    std::vector<double> cosine, sine;

    explicit RingFFT(std::ptrdiff_t n)
        : size(n), leaf_size(n), radix2((n & (n - 1)) == 0), cosine(n), sine(n) {
        const double pi = std::acos(-1.);
        for (std::ptrdiff_t k = 0; k < n; ++k) {
            const double angle = 2. * pi * k / n;
            cosine[k] = std::cos(angle);
            sine[k] = std::sin(angle);
        }
        // n = leaf_size * groups, where groups is a power of two.
        // Keep short transforms and large odd factors on the direct path.
        if (radix2 || n >= 32) {
            while (leaf_size > 1 && leaf_size % 2 == 0) leaf_size /= 2;
            if (leaf_size > 7) leaf_size = n;
        }
        const auto groups = n / leaf_size;
        reverse.assign(groups, 0);
        for (std::ptrdiff_t k = 1; k < groups; ++k)
            reverse[k] = (reverse[k >> 1] >> 1) | ((k & 1) ? groups >> 1 : 0);
    }

    // Forward: sum_j x_j exp(-2 pi i j k / n). Inverse divides by n.
    // Non-radix-2 plans require 2*n temporary doubles.
    void transform(double* real, double* imag, double* temporary, bool inverse=false) const {
        const std::ptrdiff_t n = size;
        const double sign = inverse ? 1. : -1.;
        if (radix2) {
            for (std::ptrdiff_t j = 0; j < n; ++j) {
                if (j < reverse[j]) {
                    std::swap(real[j], real[reverse[j]]);
                    std::swap(imag[j], imag[reverse[j]]);
                }
            }
        } else {
            // Transform each residue class modulo groups, placing the results
            // in bit-reversed group order for the same butterflies as above.
            const auto groups = n / leaf_size;
            double* tr = temporary;
            double* ti = temporary + n;
            for (std::ptrdiff_t g = 0; g < groups; ++g) {
                for (std::ptrdiff_t k = 0; k < leaf_size; ++k) {
                    double r = 0., im = 0.;
                    std::ptrdiff_t phase = 0;
                    for (std::ptrdiff_t j = g; j < n; j += groups) {
                        const double wi = sign * sine[phase];
                        r += cosine[phase] * real[j] - wi * imag[j];
                        im += cosine[phase] * imag[j] + wi * real[j];
                        phase += k * groups;
                        if (phase >= n) phase -= n;
                    }
                    const auto index = reverse[g] * leaf_size + k;
                    tr[index] = r; ti[index] = im;
                }
            }
            std::copy(tr, tr + n, real); std::copy(ti, ti + n, imag);
        }
        for (std::ptrdiff_t length = leaf_size; length < n;) {
            length *= 2;
            const std::ptrdiff_t half = length / 2, stride = n / length;
            for (std::ptrdiff_t start = 0; start < n; start += length) {
                for (std::ptrdiff_t j = 0; j < half; ++j) {
                    const std::ptrdiff_t lo = start + j, hi = lo + half, k = j * stride;
                    const double wi = sign * sine[k];
                    const double tr = cosine[k] * real[hi] - wi * imag[hi];
                    const double ti = cosine[k] * imag[hi] + wi * real[hi];
                    real[hi] = real[lo] - tr; imag[hi] = imag[lo] - ti;
                    real[lo] += tr; imag[lo] += ti;
                }
            }
        }
        if (inverse) {
            for (std::ptrdiff_t j = 0; j < n; ++j) { real[j] /= n; imag[j] /= n; }
        }
    }
};
#endif
