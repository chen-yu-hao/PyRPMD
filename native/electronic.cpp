/* Exact batched mapping flow after Hermitian LAPACK diagonalization.
 * Original PyRPMD implementation; MIT license. Python buffer API only.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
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

struct Buffer {
    Py_buffer view{};
    bool held = false;
    Buffer(PyObject* object, bool writable = false) {
        int flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS;
        if (writable) flags |= PyBUF_WRITABLE;
        if (PyObject_GetBuffer(object, &view, flags) < 0)
            throw std::invalid_argument("contiguous buffer required");
        held = true;
    }
    ~Buffer() {
        if (held) PyBuffer_Release(&view);
    }
    Buffer(const Buffer&) = delete;
    const double* data() const { return static_cast<const double*>(view.buf); }
    double* output() { return static_cast<double*>(view.buf); }

    bool is_real64() const {
        return view.format && std::strcmp(view.format, "d") == 0 && view.itemsize == 8;
    }
    bool is_complex128() const {
        return view.format && std::strcmp(view.format, "Zd") == 0 && view.itemsize == 16;
    }
    void check_shape(const std::vector<Py_ssize_t>& shape) const {
        if (view.ndim != static_cast<int>(shape.size()))
            throw std::invalid_argument("electronic buffer shape mismatch");
        for (size_t i = 0; i < shape.size(); ++i)
            if (view.shape[i] != shape[i] || shape[i] < 1)
                throw std::invalid_argument("electronic buffer shape mismatch");
    }
    void check(const std::vector<Py_ssize_t>& shape, bool complex) const {
        if (complex ? !is_complex128() : !is_real64())
            throw std::invalid_argument("float64/complex128 buffer shape or dtype mismatch");
        check_shape(shape);
    }
    bool check_real_or_complex(const std::vector<Py_ssize_t>& shape) const {
        const bool real = is_real64();
        if (!real && !is_complex128())
            throw std::invalid_argument("float64/complex128 buffer shape or dtype mismatch");
        check_shape(shape);
        return real;
    }
    bool finite() const {
        const Py_ssize_t n = view.len / static_cast<Py_ssize_t>(sizeof(double));
        const double* p = data();
        for (Py_ssize_t i = 0; i < n; ++i)
            if (!std::isfinite(p[i])) return false;
        return true;
    }
};

inline bool overlaps(const Buffer& a, const Buffer& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.view.buf);
    const auto y = reinterpret_cast<std::uintptr_t>(b.view.buf);
    return x < y + static_cast<std::uintptr_t>(b.view.len)
        && y < x + static_cast<std::uintptr_t>(a.view.len);
}

inline void sinc_exp_phase(double phase, bool use_table,
                           double ci, double si, double cj, double sj,
                           double duration, double& ir, double& ii) {
    const double ap = std::abs(phase);
    double cos_p, sin_p, sinc_p;
    if (ap < 0.05) {
        const double p2 = phase * phase;
        sinc_p = 1.0 - p2 * (1.0 / 6.0 - p2 * (1.0 / 120.0 - p2 * (1.0 / 5040.0)));
        cos_p = 1.0 - 0.5 * p2 * (1.0 - p2 * (1.0 / 12.0 - p2 * (1.0 / 360.0)));
        sin_p = phase * sinc_p;
    } else if (use_table) {
        cos_p = ci * cj + si * sj;
        sin_p = si * cj - ci * sj;
        sinc_p = sin_p / phase;
    } else {
        cos_p = std::cos(phase);
        sin_p = std::sin(phase);
        sinc_p = sin_p / phase;
    }
    const double factor = duration * sinc_p;
    ir = factor * cos_p;
    ii = factor * sin_p;
}

inline bool build_half_phase_table(const double* E, Py_ssize_t s, double half_t,
                                   double* cs, double* sn) {
    const double e_shift = E[0];
    bool use_table = true;
    for (Py_ssize_t i = 0; i < s; ++i) {
        const double phi = half_t * (E[i] - e_shift);
        if (std::abs(phi) > 16.0) {
            use_table = false;
            break;
        }
        cs[i] = std::cos(phi);
        sn[i] = std::sin(phi);
    }
    return use_table;
}

static int frame_real_u_real_g(
    Py_ssize_t s, Py_ssize_t d, double duration, double gamma,
    const double* E, const double* U, const double* Z, const double* G,
    double* out_z, double* out_p, double* work) {
    const size_t ss = static_cast<size_t>(s) * static_cast<size_t>(s);
    double* ce_re = work;
    double* ce_im = ce_re + s;
    double* rot_re = ce_im + s;
    double* rot_im = rot_re + s;
    double* cs = rot_im + s;
    double* sn = cs + s;
    double* c_re = sn + s;
    double* tmp_re = c_re + ss;
    double* dens_re = tmp_re + ss;

    std::fill_n(ce_re, s, 0.0);
    std::fill_n(ce_im, s, 0.0);
    for (Py_ssize_t a = 0; a < s; ++a) {
        const double zr = Z[2 * a], zi = Z[2 * a + 1];
        const double* u_row = U + a * s;
        for (Py_ssize_t i = 0; i < s; ++i) {
            ce_re[i] += u_row[i] * zr;
            ce_im[i] += u_row[i] * zi;
        }
    }

    const double half_t = 0.5 * duration;
    const bool use_table = build_half_phase_table(E, s, half_t, cs, sn);

    for (Py_ssize_t i = 0; i < s; ++i) {
        c_re[i * s + i] = (ce_re[i] * ce_re[i] + ce_im[i] * ce_im[i]) * duration;
        for (Py_ssize_t j = i + 1; j < s; ++j) {
            const double phase = half_t * (E[i] - E[j]);
            double ir, ii;
            sinc_exp_phase(phase, use_table, cs[i], sn[i], cs[j], sn[j], duration, ir, ii);
            const double pr = ce_re[i] * ce_re[j] + ce_im[i] * ce_im[j];
            const double pi = ce_re[i] * ce_im[j] - ce_im[i] * ce_re[j];
            const double val_re = pr * ir - pi * ii;
            c_re[i * s + j] = val_re;
            c_re[j * s + i] = val_re;
        }
    }

    for (Py_ssize_t i = 0; i < s; ++i) {
        double* tmp_row = tmp_re + i * s;
        std::fill_n(tmp_row, s, 0.0);
        const double* u_row = U + i * s;
        for (Py_ssize_t k = 0; k < s; ++k) {
            const double uik = u_row[k];
            const double* c_row = c_re + k * s;
            for (Py_ssize_t j = 0; j < s; ++j) tmp_row[j] += uik * c_row[j];
        }
    }

    for (Py_ssize_t i = 0; i < s; ++i) {
        const double* t_row = tmp_re + i * s;
        for (Py_ssize_t j = i; j < s; ++j) {
            const double* u_row = U + j * s;
            double acc = 0.0;
            for (Py_ssize_t k = 0; k < s; ++k) acc += t_row[k] * u_row[k];
            dens_re[i * s + j] = acc;
            dens_re[j * s + i] = acc;
        }
    }

    std::fill_n(out_p, d, 0.0);
    const double half_gd = 0.5 * gamma * duration;
    for (Py_ssize_t i = 0; i < s; ++i) {
        for (Py_ssize_t j = 0; j < s; ++j) {
            const double w = -0.5 * dens_re[i * s + j] + (i == j ? half_gd : 0.0);
            const double* g_ptr = G + (i * s + j) * d;
            for (Py_ssize_t a = 0; a < d; ++a) out_p[a] += w * g_ptr[a];
        }
    }

    int bad = 0;
    for (Py_ssize_t a = 0; a < d; ++a) bad |= !std::isfinite(out_p[a]);

    for (Py_ssize_t i = 0; i < s; ++i) {
        const double angle = -duration * E[i];
        const double ca = std::cos(angle), sa = std::sin(angle);
        rot_re[i] = ce_re[i] * ca - ce_im[i] * sa;
        rot_im[i] = ce_re[i] * sa + ce_im[i] * ca;
    }
    for (Py_ssize_t a = 0; a < s; ++a) {
        const double* u_row = U + a * s;
        double zr = 0.0, zi = 0.0;
        for (Py_ssize_t i = 0; i < s; ++i) {
            zr += u_row[i] * rot_re[i];
            zi += u_row[i] * rot_im[i];
        }
        out_z[2 * a] = zr;
        out_z[2 * a + 1] = zi;
        bad |= !std::isfinite(zr) || !std::isfinite(zi);
    }
    return bad;
}

static int frame_general(
    Py_ssize_t s, Py_ssize_t d, double duration, double gamma,
    bool real_u, bool real_g,
    const double* E, const double* U, const double* Z, const double* G,
    double* out_z, double* out_p, double* work) {
    const size_t ss = static_cast<size_t>(s) * static_cast<size_t>(s);
    double* ce_re = work;
    double* ce_im = ce_re + s;
    double* rot_re = ce_im + s;
    double* rot_im = rot_re + s;
    double* cs = rot_im + s;
    double* sn = cs + s;
    double* u_re = sn + s;
    double* u_im = u_re + ss;
    double* c_re = u_im + ss;
    double* c_im = c_re + ss;
    double* tmp_re = c_im + ss;
    double* tmp_im = tmp_re + ss;
    double* d_re = tmp_im + ss;
    double* d_im = d_re + ss;

    if (real_u) {
        std::memcpy(u_re, U, ss * sizeof(double));
        std::fill_n(u_im, ss, 0.0);
    } else {
        for (size_t idx = 0; idx < ss; ++idx) {
            u_re[idx] = U[2 * idx];
            u_im[idx] = U[2 * idx + 1];
        }
    }

    std::fill_n(ce_re, s, 0.0);
    std::fill_n(ce_im, s, 0.0);
    for (Py_ssize_t a = 0; a < s; ++a) {
        const double zr = Z[2 * a], zi = Z[2 * a + 1];
        const double* ur_row = u_re + a * s;
        const double* ui_row = u_im + a * s;
        for (Py_ssize_t i = 0; i < s; ++i) {
            ce_re[i] += ur_row[i] * zr + ui_row[i] * zi;
            ce_im[i] += ur_row[i] * zi - ui_row[i] * zr;
        }
    }

    const double half_t = 0.5 * duration;
    const bool use_table = build_half_phase_table(E, s, half_t, cs, sn);

    for (Py_ssize_t i = 0; i < s; ++i) {
        c_re[i * s + i] = (ce_re[i] * ce_re[i] + ce_im[i] * ce_im[i]) * duration;
        c_im[i * s + i] = 0.0;
        for (Py_ssize_t j = i + 1; j < s; ++j) {
            const double phase = half_t * (E[i] - E[j]);
            double ir, ii;
            sinc_exp_phase(phase, use_table, cs[i], sn[i], cs[j], sn[j], duration, ir, ii);
            const double pr = ce_re[i] * ce_re[j] + ce_im[i] * ce_im[j];
            const double pi = ce_re[i] * ce_im[j] - ce_im[i] * ce_re[j];
            const double vr = pr * ir - pi * ii;
            const double vi = pr * ii + pi * ir;
            c_re[i * s + j] = vr;
            c_im[i * s + j] = vi;
            c_re[j * s + i] = vr;
            c_im[j * s + i] = -vi;
        }
    }

    for (Py_ssize_t i = 0; i < s; ++i) {
        double* tr_row = tmp_re + i * s;
        double* ti_row = tmp_im + i * s;
        std::fill_n(tr_row, s, 0.0);
        std::fill_n(ti_row, s, 0.0);
        const double* ur_row = u_re + i * s;
        const double* ui_row = u_im + i * s;
        for (Py_ssize_t k = 0; k < s; ++k) {
            const double ur = ur_row[k], ui = ui_row[k];
            const double* cr_row = c_re + k * s;
            const double* ci_row = c_im + k * s;
            for (Py_ssize_t j = 0; j < s; ++j) {
                tr_row[j] += ur * cr_row[j] + ui * ci_row[j];
                ti_row[j] += ur * ci_row[j] - ui * cr_row[j];
            }
        }
    }

    for (Py_ssize_t i = 0; i < s; ++i) {
        const double* tr_row = tmp_re + i * s;
        const double* ti_row = tmp_im + i * s;
        for (Py_ssize_t j = i; j < s; ++j) {
            const double* ur_row = u_re + j * s;
            const double* ui_row = u_im + j * s;
            double ar = 0.0, ai = 0.0;
            for (Py_ssize_t k = 0; k < s; ++k) {
                ar += tr_row[k] * ur_row[k] - ti_row[k] * ui_row[k];
                ai += tr_row[k] * ui_row[k] + ti_row[k] * ur_row[k];
            }
            d_re[i * s + j] = ar;
            d_re[j * s + i] = ar;
            if (i == j) {
                d_im[i * s + i] = 0.0;
            } else {
                d_im[i * s + j] = ai;
                d_im[j * s + i] = -ai;
            }
        }
    }

    std::fill_n(out_p, d, 0.0);
    const double half_gd = 0.5 * gamma * duration;
    if (real_g) {
        for (Py_ssize_t i = 0; i < s; ++i) {
            for (Py_ssize_t j = 0; j < s; ++j) {
                const double w = -0.5 * d_re[i * s + j] + (i == j ? half_gd : 0.0);
                const double* g_ptr = G + (i * s + j) * d;
                for (Py_ssize_t a = 0; a < d; ++a) out_p[a] += w * g_ptr[a];
            }
        }
    } else {
        for (Py_ssize_t i = 0; i < s; ++i) {
            for (Py_ssize_t j = 0; j < s; ++j) {
                const double wr = -0.5 * d_re[i * s + j] + (i == j ? half_gd : 0.0);
                const double wi = 0.5 * d_im[i * s + j];
                const double* g_ptr = G + 2 * (i * s + j) * d;
                for (Py_ssize_t a = 0; a < d; ++a)
                    out_p[a] += wr * g_ptr[2 * a] + wi * g_ptr[2 * a + 1];
            }
        }
    }

    int bad = 0;
    for (Py_ssize_t a = 0; a < d; ++a) bad |= !std::isfinite(out_p[a]);

    for (Py_ssize_t i = 0; i < s; ++i) {
        const double angle = -duration * E[i];
        const double ca = std::cos(angle), sa = std::sin(angle);
        rot_re[i] = ce_re[i] * ca - ce_im[i] * sa;
        rot_im[i] = ce_re[i] * sa + ce_im[i] * ca;
    }
    for (Py_ssize_t a = 0; a < s; ++a) {
        const double* ur_row = u_re + a * s;
        const double* ui_row = u_im + a * s;
        double zr = 0.0, zi = 0.0;
        for (Py_ssize_t i = 0; i < s; ++i) {
            zr += ur_row[i] * rot_re[i] - ui_row[i] * rot_im[i];
            zi += ur_row[i] * rot_im[i] + ui_row[i] * rot_re[i];
        }
        out_z[2 * a] = zr;
        out_z[2 * a + 1] = zi;
        bad |= !std::isfinite(zr) || !std::isfinite(zi);
    }
    return bad;
}

PyObject* mapping_flow(PyObject*, PyObject* args) {
    PyObject *eo, *uo, *zo, *go, *outzo, *outpo;
    double duration, gamma;
    int nt;
    int check_finite = 1;
    if (!PyArg_ParseTuple(args, "OOOOddOOi|i",
                          &eo, &uo, &zo, &go, &duration, &gamma, &outzo, &outpo, &nt, &check_finite))
        return nullptr;
    try {
        if (!std::isfinite(duration) || !std::isfinite(gamma) || nt < 1)
            throw std::invalid_argument("finite duration/gamma and positive threads required");
        Buffer e(eo), u(uo), z(zo), g(go), oz(outzo, true), op(outpo, true);
        if (e.view.ndim != 2 || g.view.ndim != 4)
            throw std::invalid_argument("expected batched eigensystem and gradients");
        const Py_ssize_t batch = e.view.shape[0], s = e.view.shape[1], d = g.view.shape[3];
        e.check({batch, s}, false);
        const bool real_u = u.check_real_or_complex({batch, s, s});
        z.check({batch, s}, true);
        const bool real_g = g.check_real_or_complex({batch, s, s, d});
        oz.check({batch, s}, true);
        op.check({batch, d}, false);
        if (check_finite) {
            if (!e.finite() || !u.finite() || !z.finite() || !g.finite())
                throw std::invalid_argument("nonfinite electronic input");
        }
        for (const Buffer* output : {&oz, &op})
            for (const Buffer* input : {&e, &u, &z, &g})
                if (overlaps(*output, *input))
                    throw std::invalid_argument("electronic input/output buffers must not alias");
        if (overlaps(oz, op))
            throw std::invalid_argument("electronic output buffers must not alias");

        const size_t ss = static_cast<size_t>(s) * static_cast<size_t>(s);
        const size_t total_work = static_cast<size_t>(batch) * ss * (static_cast<size_t>(s) + static_cast<size_t>(d));
        nt = static_cast<int>(std::min<Py_ssize_t>(nt, batch));
        #ifndef _OPENMP
        nt = 1;
        #else
        if (batch < 4 || total_work < 4096) nt = 1;
        #endif

        const bool fast_real = real_u && real_g;
        const size_t width = (fast_real ? 3 : 8) * ss + 6 * static_cast<size_t>(s);
        constexpr size_t kStackDoubles = 2560; // fits S<=16 general (2144) and S<=28 real (2520)
        double stack_work[kStackDoubles];
        std::vector<double> heap_work;
        double* work_ptr = stack_work;
        if (nt > 1 || width > kStackDoubles) {
            if (width > std::numeric_limits<size_t>::max() / static_cast<size_t>(nt))
                throw std::bad_alloc();
            heap_work.resize(width * static_cast<size_t>(nt));
            work_ptr = heap_work.data();
        }

        const size_t u_stride = (real_u ? 1 : 2) * ss;
        const size_t g_stride = (real_g ? 1 : 2) * ss * static_cast<size_t>(d);
        const double* e_base = e.data();
        const double* u_base = u.data();
        const double* z_base = z.data();
        const double* g_base = g.data();
        double* oz_base = oz.output();
        double* op_base = op.output();

        int bad = 0;
        Py_BEGIN_ALLOW_THREADS
        if (fast_real) {
            #pragma omp parallel for num_threads(nt) schedule(static) reduction(|:bad) if(nt > 1)
            for (Py_ssize_t b = 0; b < batch; ++b) {
                int thread = 0;
                #ifdef _OPENMP
                if (nt > 1) thread = omp_get_thread_num();
                #endif
                bad |= frame_real_u_real_g(
                    s, d, duration, gamma,
                    e_base + b * s,
                    u_base + static_cast<size_t>(b) * u_stride,
                    z_base + 2 * b * s,
                    g_base + static_cast<size_t>(b) * g_stride,
                    oz_base + 2 * b * s,
                    op_base + b * d,
                    work_ptr + width * static_cast<size_t>(thread));
            }
        } else {
            #pragma omp parallel for num_threads(nt) schedule(static) reduction(|:bad) if(nt > 1)
            for (Py_ssize_t b = 0; b < batch; ++b) {
                int thread = 0;
                #ifdef _OPENMP
                if (nt > 1) thread = omp_get_thread_num();
                #endif
                bad |= frame_general(
                    s, d, duration, gamma, real_u, real_g,
                    e_base + b * s,
                    u_base + static_cast<size_t>(b) * u_stride,
                    z_base + 2 * b * s,
                    g_base + static_cast<size_t>(b) * g_stride,
                    oz_base + 2 * b * s,
                    op_base + b * d,
                    work_ptr + width * static_cast<size_t>(thread));
            }
        }
        Py_END_ALLOW_THREADS
        if (bad) throw std::runtime_error("electronic flow produced nonfinite output");
        Py_RETURN_NONE;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"mapping_flow", mapping_flow, METH_VARARGS, "Batched exact mapping flow and nuclear impulse."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_electronic", "Exact electronic mapping contractions", -1, methods, nullptr, nullptr, nullptr, nullptr};

} // namespace

PyMODINIT_FUNC PyInit__electronic() {
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddIntConstant(result, "MAPPING_FLOW_API", 1) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
