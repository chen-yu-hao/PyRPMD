/* Shared CPython C-API RAII wrappers, overflow checks, and buffer aliasing utilities.
 * No NumPy C ABI dependency; C++17 + <Python.h> only.
 */
#ifndef PYRPMD_PY_COMPAT_HPP
#define PYRPMD_PY_COMPAT_HPP

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace pyrpmd_native {

struct NonfiniteError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline bool overlaps(const void* a, size_t bytes_a, const void* b, size_t bytes_b) noexcept {
    if (!a || !b || bytes_a == 0 || bytes_b == 0) return false;
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? (y - x) < static_cast<std::uintptr_t>(bytes_a)
                  : (x - y) < static_cast<std::uintptr_t>(bytes_b);
}

inline bool overlaps(const Py_buffer& a, const Py_buffer& b) noexcept {
    if (a.len <= 0 || b.len <= 0) return false;
    return overlaps(a.buf, static_cast<size_t>(a.len), b.buf, static_cast<size_t>(b.len));
}

inline size_t checked_mul_size(size_t a, size_t b, const char* msg = "native size overflow") {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(msg);
    }
    return a * b;
}

inline Py_ssize_t checked_mul(Py_ssize_t a, Py_ssize_t b,
                              const char* msg = "native array size overflow") {
    if (a < 0 || b < 0) {
        throw std::invalid_argument("native array size must be nonnegative");
    }
    if (a != 0 && b > PY_SSIZE_T_MAX / a) {
        throw std::overflow_error(msg);
    }
    return a * b;
}

inline double pairwise_sum(const double* values, Py_ssize_t n) noexcept {
    if (n <= 0) return 0.;
    if (n <= 128) {
        double lanes[8] = {0., 0., 0., 0., 0., 0., 0., 0.};
        Py_ssize_t i = 0;
        for (; i + 8 <= n; i += 8) {
            lanes[0] += values[i];     lanes[1] += values[i + 1];
            lanes[2] += values[i + 2]; lanes[3] += values[i + 3];
            lanes[4] += values[i + 4]; lanes[5] += values[i + 5];
            lanes[6] += values[i + 6]; lanes[7] += values[i + 7];
        }
        double result = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                      + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (; i < n; ++i) result += values[i];
        return result;
    }
    Py_ssize_t split = n / 2;
    split -= split % 8;
    return pairwise_sum(values, split) + pairwise_sum(values + split, n - split);
}

struct PyRef {
    PyObject* p = nullptr;
    explicit PyRef(PyObject* x, const char* msg = "invalid native descriptor") : p(x) {
        if (!p) throw std::invalid_argument(msg);
    }
    ~PyRef() { Py_XDECREF(p); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& other) noexcept : p(other.p) { other.p = nullptr; }
    PyRef& operator=(PyRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(p);
            p = other.p;
            other.p = nullptr;
        }
        return *this;
    }
    PyObject* release() noexcept {
        PyObject* out = p;
        p = nullptr;
        return out;
    }
};

struct ReleaseGIL {
    PyThreadState* state = nullptr;
    ReleaseGIL() : state(PyEval_SaveThread()) {}
    ~ReleaseGIL() {
        if (state) PyEval_RestoreThread(state);
    }
    ReleaseGIL(const ReleaseGIL&) = delete;
    ReleaseGIL& operator=(const ReleaseGIL&) = delete;
};

struct Buffer {
    Py_buffer view{};
    bool held = false;

    Buffer() = default;

    explicit Buffer(PyObject* obj, bool writable = false,
                    const char* acquire_err = "contiguous buffer required") {
        acquire(obj, writable, acquire_err);
    }

    Buffer(PyObject* obj, Py_ssize_t expected_bytes, const char* format, bool writable,
           const char* acquire_err = "expected contiguous native output/input buffer",
           const char* mismatch_err = "native buffer size/dtype mismatch") {
        acquire(obj, expected_bytes, format, writable, acquire_err, mismatch_err);
    }

    ~Buffer() { release(); }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept : view(other.view), held(other.held) {
        other.view = Py_buffer{};
        other.held = false;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            release();
            view = other.view;
            held = other.held;
            other.view = Py_buffer{};
            other.held = false;
        }
        return *this;
    }

    void release() noexcept {
        if (held) {
            PyBuffer_Release(&view);
            view = Py_buffer{};
            held = false;
        }
    }

    void acquire(PyObject* obj, bool writable = false,
                 const char* acquire_err = "contiguous buffer required") {
        release();
        const int flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_C_CONTIGUOUS
                        | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj, &view, flags) < 0) {
            view = Py_buffer{};
            throw std::invalid_argument(acquire_err);
        }
        held = true;
    }

    void acquire(PyObject* obj, Py_ssize_t expected_bytes, const char* format, bool writable,
                 const char* acquire_err = "expected contiguous native output/input buffer",
                 const char* mismatch_err = "native buffer size/dtype mismatch") {
        release();
        const int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(obj, &view, flags) < 0) {
            view = Py_buffer{};
            throw std::invalid_argument(acquire_err);
        }
        held = true;
        if (expected_bytes < 0 || view.len != expected_bytes || !view.format
                || std::strcmp(view.format, format) != 0) {
            release();
            throw std::invalid_argument(mismatch_err);
        }
    }

    bool has_format(const char* format, Py_ssize_t itemsize) const noexcept {
        return view.format && std::strcmp(view.format, format) == 0 && view.itemsize == itemsize;
    }

    bool is_real64() const noexcept { return has_format("d", 8); }
    bool is_complex128() const noexcept { return has_format("Zd", 16); }

    void check_shape(std::initializer_list<Py_ssize_t> shape,
                     const char* err = "buffer shape mismatch") const {
        if (view.ndim != static_cast<int>(shape.size())) throw std::invalid_argument(err);
        int idx = 0;
        for (Py_ssize_t dim : shape) {
            if (dim < 1 || view.shape[idx++] != dim) throw std::invalid_argument(err);
        }
    }

    void check(std::initializer_list<Py_ssize_t> shape, const char* format = "d",
               const char* err = "buffer dtype or rank mismatch") const {
        const Py_ssize_t expected_itemsize =
            std::strcmp(format, "Zd") == 0 ? 16 :
            (std::strcmp(format, "?") == 0 || std::strcmp(format, "B") == 0) ? 1 : 8;
        if (!has_format(format, expected_itemsize)) throw std::invalid_argument(err);
        check_shape(shape, err);
    }

    const double* data() const noexcept { return static_cast<const double*>(view.buf); }
    double* doubles() noexcept { return static_cast<double*>(view.buf); }
    const double* doubles() const noexcept { return static_cast<const double*>(view.buf); }
    const int64_t* ints() const noexcept { return static_cast<const int64_t*>(view.buf); }
    void* raw() noexcept { return view.buf; }
    const void* raw() const noexcept { return view.buf; }
    Py_ssize_t len() const noexcept { return view.len; }
    Py_ssize_t size_doubles() const noexcept { return view.len / static_cast<Py_ssize_t>(sizeof(double)); }
};

inline bool overlaps(const Buffer& a, const Buffer& b) noexcept {
    return a.held && b.held && overlaps(a.view, b.view);
}

inline void require_disjoint(std::initializer_list<const Buffer*> buffers,
                             const char* msg = "native buffers must not alias") {
    for (auto a = buffers.begin(); a != buffers.end(); ++a) {
        if (!*a) continue;
        for (auto b = a + 1; b != buffers.end(); ++b) {
            if (!*b) continue;
            if (overlaps(**a, **b)) throw std::invalid_argument(msg);
        }
    }
}

inline PyObject* translate_exception(PyObject* fallback_exc = PyExc_ValueError) noexcept {
    try {
        throw;
    } catch (const std::bad_alloc&) {
        PyErr_Clear();
        return PyErr_NoMemory();
    } catch (const NonfiniteError& error) {
        PyErr_Clear();
        PyErr_SetString(PyExc_FloatingPointError, error.what());
        return nullptr;
    } catch (const std::invalid_argument& error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(fallback_exc, error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown native C++ exception");
        return nullptr;
    }
}

inline std::string fetch_python_error_message(const char* fallback = "Python evaluation failed") {
#if PY_VERSION_HEX >= 0x030C0000
    PyObject* exc = PyErr_GetRaisedException();
    if (!exc) return fallback;
    PyObject* rendered = PyObject_Str(exc);
    const char* message = rendered ? PyUnicode_AsUTF8(rendered) : nullptr;
    std::string result = message ? message : fallback;
    Py_XDECREF(rendered);
    Py_DECREF(exc);
    PyErr_Clear();
    return result;
#else
    PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
    PyErr_Fetch(&type, &value, &trace);
    PyErr_NormalizeException(&type, &value, &trace);
    PyObject* rendered = value ? PyObject_Str(value) : nullptr;
    const char* message = rendered ? PyUnicode_AsUTF8(rendered) : nullptr;
    std::string result = message ? message : fallback;
    Py_XDECREF(rendered);
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(trace);
    PyErr_Clear();
    return result;
#endif
}

} // namespace pyrpmd_native

#endif // PYRPMD_PY_COMPAT_HPP
