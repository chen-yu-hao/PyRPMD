/* Fused BCB propagation. No Python calls, allocation or GIL acquisition in step loops.
 * CV/flux conventions follow cv.py / bias.py and their retained MIT notices.
 */
#ifndef PYRPMD_FUSED_HPP
#define PYRPMD_FUSED_HPP

#include <Python.h>

namespace fused {

PyObject* bind_pes(PyObject* self, PyObject* args);
PyObject* run_block(PyObject* self, PyObject* args);

} // namespace fused

#endif // PYRPMD_FUSED_HPP
