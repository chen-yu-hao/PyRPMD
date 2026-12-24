/* Native PILE-L/TRPMD sampling blocks. */
#ifndef PYRPMD_SAMPLING_BLOCK_H
#define PYRPMD_SAMPLING_BLOCK_H

#include <Python.h>

namespace fused_blocks {

PyObject* advance_sampling(PyObject* self, PyObject* args);

} // namespace fused_blocks

#endif
