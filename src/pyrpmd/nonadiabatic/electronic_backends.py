"""Batched exact fixed-nuclear-coordinate mapping flow, in atomic units.

All backends integrate both the electronic vector and its nuclear impulse.
``native`` uses batched LAPACK diagonalization followed by a C++/OpenMP
contraction kernel. ``torch`` uses device-resident tensor operations; the
NumPy-facing wrapper explicitly transfers its results back to the host.
"""
from __future__ import annotations

import importlib.util
import numpy as np


def _scalar(value, name):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "fiu" or not np.isfinite(a):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(a)


def _threads(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("threads must be a positive integer")
    return int(value)


def validate_electronic_backend(backend="numpy", device="cpu"):
    """Validate a requested backend without silently choosing another one."""
    if backend not in ("numpy", "native", "torch"):
        raise ValueError("electronic_backend must be numpy, native or torch")
    if not isinstance(device, str) or not device:
        raise ValueError("electronic_device must be a nonempty device string")
    if backend != "torch":
        if device != "cpu":
            raise ValueError("only the torch electronic backend accepts a non-CPU device")
        if backend == "native":
            try:
                from .. import _electronic
            except ImportError as error:
                raise RuntimeError("native electronic extension is unavailable; rebuild PyRPMD") from error
            if getattr(_electronic, "MAPPING_FLOW_API", None) != 1:
                raise RuntimeError("native electronic extension API mismatch; rebuild PyRPMD")
        return
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("torch electronic backend requires the optional PyTorch dependency") from error
    try:
        selected = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("invalid electronic_device") from error
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("electronic_device supports cpu or cuda[:index] with complex128")
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        if selected.index is not None and selected.index >= torch.cuda.device_count():
            raise ValueError("CUDA device index is out of range")


def electronic_backend_capabilities():
    """Report installation and hardware availability; no performance claim."""
    native = False
    try:
        from .. import _electronic
        native = getattr(_electronic, "MAPPING_FLOW_API", None) == 1
    except ImportError:
        pass
    torch_installed = importlib.util.find_spec("torch") is not None
    cuda = False
    if torch_installed:
        import torch
        cuda = torch.cuda.is_available()
    return {"numpy": True, "native": native, "torch": torch_installed,
            "cuda_available": cuda, "precision": "float64/complex128"}


def _inputs(z, matrix, gradients, *, validate=True):
    z, v, g = (np.asarray(a) for a in (z, matrix, gradients))
    if not validate:
        leading, states = z.shape[:-1], z.shape[-1]
        v_dtype = np.float64 if v.dtype.kind in "fiu" else np.complex128
        g_dtype = np.float64 if g.dtype.kind in "fiu" else np.complex128
        return (np.ascontiguousarray(z, dtype=np.complex128),
                np.ascontiguousarray(v, dtype=v_dtype),
                np.ascontiguousarray(g, dtype=g_dtype), leading, states)
    if any(a.dtype.kind not in "fciu" or not np.isfinite(a).all() for a in (z, v, g)):
        raise ValueError("electronic inputs must be finite numerical arrays")
    if z.ndim < 1 or min(z.shape) < 1:
        raise ValueError("z must have nonempty shape [..., S]")
    leading, states = z.shape[:-1], z.shape[-1]
    if v.shape != (*leading, states, states):
        raise ValueError("matrix must have shape [..., S, S] matching z")
    if (g.ndim != len(leading) + 4 or g.shape[:len(leading) + 2] != v.shape
            or g.shape[-2] < 1 or g.shape[-1] != 3):
        raise ValueError("gradients must have shape [..., S, S, N, 3]")
    axis = len(leading)
    v_real = v.dtype.kind in "fiu"
    g_real = g.dtype.kind in "fiu"
    v_adj = v.swapaxes(-1, -2) if v_real else v.swapaxes(-1, -2).conj()
    v_err = float(np.max(np.abs(v - v_adj)))
    if not (v_err <= 1e-12):
        raise ValueError("matrix must be Hermitian")
    g_adj = g.swapaxes(axis, axis + 1) if g_real else g.swapaxes(axis, axis + 1).conj()
    g_err = float(np.max(np.abs(g - g_adj)))
    if not (g_err <= 1e-12):
        raise ValueError("matrix gradients must be Hermitian")
    v_dtype = np.float64 if v_real else np.complex128
    g_dtype = np.float64 if g_real else np.complex128
    if v_err > 0.0:
        v = 0.5 * (v + v_adj)
    if g_err > 0.0:
        g = 0.5 * (g + g_adj)
    return (np.ascontiguousarray(z, dtype=np.complex128),
            np.ascontiguousarray(v, dtype=v_dtype),
            np.ascontiguousarray(g, dtype=g_dtype), leading, states)


def _numpy_flow_from_eigh(z, energies, vectors, gradients, duration, gamma):
    """Core batched NumPy flow given precomputed eigensystem ``(energies, vectors)``."""
    b_size, states = z.shape
    atoms = gradients.shape[-2]
    d = 3 * atoms
    real_v = np.isrealobj(vectors)
    real_g = np.isrealobj(gradients)
    real_model = real_v and real_g
    if real_v:
        ze = np.matmul(vectors.swapaxes(1, 2), z[..., None])[..., 0]
    else:
        ze = np.matmul(vectors.conj().swapaxes(1, 2), z[..., None])[..., 0]
    phase = (0.5 * duration) * (energies[:, :, None] - energies[:, None, :])
    integral = duration * np.sinc(phase / np.pi) * np.exp(1j * phase)
    density_e = ze.conj()[:, :, None] * ze[:, None, :] * integral
    if real_model:
        density_e_re = density_e.real
        density = np.matmul(np.matmul(vectors, density_e_re), vectors.swapaxes(1, 2))
        g_flat = gradients.reshape(b_size, states * states, d)
        impulse = 0.5 * np.matmul(
            density.reshape(b_size, 1, states * states), g_flat
        ).reshape(b_size, atoms, 3)
        trace_g = np.trace(gradients, axis1=1, axis2=2)
    else:
        density = np.matmul(np.matmul(vectors.conj(), density_e), vectors.swapaxes(1, 2))
        g_flat = gradients.reshape(b_size, states * states, d)
        if real_g:
            impulse = 0.5 * np.matmul(
                np.ascontiguousarray(density.real).reshape(b_size, 1, states * states), g_flat
            ).reshape(b_size, atoms, 3)
            trace_g = np.trace(gradients, axis1=1, axis2=2)
        else:
            d_re = np.ascontiguousarray(density.real).reshape(b_size, 1, states * states)
            d_im = np.ascontiguousarray(density.imag).reshape(b_size, 1, states * states)
            g_re = np.ascontiguousarray(g_flat.real)
            g_im = np.ascontiguousarray(g_flat.imag)
            impulse = 0.5 * (np.matmul(d_re, g_re) - np.matmul(d_im, g_im)).reshape(b_size, atoms, 3)
            trace_g = np.trace(gradients, axis1=1, axis2=2).real
    impulse -= (0.5 * gamma * duration) * trace_g
    delta = -impulse
    rotated = np.matmul(vectors, (ze * np.exp((-1j * duration) * energies))[..., None])[..., 0]
    return rotated, delta


def _numpy_flow(z, matrix, gradients, duration, gamma, eigensystem=None):
    if eigensystem is None:
        energies, vectors = np.linalg.eigh(matrix)
    else:
        energies, vectors = eigensystem
    rotated, delta = _numpy_flow_from_eigh(z, energies, vectors, gradients, duration, gamma)
    return rotated, delta, (energies, vectors)


def _electronic_mapping_flow_prepared(
    z, matrix, gradients, duration, *, gamma=1.0, backend="numpy", device="cpu",
    threads=1, validate=True, eigensystem=None, return_eigensystem=False,
):
    if validate:
        duration, gamma = _scalar(duration, "duration"), _scalar(gamma, "gamma")
        threads = _threads(threads)
        validate_electronic_backend(backend, device)
    else:
        duration = float(duration)
        gamma = float(gamma)
        threads = int(threads)
    z, v, g, leading, states = _inputs(z, matrix, gradients, validate=validate)
    atoms = g.shape[-2]
    flat_z, flat_v = z.reshape(-1, states), v.reshape(-1, states, states)
    flat_g = g.reshape(-1, states, states, atoms, 3)
    if backend == "numpy":
        rotated, delta, eigs = _numpy_flow(flat_z, flat_v, flat_g, duration, gamma, eigensystem=eigensystem)
    elif backend == "native":
        from .. import _electronic
        if eigensystem is None:
            energies, vectors = np.linalg.eigh(flat_v)
            energies = np.ascontiguousarray(energies, dtype=np.float64)
            vectors = np.ascontiguousarray(vectors)
        else:
            energies, vectors = eigensystem
        eigs = (energies, vectors)
        rotated = np.empty_like(flat_z)
        delta = np.empty((len(flat_z), atoms, 3), dtype=np.float64)
        _electronic.mapping_flow(
            energies, vectors, flat_z,
            flat_g.reshape(len(flat_z), states, states, 3 * atoms), duration, gamma,
            rotated, delta.reshape(len(flat_z), 3 * atoms), threads, 1 if validate else 0)
    else:
        import torch
        tz_in = torch.as_tensor(flat_z, dtype=torch.complex128, device=device)
        v_tdtype = torch.float64 if flat_v.dtype == np.float64 else torch.complex128
        g_tdtype = torch.float64 if flat_g.dtype == np.float64 else torch.complex128
        tv_in = torch.as_tensor(flat_v, dtype=v_tdtype, device=device)
        tg_in = torch.as_tensor(flat_g, dtype=g_tdtype, device=device)
        eigs_in = None
        if eigensystem is not None:
            eigs_in = (
                torch.as_tensor(eigensystem[0], dtype=torch.float64, device=device),
                torch.as_tensor(eigensystem[1], dtype=v_tdtype, device=device),
            )
        tz, tp, eigs = _torch_mapping_flow_core(
            tz_in, tv_in, tg_in, duration, gamma=gamma, validate=False,
            eigensystem=eigs_in, return_eigensystem=return_eigensystem)
        rotated, delta = tz.cpu().numpy(), tp.cpu().numpy()
        if return_eigensystem and eigs is not None:
            eigs = (eigs[0].detach().cpu().numpy(), eigs[1].detach().cpu().numpy())
    if not np.isfinite(rotated).all() or not np.isfinite(delta).all():
        raise FloatingPointError("electronic mapping flow produced nonfinite output")
    out_z = rotated.reshape(*leading, states)
    out_p = delta.reshape(*leading, atoms, 3)
    if return_eigensystem:
        return out_z, out_p, eigs
    return out_z, out_p


def electronic_mapping_flow(z, matrix, gradients, duration, *, gamma=1.0,
                            backend="numpy", device="cpu", threads=1, validate=True):
    """Return ``(z_new, delta_p)`` for the exact mapping Hamiltonian flow.

    The Hamiltonian is ``(z^dagger V z - gamma*Tr(V))/2``. Add ``delta_p``
    to the nuclear momentum. Shapes are ``z[...,S]``, ``V[...,S,S]`` and
    positive gradients ``G[...,S,S,N,3]``; leading dimensions may include
    trajectory and bead. Degenerate eigenvalues use the analytic sinc limit.
    Inputs are not mutated. All outputs retain float64/complex128 precision.
    """
    return _electronic_mapping_flow_prepared(
        z, matrix, gradients, duration, gamma=gamma, backend=backend,
        device=device, threads=threads, validate=validate,
    )


def _torch_mapping_flow_core(
    z, matrix, gradients, duration, *, gamma=1.0, validate=True,
    eigensystem=None, return_eigensystem=False,
):
    import torch
    if validate:
        duration, gamma = _scalar(duration, "duration"), _scalar(gamma, "gamma")
        arrays = (z, matrix, gradients)
        if any(not isinstance(a, torch.Tensor) for a in arrays):
            raise TypeError("torch flow requires tensors")
        if any(a.dtype != torch.complex128 or a.device != z.device for a in arrays):
            raise ValueError("torch flow requires complex128 tensors on one device")
        validate_electronic_backend("torch", str(z.device))
        if z.ndim < 1 or min(z.shape) < 1:
            raise ValueError("z must have nonempty shape [..., S]")
        leading, states = tuple(z.shape[:-1]), z.shape[-1]
        if tuple(matrix.shape) != (*leading, states, states):
            raise ValueError("matrix shape mismatch")
        if (gradients.ndim != len(leading) + 4
                or tuple(gradients.shape[:-2]) != tuple(matrix.shape)
                or gradients.shape[-2] < 1 or gradients.shape[-1] != 3):
            raise ValueError("gradient shape mismatch")
        axis = len(leading)
        # Coalesce input finiteness and Hermiticity checks into a single host sync.
        fin_ok = torch.isfinite(z).all() & torch.isfinite(matrix).all() & torch.isfinite(gradients).all()
        herm_v = (matrix - matrix.mH).abs().le(1e-12).all()
        herm_g = (gradients - gradients.transpose(axis, axis + 1).conj()).abs().le(1e-12).all()
        fin_ok_b, herm_v_b, herm_g_b = torch.stack((fin_ok, herm_v, herm_g)).tolist()
        if not fin_ok_b:
            raise ValueError("electronic inputs must be finite")
        if not herm_v_b:
            raise ValueError("matrix must be Hermitian")
        if not herm_g_b:
            raise ValueError("matrix gradients must be Hermitian")
    else:
        duration = float(duration)
        gamma = float(gamma)
        leading, states = tuple(z.shape[:-1]), z.shape[-1]
        axis = len(leading)

    atoms = gradients.shape[-2]
    d = 3 * atoms
    with torch.no_grad():
        if validate:
            v = 0.5 * (matrix + matrix.mH)
            g = 0.5 * (gradients + gradients.transpose(axis, axis + 1).conj())
        else:
            v = matrix
            g = gradients
        if eigensystem is None:
            energies, vectors = torch.linalg.eigh(v)
        else:
            energies, vectors = eigensystem

        real_v = not vectors.is_complex()
        real_g = not g.is_complex()
        if real_v and real_g:
            ze_ri = torch.matmul(vectors.transpose(-1, -2), torch.view_as_real(z))
            ze = torch.view_as_complex(ze_ri.contiguous())
            phase = (0.5 * duration) * (energies.unsqueeze(-1) - energies.unsqueeze(-2))
            integral = duration * torch.sinc(phase * (1.0 / np.pi)) * torch.exp(1j * phase)
            density_e = (ze.conj().unsqueeze(-1) * ze.unsqueeze(-2) * integral).real
            density = torch.matmul(torch.matmul(vectors, density_e), vectors.transpose(-1, -2))
            g_flat = g.reshape(*leading, states * states, d)
            impulse = 0.5 * torch.matmul(
                density.reshape(*leading, 1, states * states), g_flat
            ).reshape(*leading, atoms, 3)
            trace_g = g.diagonal(dim1=-4, dim2=-3).sum(dim=-1)
            delta = (0.5 * gamma * duration) * trace_g - impulse
            ze_rot = ze * torch.exp((-1j * duration) * energies)
            rot_ri = torch.matmul(vectors, torch.view_as_real(ze_rot))
            rotated = torch.view_as_complex(rot_ri.contiguous())
        else:
            vectors_c = vectors.to(torch.complex128) if real_v else vectors
            ze = torch.matmul(vectors_c.mH, z.unsqueeze(-1)).squeeze(-1)
            phase = (0.5 * duration) * (energies.unsqueeze(-1) - energies.unsqueeze(-2))
            integral = duration * torch.sinc(phase * (1.0 / np.pi)) * torch.exp(1j * phase)
            density_e = ze.conj().unsqueeze(-1) * ze.unsqueeze(-2) * integral
            density = torch.matmul(torch.matmul(vectors_c.conj(), density_e), vectors_c.transpose(-1, -2))
            g_c = g.to(torch.complex128) if real_g else g
            g_flat = g_c.reshape(*leading, states * states, d)
            impulse = 0.5 * torch.matmul(
                density.reshape(*leading, 1, states * states), g_flat
            ).real.reshape(*leading, atoms, 3)
            trace_g = g.diagonal(dim1=-4, dim2=-3).real.sum(dim=-1)
            delta = (0.5 * gamma * duration) * trace_g - impulse
            rotated = torch.matmul(
                vectors_c, (ze * torch.exp((-1j * duration) * energies)).unsqueeze(-1)
            ).squeeze(-1)

        if validate:
            if not bool((torch.isfinite(rotated).all() & torch.isfinite(delta).all()).item()):
                raise FloatingPointError("electronic mapping flow produced nonfinite output")
        eigs = (energies, vectors) if return_eigensystem else None
        return rotated, delta, eigs


def torch_electronic_mapping_flow(z, matrix, gradients, duration, *, gamma=1.0, validate=True):
    """Tensor-in/tensor-out flow that keeps its arrays on one CPU/CUDA device.

    Requires complex128 tensors on the same device when ``validate=True`` (the
    default). Setting ``validate=False`` skips host-synchronizing finiteness
    and Hermiticity checks and accepts real float64 ``matrix``/``gradients``
    tensors for callers that already validated their inputs. This deterministic
    dynamics primitive disables autograd; it does not differentiate through
    an eigensystem.
    """
    rotated, delta, _ = _torch_mapping_flow_core(
        z, matrix, gradients, duration, gamma=gamma, validate=validate,
    )
    return rotated, delta
