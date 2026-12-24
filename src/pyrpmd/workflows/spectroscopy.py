"""Serial spectroscopy trajectories with property-model and phase provenance.

Saved ring-polymer traces are bead averages of property evaluations. The
single-bead f-QCMD and h-CMD routes evaluate the property at their effective
molecular geometry, an explicitly recorded observable approximation. Independent replicas retain
separate time axes. Atomic
checkpoints contain the physical state, RNG, phase clock, and the exact trace
prefix, allowing restart without duplicate frames or re-equilibration.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from ..analysis.spectroscopy import (relative_ir_spectrum, relative_raman_spectrum,
                                     relative_sfg_spectrum)
from ..core.checkpoint import atomic_savez, load_checkpoint
from ..engine.cmd import PACMDDynamics, validate_integer as _integer, validate_scalar as _scalar
from ..engine.dynamics import Dynamics, State
from ..potentials import make_potential
from ..potentials.base import evaluate_checked
from ..potentials.python import import_object
from ..engine.properties import CallablePropertyModel, TorchScriptPropertyModel, validate_property_result
from ..engine.sampling_block import MAX_SAMPLING_STEPS, propagate_sampling_block
from ..core.units import parse_quantity
from ..core.io import file_sha256, fingerprint, jsonable, plugin_module, referenced_files
from .fes import _fingerprint, write_json


class _EndpointForceCache:
    """Stateless single-entry FSAL cache across consecutive spectroscopy blocks.

    Preserves native bindings transparently so native C++ blocks still bypass
    Python completely, while Python potentials reuse end-of-block forces at the
    start of the next block even when ``sample_interval`` is small (1 or 2).
    """

    def __init__(self, potential):
        self._potential = potential
        raw_meta = getattr(potential, "metadata", None)
        self.metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        self._cached_q = None
        self._cached_fn = None
        self._cached_result = None
        caps = self.metadata.get("capabilities", {})
        caps = caps if isinstance(caps, Mapping) else {}
        self._stateless = not any(
            src.get(key) is True
            for src in (self.metadata, caps)
            for key in ("stateful", "history_dependent", "time_dependent")
        )
        if callable(getattr(potential, "native_binding", None)):
            self.native_binding = potential.native_binding

    def evaluate(self, q):
        eval_fn = getattr(self._potential, "evaluate", None)
        if (self._stateless and self._cached_q is not None
                and self._cached_fn == eval_fn and np.array_equal(q, self._cached_q)):
            return self._cached_result
        try:
            result = evaluate_checked(self._potential, q)
        except BaseException:
            self._cached_q = None
            self._cached_fn = None
            self._cached_result = None
            raise
        if self._stateless:
            self._cached_q = np.array(q, dtype=np.float64, copy=True)
            self._cached_fn = eval_fn
            self._cached_result = result
        return result

    def close(self):
        close = getattr(self._potential, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name):
        return getattr(self._potential, name)


SPECTROSCOPY_FIELDS = {
    "method", "integrator", "target_frequency", "friction_scale", "spectra", "sfg_component",
    "max_lag", "window", "sfg_window", "normalize", "laser_wavenumber_cm1",
    "fqcmd_model_file", "hcmd_model_file",
}
PROPERTY_FIELDS = {
    "provider", "factory", "params", "model", "device", "dtype",
    "position_unit", "dipole_unit", "polarizability_unit",
}
KIND = "PyRPMD.spectroscopy.v1"
TRACE_KIND = "PyRPMD.spectroscopy-traces.v2"
_CORRECTION_MODELS = {"f-qcmd": ("fqcmd", "f-QCMD"), "h-cmd": ("hcmd", "h-CMD")}


def resolve_spectroscopy(config, system):
    """Validate a resolved JobSpec before building a potential or writing data."""
    from . import validate_bond_constraint_workflow
    validate_bond_constraint_workflow(system, "spectroscopy")
    table = config.get("spectroscopy", {})
    if not isinstance(table, Mapping) or set(table) - SPECTROSCOPY_FIELDS:
        raise ValueError("unknown spectroscopy fields or non-table spectroscopy options")
    props = config.get("properties")
    if not isinstance(props, Mapping) or set(props) - PROPERTY_FIELDS:
        raise ValueError("properties must be a table containing supported model fields")
    provider = props.get("provider")
    if provider == "python":
        if not isinstance(props.get("factory"), str) or ":" not in props["factory"]:
            raise ValueError("Python properties require factory='module:object'")
        if set(props) - {"provider", "factory", "params"}:
            raise ValueError("Python properties use atomic units; only factory/params are supported")
        if not isinstance(props.get("params", {}), Mapping):
            raise ValueError("properties.params must be a table")
    elif provider == "torchscript":
        if not isinstance(props.get("model"), str) or not props["model"]:
            raise ValueError("TorchScript properties require a model file")
        if "factory" in props or "params" in props:
            raise ValueError("TorchScript properties use the standard tensor dictionary contract")
        for key, default, choices in (
            ("dtype", "float64", ("float32", "float64")),
            ("position_unit", "bohr", ("bohr", "angstrom")),
            ("dipole_unit", "au", ("au", "debye")),
            ("polarizability_unit", "au", ("au", "angstrom3")),
        ):
            if props.get(key, default) not in choices:
                raise ValueError(f"properties.{key} must be one of {choices}")
        if not isinstance(props.get("device", "cpu"), str) or not props.get("device", "cpu"):
            raise ValueError("properties.device must be a nonempty device string")
    else:
        raise ValueError("properties.provider must be python or torchscript")
    method = table.get("method", "pa-cmd")
    if method not in ("pa-cmd", "rpmd", "trpmd", "f-cmd", "f-qcmd", "h-cmd"):
        raise ValueError("spectroscopy.method must be pa-cmd, rpmd, trpmd, f-cmd, f-qcmd or h-cmd; "
                         "real-time QCMD is not implemented")
    if method == "f-cmd" and config["beads"] != 1:
        raise ValueError("f-CMD requires beads=1 on a fitted centroid PMF; do not quantize it again")
    for choice, (prefix, label) in _CORRECTION_MODELS.items():
        key = f"{prefix}_model_file"
        if method == choice:
            if config["beads"] != 1:
                raise ValueError(f"{label} production requires beads=1; do not quantize its fitted potential again")
            if any(system.pbc) or system.cell is not None:
                raise ValueError(f"{label} currently supports only nonperiodic gas-phase triatomic molecules")
            if not isinstance(table.get(key), str) or not table[key].strip():
                raise ValueError(f"{label} requires spectroscopy.{key}")
        elif key in table:
            raise ValueError(f"{key} applies only to {label}")
    if method != "pa-cmd" and "target_frequency" in table:
        raise ValueError("target_frequency applies only to PA-CMD")
    if method not in ("pa-cmd", "trpmd") and "friction_scale" in table:
        raise ValueError("friction_scale applies only to PA-CMD or TRPMD internal modes")
    if system.fixed_atoms:
        raise ValueError("spectroscopy currently requires all atoms mobile")
    for key in ("barostat", "umbrella", "metadynamics", "opes", "plumed", "electronic_friction"):
        if config.get(key):
            raise ValueError(f"spectroscopy requires unbiased fixed-cell production; {key} is not supported")
    parallel = config.get("parallel", {})
    if (parallel.get("backend", "serial") != "serial" or parallel.get("mode", "serial") != "serial"
            or parallel.get("trajectory_workers", 1) != 1 or parallel.get("bead_workers", 1) != 1
            or parallel.get("threads_per_rank", 1) != 1 or parallel.get("pes_ranks", 1) != 1):
        raise ValueError("spectroscopy reference workflow currently supports serial execution")
    loop = config.get("dynamics", {})
    wants_native = (
        loop.get("loop_backend", "auto") == "native"
        or loop.get("native") == "required"
        or config.get("native") == "required"
    )
    if wants_native and method not in ("rpmd", "trpmd"):
        raise ValueError("spectroscopy uses the NumPy reference engine; required native execution is unsupported for this method")
    if loop.get("integrator", "normal-mode-bab") != "normal-mode-bab":
        raise ValueError("spectroscopy reference workflow requires dynamics.integrator='normal-mode-bab'")
    sampling = config.get("sampling", {})
    if sampling.get("engine", "legacy") != "legacy":
        raise ValueError("spectroscopy uses the NumPy reference engine")
    if sampling.get("thermostat", "pile-l") != "pile-l":
        raise ValueError("spectroscopy equilibration uses a normal-mode Langevin thermostat")
    from .sampling import middle_sampling_method
    sampling_method = middle_sampling_method("normal-mode-bab", sampling.get("integrator", "baoab"))
    if method == "pa-cmd" and sampling_method != "baoab":
        raise ValueError("PA-CMD fictitious-mass sampling requires sampling.integrator='baoab'")
    production_method = table.get("integrator")
    if production_method is not None:
        if method != "trpmd":
            raise ValueError("spectroscopy.integrator applies only to TRPMD real-time splitting")
        production_method = middle_sampling_method("normal-mode-bab", production_method)
    options = {
        "method": method,
        "equilibration_steps": _integer(sampling.get("equilibration_steps", 100), "equilibration_steps", 0),
        "production_steps": _integer(sampling.get("production_steps", 1000), "production_steps"),
        "sample_interval": _integer(sampling.get("sample_interval", 10), "sample_interval"),
        "replicas": _integer(sampling.get("replicas", 1), "replicas"),
        "dt": _scalar(config["dt_au"], "dt_au"),
        "sampling_dt": _scalar(sampling.get("dt_au", config["dt_au"]), "sampling.dt_au"),
        "gamma_centroid": _scalar(sampling.get("gamma_centroid", .01), "gamma_centroid"),
        "friction_scale": _scalar(table.get("friction_scale", 1.), "friction_scale", positive=False),
        "checkpoint_steps": _integer(config.get("output", {}).get("checkpoint_steps", 1000), "checkpoint_steps"),
    }
    # Add new identity fields only for the new explicit choices. Default trace
    # fingerprints and old trajectory/RNG histories remain unchanged.
    if method in _CORRECTION_MODELS:
        key = f"{_CORRECTION_MODELS[method][0]}_model_file"
        options[key] = str(Path(table[key]).resolve())
    if sampling_method != "baoab":
        options["sampling_integrator"] = sampling_method
    if production_method is not None:
        options["production_integrator"] = production_method
    if method == "pa-cmd":
        # Wavenumber is an energy unit; hbar=1 converts it to angular frequency.
        value = table.get("target_frequency", "14000 cm^-1")
        try:
            frequency = parse_quantity(value, "energy")
        except ValueError:
            frequency = parse_quantity(value, "frequency")
        options["target_frequency"] = _scalar(frequency, "target_frequency")
    spectra = table.get("spectra", ["ir"])
    if (not isinstance(spectra, (list, tuple)) or not spectra or any(not isinstance(name, str) for name in spectra)
            or len(set(spectra)) != len(spectra)
            or any(name not in ("ir", "raman", "sfg") for name in spectra)):
        raise ValueError("spectra must be a nonempty unique list of ir, raman and/or sfg")
    options["spectra"] = list(spectra)
    frames = options["production_steps"] // options["sample_interval"] + 1
    if frames < (5 if "sfg" in spectra else 3):
        raise ValueError("production must save at least five frames for SFG, three for IR/Raman")
    options["required_properties"] = sorted({
        key for name in spectra for key in ({"ir": ("dipole",), "raman": ("polarizability",),
                                             "sfg": ("dipole", "polarizability")}[name])})
    options["window"] = table.get("window", "hann")
    options["sfg_window"] = table.get("sfg_window", "cosine")
    if options["window"] not in ("hann", "boxcar") or options["sfg_window"] not in ("cosine", "boxcar"):
        raise ValueError("window must be hann/boxcar and sfg_window must be cosine/boxcar")
    options["normalize"] = table.get("normalize", True)
    if not isinstance(options["normalize"], bool):
        raise ValueError("spectroscopy.normalize must be boolean")
    options["max_lag"] = table.get("max_lag")
    if options["max_lag"] is not None:
        lag = _integer(options["max_lag"], "max_lag", 2)
        if lag >= frames:
            raise ValueError("spectroscopy.max_lag must be smaller than saved production frames")
    from ..analysis.spectroscopy import polarization_component as _polarization_component
    component = _polarization_component(table.get("sfg_component", "xxz"))
    options["sfg_component"] = "".join("xyz"[i] for i in component)
    options["laser_wavenumber_cm1"] = table.get("laser_wavenumber_cm1")
    if options["laser_wavenumber_cm1"] is not None:
        _scalar(options["laser_wavenumber_cm1"], "laser_wavenumber_cm1")
    return options


def _make_properties(spec, system):
    if spec["provider"] == "torchscript":
        return TorchScriptPropertyModel(spec["model"], system.atomic_numbers,
                                        cell=system.cell, pbc=system.pbc,
                                        **{key: spec[key] for key in PROPERTY_FIELDS
                                           if key in spec and key not in ("provider", "model")})
    obj = import_object(spec["factory"])(**spec.get("params", {}))
    try:
        binder = getattr(obj, "bind_system", None)
        if callable(binder):
            binder(system)
        evaluator = getattr(obj, "evaluate", obj)
        if not callable(evaluator):
            raise ValueError("property factory must return a callable or evaluate provider")
        return CallablePropertyModel(obj)
    except BaseException:
        close = getattr(obj, "close", None)
        if callable(close):
            close()
        raise


def _model_identity(spec):
    path = spec.get("model")
    if path is None and plugin_module(spec.get("factory", "")).endswith(".py"):
        path = plugin_module(spec["factory"])
    return None if path is None else hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_correction_model(options):
    """Read an atomic model while binding it to the expected content digest."""
    from ..engine.qcmd import FQCMDModel, HCMDModel

    prefix, label = _CORRECTION_MODELS[options["method"]]
    path = options[f"{prefix}_model_file"]
    before = file_sha256(path)
    expected = options.get(f"{prefix}_model_sha256", before)
    if before != expected:
        raise ValueError(f"{label} model content changed while preparing spectroscopy")
    model = (HCMDModel if options["method"] == "h-cmd" else FQCMDModel).load(path)
    if file_sha256(path) != before:
        raise ValueError(f"{label} model content changed while preparing spectroscopy")
    return model


def _engines(config, system, potential, options, rng):
    shared = dict(potential=potential, masses=system.masses, beta=config["beta"],
                  nbeads=config["beads"], seed=rng)
    if options["method"] == "pa-cmd":
        shared.update(target_frequency=options["target_frequency"], friction_scale=options["friction_scale"])
        return (PACMDDynamics(dt=options["sampling_dt"], **shared),
                PACMDDynamics(dt=options["dt"], **shared))
    if options["method"] == "f-cmd":
        metadata = getattr(potential, "metadata", {})
        tag = metadata.get("centroid_pmf_beta_au")
        if tag is None or not np.isclose(_scalar(tag, "centroid_pmf_beta_au"), config["beta"], rtol=1e-10, atol=0):
            raise ValueError("f-CMD requires a provider declaring matching metadata['centroid_pmf_beta_au']")
    if options["method"] in _CORRECTION_MODELS:
        from ..engine.qcmd import FQCMDPotential, HCMDPotential, fqcmd_base_identity

        model = _load_correction_model(options)
        model.validate_system(system, config["beta"],
                              base_identity=fqcmd_base_identity(config["potential"], system))
        wrapper = HCMDPotential if options["method"] == "h-cmd" else FQCMDPotential
        shared["potential"] = wrapper(potential, model)
    samp_integrator = "cayley-bcb" if options.get("sampling_integrator") == "bcocb" else "normal-mode-bab"
    prod_integrator = "cayley-bcb" if options.get("production_integrator") == "bcocb" else "normal-mode-bab"
    if options["method"] in ("rpmd", "trpmd"):
        loop = config.get("dynamics", {})
        native_opt = loop.get("native", config.get("native", None))
        if native_opt == "auto":
            native_opt = None
        backend_opt = loop.get("loop_backend", "auto")
        wants_native = (
            backend_opt == "native"
            or native_opt is True
            or native_opt == "required"
        )
        shared["potential"] = _EndpointForceCache(shared["potential"])
        if wants_native or int(config["beads"]) > 1:
            shared.update(native=native_opt, loop_backend=backend_opt)
        else:
            shared.update(native=False, loop_backend="python")
    else:
        shared["potential"] = _EndpointForceCache(shared["potential"])
        shared.update(native=False, loop_backend="python")
    return (
        Dynamics(dt=options["sampling_dt"], integrator=samp_integrator, **shared),
        Dynamics(dt=options["dt"], integrator=prod_integrator, **shared),
    )


def prepare_spectroscopy(config, system, *, potential=None):
    """Describe the run and optionally check its property/centroid-PMF contract.

    A structural check never imports a user model. The numerical check uses
    the already-open PES owned by the caller and closes only the temporary
    property provider; it performs no propagation and writes no trajectories.
    """
    options = resolve_spectroscopy(config, system)
    result = {
        "method": options["method"],
        "spectra": options["spectra"],
        "required_properties": options["required_properties"],
        "property_provider": config["properties"]["provider"],
        "property_estimator": "bead_mean_of_property_surface",
        "production_centroid_thermostat": False,
        "replicas": options["replicas"],
        "saved_frames_per_replica": options["production_steps"] // options["sample_interval"] + 1,
        "sample_timestep_au": options["dt"] * options["sample_interval"],
    }
    if options["method"] == "pa-cmd":
        result["target_angular_frequency_au"] = options["target_frequency"]
    if options["method"] == "f-qcmd":
        result["property_estimator"] = "property_surface_at_quasicentroid_geometry"
        result["fqcmd_model_file"] = options["fqcmd_model_file"]
        result["observable_approximation"] = True
    if options["method"] == "h-cmd":
        result["property_estimator"] = "property_surface_at_hybrid_centroid_geometry"
        result["hcmd_model_file"] = options["hcmd_model_file"]
        result["observable_approximation"] = True
        result["correction_scope"] = "separable-intramolecular-IBI"
    if potential is not None:
        if options["method"] in _CORRECTION_MODELS:
            prefix, label = _CORRECTION_MODELS[options["method"]]
            options[f"{prefix}_model_sha256"] = file_sha256(options[f"{prefix}_model_file"])
        # Constructor checks also enforce the fitted-PMF temperature for f-CMD.
        _, production = _engines(config, system, potential, options, np.random.default_rng(0))
        if options["method"] in _CORRECTION_MODELS:
            from ..potentials.base import evaluate_checked

            q = system.geometry[None]
            evaluate_checked(production.potential, q)
            prefix = _CORRECTION_MODELS[options["method"]][0]
            result[f"{prefix}_model_sha256"] = options[f"{prefix}_model_sha256"]
            if options["method"] == "h-cmd":
                result["hcmd_partitions"] = production.potential.model.partitions
        properties = _make_properties(config["properties"], system)
        try:
            q = np.repeat(system.geometry[None], config["beads"], axis=0)
            checked = validate_property_result(
                properties.evaluate(q), config["beads"],
                require=options["required_properties"],
            )
            result["property_check"] = {
                "input_shape": list(q.shape),
                "output_shapes": {key: list(getattr(checked, key).shape)
                                  for key in options["required_properties"]},
                "units": {key: "e*bohr" if key == "dipole" else "atomic_polarizability"
                          for key in options["required_properties"]},
            }
        finally:
            properties.close()
        if (options["method"] in _CORRECTION_MODELS
                and file_sha256(options[f"{prefix}_model_file"]) != options[f"{prefix}_model_sha256"]):
            raise ValueError(f"{label} model content changed during numerical spectroscopy validation")
    return result


def _checkpoint(output, replica):
    return Path(output) / "checkpoints" / f"spectroscopy_{replica:04d}.npz"


def _read_checkpoint(path, config, system, options, identity):
    with load_checkpoint(path, expected_kind=KIND, require_integrity=True) as saved:
        if str(saved["fingerprint"]) != identity:
            raise ValueError("spectroscopy checkpoint physics or property-model content changed")
        raw_step = np.asarray(saved["step"])
        if raw_step.ndim:
            raise ValueError("spectroscopy checkpoint step must be a scalar")
        step = _integer(raw_step.item(), "checkpoint step", 0)
        total = options["equilibration_steps"] + options["production_steps"]
        if not 0 <= step <= total:
            raise ValueError("spectroscopy checkpoint phase clock is out of range")
        expected_time = (min(step, options["equilibration_steps"]) * options["sampling_dt"]
                         + max(0, step - options["equilibration_steps"]) * options["dt"])
        if not np.isclose(float(saved["time"]), expected_time, rtol=2e-12, atol=2e-12):
            raise ValueError("spectroscopy checkpoint time differs from phase clock")
        state = State(saved["q"], saved["p"], step, float(saved["time"]))
        if state.q.shape != (config["beads"], system.natoms, 3):
            raise ValueError("spectroscopy checkpoint geometry shape changed")
        completed = step - options["equilibration_steps"]
        expected_steps = (np.arange(completed // options["sample_interval"] + 1) * options["sample_interval"]
                          if completed >= 0 else np.empty(0, dtype=int))
        if (np.asarray(saved["sample_steps"]).dtype.kind not in "iu"
                or not np.array_equal(saved["sample_steps"], expected_steps)):
            raise ValueError("spectroscopy checkpoint has a missing or duplicated trace frame")
        traces = {}
        for key in options["required_properties"]:
            shape = (len(expected_steps), 3) if key == "dipole" else (len(expected_steps), 3, 3)
            value = np.asarray(saved[key])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("invalid saved spectroscopy property trace")
            traces[key] = [row.copy() for row in value]
        return state, json.loads(str(saved["rng"])), expected_steps.tolist(), traces


def _sample_replica(config, system, output, replica, options):
    identity_fields = {"spectroscopy_replica": replica,
                       "property_model_sha256": _model_identity(config["properties"]),
                       "source_files": referenced_files(config)}
    if options["method"] in _CORRECTION_MODELS:
        # Also cover direct Python callers whose model path was not normalized
        # by JobSpec: referenced_files intentionally hashes absolute inputs.
        key = f"{_CORRECTION_MODELS[options['method']][0]}_model_sha256"
        identity_fields[key] = options[key]
    identity = _fingerprint(config, system, identity_fields)
    path = _checkpoint(output, replica)
    rng = np.random.default_rng(np.random.SeedSequence([int(config.get("seed", 0)), 2503, replica]))
    traces = {key: [] for key in options["required_properties"]}
    sample_steps = []
    state = None
    if path.exists():
        state, rng_state, sample_steps, traces = _read_checkpoint(path, config, system, options, identity)
        rng.bit_generator.state = rng_state
    total = options["equilibration_steps"] + options["production_steps"]
    if state is not None and state.step == total:
        return {key: np.asarray(value) for key, value in traces.items()}
    potential = make_potential(config["potential"], system)
    properties = None
    try:
        properties = _make_properties(config["properties"], system)
        sampler, production = _engines(config, system, potential, options, rng)
        if state is None:
            q = np.broadcast_to(system.geometry, (config["beads"], system.natoms, 3)).copy()
            state = State(q, sampler.sample_momenta())
        # Fail property contracts before starting a potentially long trajectory.
        validate_property_result(properties.evaluate(state.q), config["beads"],
                                 require=options["required_properties"])

        def record():
            values = validate_property_result(properties.evaluate(state.q), config["beads"],
                                              require=options["required_properties"])
            sample_steps.append(state.step - options["equilibration_steps"])
            for key in traces:
                traces[key].append(getattr(values, key).mean(axis=0))

        def save():
            arrays = {key: np.asarray(value).reshape(-1, *((3,) if key == "dipole" else (3, 3)))
                      for key, value in traces.items()}
            atomic_savez(path, kind=KIND, fingerprint=identity, q=state.q, p=state.p,
                         step=state.step, time=state.time, rng=json.dumps(rng.bit_generator.state),
                         sample_steps=np.asarray(sample_steps, dtype=np.int64), **arrays)

        if state.step == options["equilibration_steps"] and not sample_steps:
            record()
        neq = options["equilibration_steps"]
        sample_interval = options["sample_interval"]
        checkpoint_steps = options["checkpoint_steps"]
        use_blocks = options["method"] != "pa-cmd"
        sampling_method = options.get("sampling_integrator", "baoab")
        production_method = options.get("production_integrator", "baoab")
        while state.step < total:
            if not use_blocks:
                if state.step < neq:
                    sampler.sample_step(
                        state, gamma_centroid=options["gamma_centroid"],
                        **({"method": options["sampling_integrator"]}
                           if "sampling_integrator" in options else {}),
                    )
                    if state.step == neq and "sampling_integrator" in options:
                        state.p[:] = production.sample_momenta()
                else:
                    production.step(state)
            elif state.step < neq:
                next_ckpt = ((state.step // checkpoint_steps) + 1) * checkpoint_steps
                count = min(neq - state.step, next_ckpt - state.step, MAX_SAMPLING_STEPS)
                propagate_sampling_block(
                    sampler, state, count, thermostat="pile-l",
                    method=sampling_method, gamma_centroid=options["gamma_centroid"],
                    observe=np.zeros(count, dtype=bool), record_energy=False,
                    check_energy=False, reuse_forces=None,
                )
                if state.step == neq and "sampling_integrator" in options:
                    state.p[:] = production.sample_momenta()
            else:
                prod_elapsed = state.step - neq
                next_sample = neq + ((prod_elapsed // sample_interval) + 1) * sample_interval
                next_ckpt = ((state.step // checkpoint_steps) + 1) * checkpoint_steps
                count = min(total - state.step, next_sample - state.step, next_ckpt - state.step, MAX_SAMPLING_STEPS)
                if options["method"] == "trpmd":
                    propagate_sampling_block(
                        production, state, count, thermostat="trpmd",
                        method=production_method, friction_scale=options["friction_scale"],
                        observe=np.zeros(count, dtype=bool), record_energy=False,
                        check_energy=False, reuse_forces=None,
                    )
                else:
                    production.propagate_block(
                        state, count,
                        observe=np.zeros(count, dtype=bool), record_energy=False,
                        check_energy=False, reuse_forces=None,
                    )
            production_step = state.step - neq
            if production_step >= 0 and production_step % sample_interval == 0:
                record()
            if state.step % checkpoint_steps == 0 or state.step == total:
                save()
        return {key: np.asarray(value) for key, value in traces.items()}
    finally:
        close_pot = getattr(potential, "close", None)
        if callable(close_pot):
            close_pot()
        close = getattr(properties, "close", None)
        if callable(close):
            close()


def _trace_physics(config, options):
    """Trajectory settings, independent of later spectral processing/model access."""
    fields = ("method", "equilibration_steps", "production_steps", "sample_interval",
              "replicas", "dt", "sampling_dt", "gamma_centroid")
    settings = {key: options[key] for key in fields}
    for key in ("sampling_integrator", "production_integrator"):
        if key in options:
            settings[key] = options[key]
    if "sampling_integrator" in options:
        settings["launch_momenta"] = "maxwell_after_equilibration"
    if options["method"] in ("pa-cmd", "trpmd"):
        settings["friction_scale"] = options["friction_scale"]
    if options["method"] == "pa-cmd":
        settings["target_frequency"] = options["target_frequency"]
    if options["method"] in _CORRECTION_MODELS:
        prefix = _CORRECTION_MODELS[options["method"]][0]
        for suffix in ("model_file", "model_sha256"):
            key = f"{prefix}_{suffix}"
            settings[key] = options[key]
        if options["method"] == "h-cmd":
            settings["hcmd_partitions"] = options["hcmd_partitions"]
    return {"spectroscopy_trajectory": settings, "beta": config["beta"],
            "beads": config["beads"], "seed": int(config.get("seed", 0))}


def _provenance_spec(spec):
    if isinstance(spec, Mapping):
        return jsonable(dict(spec))
    if hasattr(spec, "to_dict"):
        return jsonable(spec.to_dict())
    meta = getattr(spec, "metadata", None)
    if isinstance(meta, Mapping):
        return jsonable({"provider": type(spec).__name__, "metadata": dict(meta)})
    return {"provider": type(spec).__name__}


def _analyze(config, system, output, options, streams, *, trace_metadata=None):
    results = Path(output) / "results"
    results.mkdir(parents=True, exist_ok=True)
    traces = {key: np.stack([s[key] for s in streams]) for key in options["required_properties"]}
    dt = options["dt"] * options["sample_interval"]
    data_path = results / "spectroscopy-traces.npz"
    if trace_metadata is None:
        physics = _trace_physics(config, options)
        trace_metadata = {
            "estimator": "mean of per-bead property surface values",
            "method": options["method"], "axes": "replica,time,property_components",
            "physics_fingerprint": fingerprint(physics, system),
            "trajectory_provenance": {
                "settings": jsonable(physics), "system": jsonable(system.to_dict()),
                "potential": _provenance_spec(config["potential"]),
                "properties": _provenance_spec(config["properties"]),
                "source_files": referenced_files(config),
            },
        }
        if options["method"] in _CORRECTION_MODELS:
            prefix = _CORRECTION_MODELS[options["method"]][0]
            trace_metadata["estimator"] = (
                "property surface at hybrid centroid/quasi-centroid geometry"
                if options["method"] == "h-cmd" else "property surface at quasi-centroid geometry"
            )
            trace_metadata["trajectory_provenance"]["source_files"][options[f"{prefix}_model_file"]] = (
                options[f"{prefix}_model_sha256"]
            )
        atomic_savez(data_path, kind=TRACE_KIND, **traces,
                     sample_interval_au=dt, metadata=json.dumps(trace_metadata))
    # Reanalysis owns derived spectra only. In particular, an IR-only analysis
    # must not overwrite the raw file and discard its polarizability traces.
    spectra = {}
    common = dict(normalize=options["normalize"])
    if "ir" in options["spectra"]:
        spectra["ir"] = relative_ir_spectrum(traces["dipole"][:, :, None, :], dt,
                                              beta=config["beta"], window=options["window"], **common)
    if "raman" in options["spectra"]:
        spectra["raman"] = relative_raman_spectrum(traces["polarizability"][:, :, None, :, :], dt,
                                                    beta=config["beta"], window=options["window"],
                                                    laser_wavenumber_cm1=options["laser_wavenumber_cm1"], **common)
    if "sfg" in options["spectra"]:
        spectra["sfg"] = relative_sfg_spectrum(traces["dipole"][:, :, None, :],
                                                traces["polarizability"][:, :, None, :, :], dt,
                                                beta=config["beta"], component=options["sfg_component"],
                                                max_lag=options["max_lag"], window=options["sfg_window"], **common)
    files = {"traces": str(data_path), "checkpoints": [str(_checkpoint(output, r)) for r in range(len(streams))]}
    metadata = {}
    for name, result in spectra.items():
        result["dynamics_method"] = options["method"]
        if name == "ir":
            result["estimator"] = "beta*omega^2 times approximate Kubo dipole spectrum"
        arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
        scalars = {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}
        target = results / f"{name}-spectrum.npz"
        atomic_savez(target, kind=f"PyRPMD.{name}-spectrum.v1", metadata=json.dumps(scalars), **arrays)
        files[name] = str(target)
        metadata[name] = scalars
    summary = {
        "task": "spectroscopy", "status": "complete", "method": options["method"], "converged": False,
        "replicas": len(streams), "saved_frames_per_replica": len(next(iter(streams[0].values()))),
        "sample_interval_au": dt, "beta_au": config["beta"], "beads": config["beads"],
        "equilibration_steps": options["equilibration_steps"],
        "production_steps": options["production_steps"],
        "production_centroid_thermostat": False, "absolute_intensity": False,
        "property_estimator": "bead-averaged total-system properties in laboratory axes",
        "trajectory_provenance": trace_metadata["trajectory_provenance"],
        "trace_physics_fingerprint": trace_metadata["physics_fingerprint"],
        "spectra": metadata, "files": files,
        "warnings": ["Timestep, bead, trajectory length and equilibrium sampling convergence are not certified.",
                     "Spectral intensities omit electromagnetic, system-size and experimental optical prefactors."],
    }
    if options["method"] == "pa-cmd":
        summary["target_angular_frequency_au"] = options["target_frequency"]
        summary["warnings"].append("PA-CMD requires independent adiabaticity and internal-thermostat convergence checks.")
    if options["method"] == "f-cmd":
        summary["warnings"].append(
            "f-CMD properties are evaluated on the centroid: nonlinear surfaces require a validated "
            "conditional centroid-property model, or introduce an additional observable approximation."
        )
    if options["method"] == "f-qcmd":
        summary["property_estimator"] = "property surface at quasi-centroid geometry in laboratory axes"
        summary["fqcmd_model_file"] = options["fqcmd_model_file"]
        summary["fqcmd_model_sha256"] = options["fqcmd_model_sha256"]
        summary["warnings"].extend([
            "f-QCMD uses a temperature- and isotope-specific separable IBI correction; "
            "matching internal-coordinate marginals does not establish joint-distribution or spectral convergence.",
            "f-QCMD evaluates the supplied property surface at the quasi-centroid geometry; "
            "this is an additional observable approximation unless a conditional property model is supplied.",
        ])
    if options["method"] == "h-cmd":
        summary["property_estimator"] = "property surface at hybrid centroid/quasi-centroid geometry in laboratory axes"
        summary["hcmd_model_file"] = options["hcmd_model_file"]
        summary["hcmd_model_sha256"] = options["hcmd_model_sha256"]
        summary["hcmd_partitions"] = options["hcmd_partitions"]
        summary["correction_scope"] = "separable-intramolecular-IBI"
        summary["warnings"].extend([
            "h-CMD uses explicit molecular partitions with quasi-centroid and Cartesian-centroid "
            "IBI targets; the existing quadratic force-matched f-CMD model is a separate approximation.",
            "Only intramolecular corrections for nonperiodic bent triatomics are implemented; "
            "intermolecular quantum corrections and condensed-phase spectral accuracy are not established.",
            "Properties evaluated at the hybrid effective geometry introduce an observable approximation "
            "unless a validated conditional property model is supplied. Matching marginal distributions "
            "does not establish joint-distribution or spectral convergence.",
        ])
    if options["equilibration_steps"] == 0:
        summary["warnings"].append("No equilibration requested; the collapsed initial ring is not an equilibrium sample.")
    write_json(results / "summary.json", summary)
    return summary


def run_spectroscopy(config, system, output):
    """Run/resume serial independent spectroscopy replicas and save spectra."""
    options = resolve_spectroscopy(config, system)
    if options["method"] in _CORRECTION_MODELS:
        prefix, label = _CORRECTION_MODELS[options["method"]]
        options[f"{prefix}_model_sha256"] = file_sha256(options[f"{prefix}_model_file"])
        if options["method"] == "h-cmd":
            # Bind the explicit partition to traces even when all replica
            # checkpoints are complete and no potential needs constructing.
            options["hcmd_partitions"] = _load_correction_model(options).partitions
    streams = [_sample_replica(config, system, output, replica, options)
               for replica in range(options["replicas"])]
    if (options["method"] in _CORRECTION_MODELS
            and file_sha256(options[f"{prefix}_model_file"]) != options[f"{prefix}_model_sha256"]):
        raise ValueError(f"{label} model content changed during spectroscopy")
    return _analyze(config, system, output, options, streams)


def reanalyze_spectroscopy(config, system, output):
    """Reanalyze already saved averaged properties without loading PES/ML code."""
    options = resolve_spectroscopy(config, system)
    path = Path(output) / "results" / "spectroscopy-traces.npz"
    with load_checkpoint(path, require_integrity=True) as data:
        if data.envelope.get("kind") == "PyRPMD.spectroscopy-traces.v1":
            raise ValueError("legacy spectroscopy traces lack a physics identity; "
                             "regenerate them by resuming the original authenticated checkpoints")
        if data.envelope.get("kind") != TRACE_KIND:
            raise ValueError("unsupported saved spectroscopy trace kind")
        metadata = json.loads(str(data["metadata"]))
        if options["method"] in _CORRECTION_MODELS:
            # Reanalysis consumes authenticated saved observables, not a new
            # model evaluation. Preserve the sampled model's hash even when
            # its file has been removed or replaced; the path is still part
            # of the identity checked below. Run/resume always rehash it.
            prefix, label = _CORRECTION_MODELS[options["method"]]
            provenance = metadata.get("trajectory_provenance", {})
            if not isinstance(provenance, dict) or not isinstance(provenance.get("settings"), dict):
                raise ValueError(f"saved {label} traces lack valid trajectory provenance")
            settings = provenance["settings"].get("spectroscopy_trajectory", {})
            if not isinstance(settings, dict):
                raise ValueError(f"saved {label} traces lack valid trajectory settings")
            digest = settings.get(f"{prefix}_model_sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError(f"saved {label} traces lack a valid model content identity")
            options[f"{prefix}_model_sha256"] = digest
            if options["method"] == "h-cmd":
                partitions = settings.get("hcmd_partitions")
                if not isinstance(partitions, dict) or set(partitions) != {"f-qcmd", "f-cmd"}:
                    raise ValueError("saved h-CMD traces lack explicit molecular partitions")
                options["hcmd_partitions"] = partitions
        if (metadata.get("physics_fingerprint") != fingerprint(_trace_physics(config, options), system)
                or not isinstance(metadata.get("trajectory_provenance"), dict)):
            raise ValueError("saved spectroscopy trajectory physics or system identity changed")
        if float(data["sample_interval_au"]) != options["dt"] * options["sample_interval"]:
            raise ValueError("saved spectroscopy sampling interval differs from configuration")
        arrays = {key: np.asarray(data[key]) for key in options["required_properties"]}
        expected_frames = options["production_steps"] // options["sample_interval"] + 1
        for key, value in arrays.items():
            tail = (3,) if key == "dipole" else (3, 3)
            if value.shape != (options["replicas"], expected_frames, *tail) or not np.isfinite(value).all():
                raise ValueError("saved spectroscopy property shapes or values are invalid")
        streams = [{key: value[r].copy() for key, value in arrays.items()} for r in range(options["replicas"])]
    return _analyze(config, system, output, options, streams, trace_metadata=metadata)
