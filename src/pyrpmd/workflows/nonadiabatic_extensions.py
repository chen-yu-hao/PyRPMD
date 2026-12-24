"""Restartable ensembles for explicitly selected spin and hopping methods.

MASH active populations and amplitude/W-spin density estimators have separate
schemas.  Every checkpoint owns a complete trajectory, its electronic gauge,
all three random streams, and the observations committed with that state.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.checkpoint import CheckpointError, atomic_savez, load_checkpoint
from ..core.io import fingerprint
from ..engine.propagation import scientific_config
from ..nonadiabatic.advanced_surface_hopping import RPSHBAState, RPSHDMState
from ..nonadiabatic.nonadiabatic import validate_diabatic_result
from ..nonadiabatic.rp_mash import RPMASHState
from ..nonadiabatic.rp_mash_ba import RPMASHBAState
from ..nonadiabatic.spin_mapping import SMNRPMDState, W_RADIUS
from ..nonadiabatic.surface_hopping import RPSHState
from ._nonadiabatic_runner import (
    ROLES,
    NonadiabaticEnsembleRunner,
    decode_rng_states,
    ensemble_sem,
    expected_observation_steps,
    require_typed_array,
    streams_for_trajectory as _streams,
    validate_clock,
    write_populations_csv,
)

_KIND = "PyRPMD.extended_nonadiabatic_trajectory.v1"
_RESULT_KIND = "PyRPMD.extended_nonadiabatic_ensemble.v1"
_MASH_METHODS = frozenset(("rp-mash", "rp-mash-ba"))
_CLASSES = {
    "sm-nrpmd": SMNRPMDState,
    "rp-mash": RPMASHState,
    "rp-mash-ba": RPMASHBAState,
    "rpsh-ca": RPSHState,
    "rpsh-ba": RPSHBAState,
    "rpsh-dm": RPSHDMState,
    "soc-rpsh": RPSHState,
}
_ROLES = ROLES


def _history_names(method):
    result = ["steps", "population", "energy", "norm", "centroid_q", "centroid_p"]
    if method not in _MASH_METHODS:
        result.append("density")
    if method != "sm-nrpmd":
        result.append("active")
    if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
        result.append("amplitude")
    return tuple(result)


def _state_names(method):
    if method == "sm-nrpmd":
        return ("spin",)
    if method in _MASH_METHODS:
        return ("spin", "active_surface", "sampling")
    if method == "rpsh-ba":
        return ("coefficients", "active_surface", "basis_vectors")
    return ("coefficients", "active_surface")


def _execution_metadata(config):
    options = config["dynamics"]
    return {
        "electronic_backend": options.get("electronic_backend", "numpy"),
        "electronic_device": options.get("electronic_device", "cpu"),
    }


def _estimator_metadata(method):
    mash = method in _MASH_METHODS
    basis = "common_bead_adiabatic" if method == "rp-mash-ba" else "centroid_adiabatic"
    result = {
        "population_basis": basis if mash else "fixed_diabatic",
        "population_estimator": (
            "active_surface_indicator"
            if mash
            else "signed_w_spin" if method == "sm-nrpmd" else "amplitude_density"
        ),
        "density_basis": None if mash else "fixed_diabatic",
        "coherence_available": not mash,
    }
    if method != "sm-nrpmd":
        result["active_surface_basis"] = (
            "common_bead_adiabatic" if method in ("rpsh-ba", "rp-mash-ba") else "centroid_adiabatic"
        )
    if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
        result["amplitude_population_basis"] = (
            "common_bead_adiabatic" if method == "rpsh-ba" else "centroid_adiabatic"
        )
    if mash:
        result["electronic_initial_sampling"] = "adiabatic_hemisphere_importance_abs_Sz"
    return result


class ExtendedNonadiabaticRunner(NonadiabaticEnsembleRunner):
    kind = _KIND
    result_kind = _RESULT_KIND
    label = "extended nonadiabatic"
    uses_three_rngs = True

    def make_driver(self, config, system, rng, potential=None):
        from ..nonadiabatic.nonadiabatic_registry import make_dynamics

        driver = make_dynamics(config, system, rng)
        if config["method"] not in _CLASSES:
            raise ValueError("unsupported extended nonadiabatic method")
        if config["method"] != "sm-nrpmd" and driver.rng is not rng:
            driver.potential.close()
            raise ValueError("dynamics factory must preserve the supplied trajectory RNG object")
        return driver

    def initialize_state(self, config, system, dynamics, streams):
        from ..nonadiabatic.nonadiabatic_registry import initialize_state

        return initialize_state(config, system, dynamics, streams[0], streams[1])

    def history_names(self, method):
        return _history_names(method)

    def state_names(self, method):
        return _state_names(method)

    def extra_checkpoint_metadata(self, config, state):
        return {"state_class": type(state).__name__, **_execution_metadata(config)}

    def serialize_state_arrays(self, state, method):
        arrays = {}
        for key in _state_names(method):
            value = getattr(state, key)
            arrays[key] = (
                np.asarray(value, dtype=np.int64) if key == "active_surface" else np.asarray(value)
            )
        return arrays

    def observe(self, dynamics, state, method=None):
        dynamics._check(state)
        if isinstance(state, SMNRPMDState):
            norm = np.sum(state.spin**2, axis=-1)
        elif isinstance(state, (RPMASHState, RPMASHBAState)):
            if state.sampling != "population":
                raise ValueError("MASH ensemble workflow requires population importance sampling")
            norm = np.array([state.spin @ state.spin])
        else:
            norm = np.atleast_1d(np.sum(np.abs(state.coefficients) ** 2, axis=-1))
        record = {
            "energy": np.float64(dynamics.energy(state)),
            "norm": np.asarray(norm, dtype=np.float64),
            "centroid_q": state.q.mean(axis=0),
            "centroid_p": state.p.mean(axis=0),
        }
        if method in _MASH_METHODS:
            record["population"] = np.asarray(dynamics.populations(state), dtype=np.float64)
        else:
            rho = np.asarray(dynamics.density_matrix(state), dtype=np.complex128)
            record.update(density=rho, population=rho.diagonal().real.copy())
        if method != "sm-nrpmd":
            record["active"] = np.int64(state.active_surface)
        if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
            record["amplitude"] = np.asarray(dynamics.populations(state), dtype=np.float64)
        if not all(np.isfinite(value).all() for value in record.values()):
            raise FloatingPointError("nonfinite extended nonadiabatic observation")
        return record

    def _validate_metadata(self, data, config, identity, index):
        method = config["method"]
        raw = data["metadata"]
        if raw.shape != () or raw.dtype.kind != "U":
            raise CheckpointError("invalid checkpoint metadata dtype")
        try:
            metadata = json.loads(str(raw.item()))
        except (TypeError, ValueError) as error:
            raise CheckpointError("invalid checkpoint metadata JSON") from error
        expected_keys = {
            "format", "physics_fingerprint", "trajectory", "method", "state_class",
            "rngs", "electronic_backend", "electronic_device",
        }
        if (
            not isinstance(metadata, dict)
            or set(metadata) != expected_keys
            or metadata["format"] != _KIND
            or metadata["physics_fingerprint"] != identity
            or type(metadata["trajectory"]) is not int
            or metadata["trajectory"] != index
            or metadata["method"] != method
            or metadata["state_class"] != _CLASSES[method].__name__
        ):
            raise CheckpointError("extended nonadiabatic checkpoint identity mismatch")
        if (
            metadata["electronic_backend"] not in ("numpy", "native", "torch")
            or not isinstance(metadata["electronic_device"], str)
            or not metadata["electronic_device"]
        ):
            raise CheckpointError("invalid checkpoint electronic execution metadata")
        return metadata

    def _reconstruct_state(self, data, config, step, time, dynamics):
        method = config["method"]
        beads, atoms, states = config["beads"], len(dynamics.masses), dynamics.nstates
        shape = (beads, atoms, 3)
        for key in ("q", "p"):
            require_typed_array(data[key], shape, "float64", key)
        if method in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
            require_typed_array(data["spin"], (beads, 3) if method == "sm-nrpmd" else (3,), "float64", "spin")
        else:
            require_typed_array(
                data["coefficients"], (beads, states) if method == "rpsh-dm" else (states,), "complex128", "coefficients"
            )
        if method != "sm-nrpmd":
            require_typed_array(data["active_surface"], (), "int64", "active_surface")
            if not 0 <= int(data["active_surface"]) < states:
                raise CheckpointError("checkpoint active surface is out of range")
        if method == "rpsh-ba":
            require_typed_array(data["basis_vectors"], (beads, states, states), "complex128", "basis_vectors")
        if method in _MASH_METHODS and (
            data["sampling"].shape != () or data["sampling"].dtype.kind != "U"
            or str(data["sampling"].item()) != "population"
        ):
            raise CheckpointError("checkpoint MASH sampling must be population")
        common = (data["q"], data["p"], step, time)
        try:
            if method == "sm-nrpmd":
                state = SMNRPMDState(*common, data["spin"])
            elif method in _MASH_METHODS:
                state = _CLASSES[method](*common, data["spin"], int(data["active_surface"]), str(data["sampling"].item()))
            elif method == "rpsh-ba":
                state = RPSHBAState(*common, data["coefficients"], int(data["active_surface"]), data["basis_vectors"])
            else:
                state = _CLASSES[method](*common, data["coefficients"], int(data["active_surface"]))
            dynamics._check(state)
            if method == "rpsh-ba":
                result = validate_diabatic_result(dynamics.potential.evaluate(state.q), shape, states)
                frame = state.basis_vectors
                transformed = frame.conj().swapaxes(-1, -2) @ result.matrix @ frame
                expected = np.linalg.eigvalsh(result.matrix)[..., :, None] * np.eye(states)
                if not np.allclose(transformed, expected, rtol=2e-11, atol=1e-8):
                    raise ValueError("BA transported basis does not diagonalize the current matrix")
        except Exception as error:
            raise CheckpointError("invalid extended nonadiabatic checkpoint state") from error
        return state

    def _validate_history(self, data, config, dynamics, state, expected_steps):
        method = config["method"]
        beads, atoms, states = config["beads"], len(dynamics.masses), dynamics.nstates
        frames = len(expected_steps)
        norm_count = beads if method in ("sm-nrpmd", "rpsh-dm") else 1
        shapes = {
            "steps": (frames,), "population": (frames, states), "energy": (frames,),
            "norm": (frames, norm_count), "centroid_q": (frames, atoms, 3), "centroid_p": (frames, atoms, 3),
        }
        if method not in _MASH_METHODS:
            shapes["density"] = (frames, states, states)
        if method != "sm-nrpmd":
            shapes["active"] = (frames,)
        if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
            shapes["amplitude"] = (frames, states)
        history = {}
        for key, expected_shape in shapes.items():
            value = data["history_" + key]
            dtype = "int64" if key in ("steps", "active") else "complex128" if key == "density" else "float64"
            require_typed_array(value, expected_shape, dtype, "history_" + key)
            history[key] = [row.copy() for row in value]
        if not np.array_equal(data["history_steps"], expected_steps):
            raise CheckpointError("checkpoint observation schedule mismatch")
        if not np.allclose(data["history_norm"], 1.0, rtol=0.0, atol=1e-8):
            raise CheckpointError("checkpoint electronic norm history is invalid")
        population = data["history_population"]
        if not np.allclose(population.sum(axis=-1), 1.0, rtol=0.0, atol=1e-8):
            raise CheckpointError("checkpoint population must sum to one")
        if method not in _MASH_METHODS:
            rho = data["history_density"]
            if (
                not np.allclose(rho, rho.conj().swapaxes(-1, -2), rtol=0.0, atol=1e-8)
                or not np.allclose(np.trace(rho, axis1=-2, axis2=-1), 1.0, rtol=0.0, atol=1e-8)
            ):
                raise CheckpointError("checkpoint density must be Hermitian with unit trace")
            if not np.allclose(population, rho.diagonal(axis1=-2, axis2=-1).real, rtol=0.0, atol=1e-8):
                raise CheckpointError("checkpoint population/density mismatch")
            eigenvalues = np.linalg.eigvalsh(rho)
            lower = 0.5 - W_RADIUS if method == "sm-nrpmd" else 0.0
            upper = 0.5 + W_RADIUS if method == "sm-nrpmd" else 1.0
            if np.any(eigenvalues < lower - 1e-8) or np.any(eigenvalues > upper + 1e-8):
                raise CheckpointError("checkpoint density eigenvalues violate the method's estimator bounds")
            if method in ("rpsh-ca", "soc-rpsh") and not np.allclose(rho @ rho, rho, rtol=0.0, atol=1e-8):
                raise CheckpointError("checkpoint CA density must be a pure amplitude density")
        if method != "sm-nrpmd":
            active = data["history_active"]
            if np.any(active < 0) or np.any(active >= states):
                raise CheckpointError("checkpoint active surface history is out of range")
            if method in _MASH_METHODS:
                if not np.array_equal(population, np.eye(states)[active]):
                    raise CheckpointError("checkpoint MASH population must equal active-surface indicators")
            else:
                amplitude = data["history_amplitude"]
                if (
                    np.any(amplitude < -1e-8)
                    or np.any(amplitude > 1.0 + 1e-8)
                    or not np.allclose(amplitude.sum(axis=-1), 1.0, rtol=0.0, atol=1e-8)
                ):
                    raise CheckpointError("checkpoint adiabatic amplitude population is invalid")
        if int(expected_steps[-1]) == state.step:
            try:
                observed = self.observe(dynamics, state, method)
            except Exception as error:
                raise CheckpointError("checkpoint final observation cannot be re-evaluated") from error
            for key, value in observed.items():
                previous = data["history_" + key][-1]
                equal = (
                    np.array_equal(value, previous)
                    if key == "active"
                    else np.allclose(value, previous, rtol=2e-11, atol=1e-8)
                )
                if not equal:
                    raise CheckpointError(f"checkpoint state/final observation mismatch for {key}")
        return history

    def load_checkpoint(self, path, config, identity, index, dynamics, streams):
        method = config["method"]
        with load_checkpoint(path, expected_kind=_KIND, require_integrity=True) as saved:
            data = {key: saved[key] for key in saved.files}
        inventory = (
            {"metadata", "q", "p", "step", "time"}
            | set(_state_names(method))
            | {"history_" + name for name in _history_names(method)}
        )
        if set(data) != inventory:
            raise CheckpointError("extended nonadiabatic checkpoint payload inventory mismatch")
        metadata = self._validate_metadata(data, config, identity, index)
        step, time = validate_clock(data, config, "extended nonadiabatic")
        state = self._reconstruct_state(data, config, step, time, dynamics)
        expected_steps = expected_observation_steps(
            step, config["ensemble"]["steps"], config["ensemble"]["sample_stride"]
        )
        history = self._validate_history(data, config, dynamics, state, expected_steps)
        restored = decode_rng_states(metadata["rngs"])
        for rng, value in zip(streams, restored, strict=False):
            rng.bit_generator.state = value
        return state, history

    def write_results(self, directory, config, identity, histories):
        method = config["method"]
        stack = lambda key: np.asarray([value[key] for value in histories])
        steps = np.asarray(histories[0]["steps"], dtype=np.int64)
        population, energy, norm = stack("population"), stack("energy"), stack("norm")
        statistics = _estimator_metadata(method)
        reason = "fewer_than_two_trajectories" if len(histories) < 2 else None
        metadata = {
            "format": _RESULT_KIND, "method": method, "physics_fingerprint": identity,
            "independent_trajectories": True, "statistics_axis": "trajectory",
            "time_unit": "atomic", "energy_unit": "hartree", "sem_unavailable_reason": reason,
            **statistics, **_execution_metadata(config),
        }
        arrays = {
            "metadata": np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
            "time": steps * config["dt_au"], "steps": steps, "populations": population,
            "population_mean": population.mean(axis=0), "energy": energy, "energy_drift": energy - energy[:, :1],
            "electronic_norm": norm, "norm_drift": norm - norm[:, :1],
            "centroid_q": stack("centroid_q"), "centroid_p": stack("centroid_p"),
        }
        population_sem = ensemble_sem(population)
        if population_sem is not None:
            arrays["population_sem"] = population_sem
        if method not in _MASH_METHODS:
            density = stack("density")
            arrays.update(diabatic_density=density, density_mean=density.mean(axis=0))
            if len(histories) > 1:
                arrays.update(density_sem_real=ensemble_sem(density.real), density_sem_imag=ensemble_sem(density.imag))
        if method != "sm-nrpmd":
            active = stack("active").astype(np.int64)
            indicators = np.eye(population.shape[-1])[active]
            arrays.update(
                active_surfaces=active,
                active_surface_counts=np.sum(indicators, axis=0).astype(np.int64),
                active_surface_fractions=np.mean(indicators, axis=0),
            )
            if len(histories) > 1:
                arrays["active_surface_sem"] = ensemble_sem(indicators)
        if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
            amplitude = stack("amplitude")
            arrays.update(
                adiabatic_amplitude_populations=amplitude,
                adiabatic_amplitude_population_mean=amplitude.mean(axis=0),
            )
            if len(histories) > 1:
                arrays["adiabatic_amplitude_population_sem"] = ensemble_sem(amplitude)
        atomic_savez(directory / "results" / "nonadiabatic.npz", kind=_RESULT_KIND, **arrays)
        fields = [("population", arrays["population_mean"])]
        if population_sem is not None:
            fields.append(("population_sem", population_sem))
        if method != "sm-nrpmd":
            fields.append(("active_surface_fraction", arrays["active_surface_fractions"]))
        if method not in ("sm-nrpmd", "rp-mash", "rp-mash-ba"):
            fields.append(("adiabatic_amplitude_population", arrays["adiabatic_amplitude_population_mean"]))
        write_populations_csv(directory / "results" / "populations.csv", arrays["time"], fields, population.shape[-1])
        return arrays, metadata

    def prepare(self, config, system, *, numerical=False):
        streams = _streams(config, 0)
        dynamics = self.make_driver(config, system, streams[2])
        try:
            state = self.initialize_state(config, system, dynamics, streams)
            record = self.observe(dynamics, state, config["method"])
            result = {
                "method": config["method"], "nstates": dynamics.nstates, "model": config["model"],
                "initialization": config["initial"]["kind"], "state_shape": list(state.q.shape),
                "electronic_state_class": type(state).__name__, "integrator": dynamics.integrator_name,
                "initial_energy_hartree": float(record["energy"]),
                **_estimator_metadata(config["method"]), **_execution_metadata(config),
            }
            if numerical:
                from ..potentials.diabatic import check_diabatic_potential

                result["matrix_gradient_check"] = check_diabatic_potential(
                    dynamics.potential, state.q, dynamics.nstates
                )
            return result
        finally:
            dynamics.potential.close()

    def analyze(self, config, system, directory):
        from . import validate_bond_constraint_workflow

        validate_bond_constraint_workflow(system, "nonadiabatic")
        directory = Path(directory)
        identity = fingerprint(scientific_config(config), system)
        histories = self.collect_histories(config, system, directory, identity)
        arrays, metadata = self.write_results(directory, config, identity, histories)
        model = config["model"].get("model", config["model"].get("name", config["model"].get("schema")))
        return {
            "task": "nonadiabatic", "method": config["method"], "model": model,
            "trajectories": len(histories), "steps": config["ensemble"]["steps"], "frames": len(arrays["steps"]),
            **_estimator_metadata(config["method"]), "estimator": metadata["population_estimator"],
            **_execution_metadata(config),
            "final_populations": arrays["population_mean"][-1].tolist(),
            "final_population_sem": None if "population_sem" not in arrays else arrays["population_sem"][-1].tolist(),
            "sem_unavailable_reason": metadata["sem_unavailable_reason"],
            "uncertainty": "pointwise SEM across independent trajectories; excludes systematic method and discretization errors",
            "max_abs_energy_drift_at_saved_frames_hartree": float(np.max(np.abs(arrays["energy_drift"]))),
            "max_electronic_norm_drift_at_saved_frames": float(np.max(np.abs(arrays["norm_drift"]))),
            "final_active_surface_fractions": (
                None if "active_surface_fractions" not in arrays else arrays["active_surface_fractions"][-1].tolist()
            ),
            "completed": True, "initialization": config["initial"], "physics_fingerprint": identity,
            "arrays": str(directory / "results" / "nonadiabatic.npz"),
            "time_series": str(directory / "results" / "populations.csv"),
        }


_RUNNER = ExtendedNonadiabaticRunner()


def _driver(config, system, rng):
    return _RUNNER.make_driver(config, system, rng)


def _initialize(config, system, dynamics, streams):
    return _RUNNER.initialize_state(config, system, dynamics, streams)


def _observe(dynamics, state, method):
    return _RUNNER.observe(dynamics, state, method)


def _append(history, dynamics, state, method):
    _RUNNER.append_observation(history, dynamics, state, method)


def _save(path, config, identity, index, state, streams, history, *, sync_file=True, sync_dir=True):
    _RUNNER.save_checkpoint(
        path, config, identity, index, state, streams, history, sync_file=sync_file, sync_dir=sync_dir
    )


def _typed(value, shape, dtype, label):
    require_typed_array(value, shape, dtype, label)


def _load(path, config, identity, index, dynamics, streams):
    return _RUNNER.load_checkpoint(path, config, identity, index, dynamics, streams)


def _trajectory(task):
    return _RUNNER.run_trajectory(task)


def _sem(values):
    return ensemble_sem(values)


def _write_results(directory, config, identity, histories):
    return _RUNNER.write_results(directory, config, identity, histories)


def prepare_extended_nonadiabatic(config, system, numerical=False):
    return _RUNNER.prepare(config, system, numerical=numerical)


def run_extended_nonadiabatic(config, system, directory):
    return _RUNNER.run(config, system, directory)


def analyze_extended_nonadiabatic(config, system, directory):
    return _RUNNER.analyze(config, system, directory)
