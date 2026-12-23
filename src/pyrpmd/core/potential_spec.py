"""Static PES provider metadata and device-request validation (Layer 0 leaf)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import re
import sys
from typing import Any

import numpy as np

_DEVICE_PATTERN = re.compile(r"(?:cpu|cuda(?::[0-9]+)?)\Z")


def normalize_device_request(device):
    """Validate and canonicalize ``cpu``, ``cuda``, or ``cuda:<index>``."""
    if isinstance(device, (bool, np.bool_)) or device is None:
        raise ValueError("JAX DLPack device must be cpu, cuda or cuda:<index>")
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(device, torch_mod.device):
        if device.type not in ("cpu", "cuda") or (
            device.type == "cpu" and device.index not in (None, 0)
        ):
            raise ValueError("JAX DLPack device must be cpu, cuda or cuda:<index>")
        text = "cpu" if device.type == "cpu" else (
            f"cuda:{torch_mod.cuda.current_device()}"
            if device.index is None and torch_mod.cuda.is_available()
            else ("cuda:0" if device.index is None else f"cuda:{device.index}")
        )
    elif isinstance(device, str):
        if not _DEVICE_PATTERN.fullmatch(device):
            raise ValueError("JAX DLPack device must be cpu, cuda or cuda:<index>")
        if device == "cuda":
            if torch_mod is not None and torch_mod.cuda.is_available():
                text = f"cuda:{torch_mod.cuda.current_device()}"
            else:
                text = "cuda:0"
        else:
            text = device
    else:
        raise ValueError("JAX DLPack device must be cpu, cuda or cuda:<index>")
    if text.startswith("cuda:") and int(text.split(":", 1)[1]) < 0:
        raise ValueError("JAX DLPack device must be cpu, cuda or cuda:<index>")
    return text


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    aliases: tuple[str, ...] = ()
    module: str = ""
    cls_name: str = ""
    supports_gpu: bool = False
    supports_pbc: bool | str = False  # False | True | "full_only" | "flag"
    supports_virial: bool = False
    supports_tensor_workflow: bool = False
    is_batched_ml: bool = False
    is_model_path_provider: bool = False
    cli_prefix: bool = True
    cli_factory: bool = False
    cli_aliases: tuple[tuple[str, str, bool], ...] = ()
    spec_fields: frozenset[str] = field(default_factory=frozenset)
    validates_spec: Callable[[dict, Any], None] | None = None
    builder: Callable[[dict, Any], Any] | None = None


BUILTIN_MODELS = frozenset(
    {"free", "harmonic", "morse_pair", "double_well", "periodic_cosine"}
)

PHYSICAL_SPEC_FIELDS = frozenset(
    "provider type name library manifest factory module function initializer initializer_params "
    "with_dimensions model weights device dtype units derivative params abi_version periodic virial "
    "trajectory_batch_safe max_batch_frames model_directory basis checkpoint kind alpha position_unit energy_unit "
    "atomic_numbers charge multiplicity max_frames_per_call allow_unvalidated batched finite_diff_step "
    "k center batch_independent".split()
)

LIFECYCLE_SPEC_FIELDS = {
    "committee": frozenset({"provider", "type", "members"}),
    "delta": frozenset({"provider", "type", "reference", "correction", "contracted_beads", "nbeads"}),
}

POTENTIAL_SPEC_FIELDS = PHYSICAL_SPEC_FIELDS.union(*LIFECYCLE_SPEC_FIELDS.values())


def potential_spec_fields(kind: str) -> frozenset[str]:
    """Return allowed input fields for a potential provider kind."""
    return LIFECYCLE_SPEC_FIELDS.get(kind, PHYSICAL_SPEC_FIELDS)


_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="builtin",
        aliases=("free", "harmonic", "morse_pair", "double_well", "periodic_cosine"),
        module="pyrpmd.potentials.builtin",
        cls_name="HarmonicPotential",
        supports_gpu=False,
        supports_pbc="flag",
        supports_virial=False,
        supports_tensor_workflow=False,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="committee",
        module="pyrpmd.potentials.lifecycle",
        cls_name="CommitteePotential",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        cli_prefix=False,
        spec_fields=LIFECYCLE_SPEC_FIELDS["committee"],
    ),
    ProviderSpec(
        name="delta",
        module="pyrpmd.potentials.lifecycle",
        cls_name="DeltaLearningPotential",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        cli_prefix=False,
        spec_fields=LIFECYCLE_SPEC_FIELDS["delta"],
    ),
    ProviderSpec(
        name="cabi",
        aliases=("native",),
        module="pyrpmd.potentials.cabi",
        cls_name="CABIPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        cli_aliases=(("native", "cabi", False),),
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="native_periodic",
        module="pyrpmd.potentials.native",
        cls_name="NativePeriodicPES",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        cli_prefix=False,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="python",
        module="pyrpmd.potentials.python",
        cls_name="PythonPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        cli_aliases=(("python-factory", "python", True),),
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="diabatic_python",
        module="pyrpmd.potentials.diabatic",
        cls_name="DiabaticPythonPotential",
        supports_gpu=False,
        supports_pbc=False,
        supports_virial=False,
        cli_prefix=False,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="torch",
        module="pyrpmd.potentials.optional",
        cls_name="TorchPotential",
        supports_gpu=True,
        supports_pbc="flag",
        supports_virial=True,
        supports_tensor_workflow=True,
        cli_aliases=(("torch-factory", "torch", True),),
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="jax-dlpack",
        module="pyrpmd.potentials.jax_dlpack",
        cls_name="JAXDLPackPotential",
        supports_gpu=True,
        supports_pbc="flag",
        supports_virial=True,
        supports_tensor_workflow=True,
        cli_aliases=(("jax-dlpack-factory", "jax-dlpack", True),),
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="jaxpip",
        module="pyrpmd.potentials.jaxpip",
        cls_name="JaxPIPPotential",
        supports_gpu=True,
        supports_pbc=False,
        supports_virial=False,
        supports_tensor_workflow=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="mace",
        module="pyrpmd.potentials.adapters",
        cls_name="ModelASEPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="mace-batched",
        module="pyrpmd.potentials._batched_mace",
        cls_name="MACEBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="nequip",
        module="pyrpmd.potentials.adapters",
        cls_name="ModelASEPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="nequip-batched",
        module="pyrpmd.potentials._batched_nequip",
        cls_name="NequIPBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="allegro-batched",
        module="pyrpmd.potentials._batched_nequip",
        cls_name="NequIPBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="deepmd",
        module="pyrpmd.potentials.adapters",
        cls_name="DeePMDPotential",
        supports_gpu=True,
        supports_pbc="full_only",
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="deepmd-batched",
        module="pyrpmd.potentials._batched_deepmd",
        cls_name="DeepMDBatchedPotential",
        supports_gpu=True,
        supports_pbc="full_only",
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="fairchem",
        module="pyrpmd.potentials.adapters",
        cls_name="ModelASEPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="fairchem-batched",
        module="pyrpmd.potentials._batched_fairchem",
        cls_name="FairchemBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="metatomic",
        module="pyrpmd.potentials._batched_metatomic",
        cls_name="MetatomicBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="metatomic-batched",
        module="pyrpmd.potentials._batched_metatomic",
        cls_name="MetatomicBatchedPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        supports_tensor_workflow=True,
        is_batched_ml=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="openmm",
        module="pyrpmd.potentials.openmm",
        cls_name="OpenMMPotential",
        supports_gpu=True,
        supports_pbc="full_only",
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="lammps",
        module="pyrpmd.potentials.lammps",
        cls_name="LAMMPSPotential",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        is_model_path_provider=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="ase",
        module="pyrpmd.potentials.optional",
        cls_name="ASEPotential",
        supports_gpu=True,
        supports_pbc=True,
        supports_virial=True,
        cli_factory=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="ipi",
        aliases=("socket",),
        module="pyrpmd.potentials.socket",
        cls_name="IPIPotential",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="tblite",
        aliases=("xtb",),
        module="pyrpmd.potentials.adapters",
        cls_name="TBLitePotential",
        supports_gpu=False,
        supports_pbc=True,
        supports_virial=True,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="pyscf",
        module="pyrpmd.potentials.adapters",
        cls_name="PySCFPotential",
        supports_gpu=False,
        supports_pbc=False,
        supports_virial=False,
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
    ProviderSpec(
        name="rpmdrate",
        aliases=("f2py",),
        module="pyrpmd.potentials.python",
        cls_name="RPMDratePotential",
        supports_gpu=False,
        supports_pbc=False,
        supports_virial=False,
        cli_aliases=(("f2py", "f2py", False),),
        spec_fields=PHYSICAL_SPEC_FIELDS,
    ),
)

PROVIDERS: dict[str, ProviderSpec] = {spec.name: spec for spec in _SPECS}
_BY_ALIAS: dict[str, ProviderSpec] = {}
for _spec in _SPECS:
    _BY_ALIAS[_spec.name] = _spec
    for _alias in _spec.aliases:
        _BY_ALIAS[_alias] = _spec


def get_provider_spec(kind: str | None) -> ProviderSpec | None:
    """Resolve a provider name or alias to its ProviderSpec, or None if unknown."""
    if not isinstance(kind, str):
        return None
    return _BY_ALIAS.get(kind)


def require_provider_spec(kind: str) -> ProviderSpec:
    """Resolve a provider name or alias, raising ValueError if unknown."""
    spec = get_provider_spec(kind)
    if spec is None:
        raise ValueError(f"unknown PES provider {kind!r}")
    return spec


def all_provider_specs() -> tuple[ProviderSpec, ...]:
    """Return all registered ProviderSpec definitions."""
    return _SPECS


def gpu_supported_providers() -> frozenset[str]:
    """Return all provider names and aliases supporting GPU execution."""
    names: set[str] = set()
    for spec in _SPECS:
        if spec.supports_gpu:
            names.add(spec.name)
            names.update(spec.aliases)
    return frozenset(names)


def tensor_workflow_providers() -> tuple[str, ...]:
    """Return provider names and aliases supporting the tensor workflow bridge."""
    names: list[str] = []
    for spec in _SPECS:
        if spec.supports_tensor_workflow:
            names.append(spec.name)
            names.extend(spec.aliases)
    return tuple(names)


def batched_ml_providers() -> frozenset[str]:
    """Return all batched ML provider names."""
    return frozenset(spec.name for spec in _SPECS if spec.is_batched_ml)


def model_path_providers() -> frozenset[str]:
    """Return all provider names whose CLI positional target is a model path."""
    return frozenset(spec.name for spec in _SPECS if spec.is_model_path_provider)


def cli_pes_prefixes() -> dict[str, tuple[str, bool]]:
    """Return CLI ``prefix:target`` mapping ``prefix -> (provider, is_factory)``."""
    prefixes: dict[str, tuple[str, bool]] = {}
    for spec in _SPECS:
        if spec.cli_prefix:
            prefixes[spec.name] = (spec.name, spec.cli_factory)
        for cli_name, target_provider, is_factory in spec.cli_aliases:
            prefixes[cli_name] = (target_provider, is_factory)
    return prefixes


