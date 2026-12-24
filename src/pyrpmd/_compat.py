"""Backward-compatibility import aliases for pre-reorganization module paths."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_ALIASES: dict[str, str] = {
    'pyrpmd._archive_paths': 'pyrpmd.core._archive_paths',
    'pyrpmd._gle_fitting': 'pyrpmd.engine._gle_fitting',
    'pyrpmd._matrix_path': 'pyrpmd.sampling._matrix_path',
    'pyrpmd._opes_serial': 'pyrpmd.sampling._opes_serial',
    'pyrpmd._qcmd_geometry': 'pyrpmd.engine._qcmd_geometry',
    'pyrpmd._qcmd_sampling': 'pyrpmd.engine._qcmd_sampling',
    'pyrpmd.abf': 'pyrpmd.sampling.abf',
    'pyrpmd.active_learning': 'pyrpmd.sampling.active_learning',
    'pyrpmd.active_learning_mace': 'pyrpmd.sampling.active_learning_mace',
    'pyrpmd.adaptive_nrpmd': 'pyrpmd.nonadiabatic.adaptive_nrpmd',
    'pyrpmd.adaptive_string': 'pyrpmd.sampling.adaptive_string',
    'pyrpmd.adiabatic': 'pyrpmd.nonadiabatic.adiabatic',
    'pyrpmd.advanced_cv': 'pyrpmd.cv.advanced_cv',
    'pyrpmd.advanced_surface_hopping': 'pyrpmd.nonadiabatic.advanced_surface_hopping',
    'pyrpmd.analysis.subspace_execution': 'pyrpmd.workflows.subspace.execution',
    'pyrpmd.analysis.subspace_pipeline': 'pyrpmd.workflows.subspace.pipeline',
    'pyrpmd.auxiliary': 'pyrpmd.engine.auxiliary',
    'pyrpmd.barostat': 'pyrpmd.engine.barostat',
    'pyrpmd.batched': 'pyrpmd.engine.batched',
    'pyrpmd.batched_nonadiabatic': 'pyrpmd.nonadiabatic.batched_nonadiabatic',
    'pyrpmd.bias': 'pyrpmd.cv.bias',
    'pyrpmd.biased_kinetics': 'pyrpmd.sampling.biased_kinetics',
    'pyrpmd.block_propagation': 'pyrpmd.engine.block_propagation',
    'pyrpmd.bond_constraints': 'pyrpmd.engine.bond_constraints',
    'pyrpmd.checkpoint': 'pyrpmd.core.checkpoint',
    'pyrpmd.cli': 'pyrpmd.app.cli',
    'pyrpmd.cmd': 'pyrpmd.engine.cmd',
    'pyrpmd.committor': 'pyrpmd.sampling.committor',
    'pyrpmd.constants': 'pyrpmd.core.constants',
    'pyrpmd.covalent': 'pyrpmd.core.covalent',
    'pyrpmd.cv_periodic': 'pyrpmd.cv.cv_periodic',
    'pyrpmd.dynamics': 'pyrpmd.engine.dynamics',
    'pyrpmd.electronic_backends': 'pyrpmd.nonadiabatic.electronic_backends',
    'pyrpmd.electronic_friction': 'pyrpmd.engine.electronic_friction',
    'pyrpmd.electronic_partition': 'pyrpmd.nonadiabatic.electronic_partition',
    'pyrpmd.exchange_barostat': 'pyrpmd.engine.exchange_barostat',
    'pyrpmd.exchange_winding': 'pyrpmd.engine.exchange_winding',
    'pyrpmd.ffs': 'pyrpmd.sampling.ffs',
    'pyrpmd.finite_temperature_string': 'pyrpmd.sampling.finite_temperature_string',
    'pyrpmd.friction_block': 'pyrpmd.engine.friction_block',
    'pyrpmd.geometry': 'pyrpmd.core.geometry',
    'pyrpmd.gle_parameters': 'pyrpmd.engine.gle_parameters',
    'pyrpmd.golden_rule': 'pyrpmd.nonadiabatic.golden_rule',
    'pyrpmd.golden_rule_adapters': 'pyrpmd.nonadiabatic.golden_rule_adapters',
    'pyrpmd.golden_rule_partition': 'pyrpmd.nonadiabatic.golden_rule_partition',
    'pyrpmd.iesh': 'pyrpmd.nonadiabatic.iesh',
    'pyrpmd.infinite_retis': 'pyrpmd.sampling.infinite_retis',
    'pyrpmd.initial_states': 'pyrpmd.engine.initial_states',
    'pyrpmd.input': 'pyrpmd.config.input',
    'pyrpmd.input_auto_rate': 'pyrpmd.config.input_auto_rate',
    'pyrpmd.input_diagnostics': 'pyrpmd.config.input_diagnostics',
    'pyrpmd.input_fes': 'pyrpmd.config.input_fes',
    'pyrpmd.input_options': 'pyrpmd.config.input_options',
    'pyrpmd.input_paths': 'pyrpmd.config.input_paths',
    'pyrpmd.input_rate_pmf': 'pyrpmd.config.input_rate_pmf',
    'pyrpmd.input_reaction': 'pyrpmd.config.input_reaction',
    'pyrpmd.input_runtime': 'pyrpmd.config.input_runtime',
    'pyrpmd.input_schema': 'pyrpmd.config.input_schema',
    'pyrpmd.input_stages': 'pyrpmd.config.input_stages',
    'pyrpmd.input_subspace': 'pyrpmd.config.input_subspace',
    'pyrpmd.input_system': 'pyrpmd.config.input_system',
    'pyrpmd.input_tasks': 'pyrpmd.config.input_tasks',
    'pyrpmd.instanton': 'pyrpmd.engine.instanton',
    'pyrpmd.io': 'pyrpmd.core.io',
    'pyrpmd.isomorphic': 'pyrpmd.nonadiabatic.isomorphic',
    'pyrpmd.kc_rpmd': 'pyrpmd.nonadiabatic.kc_rpmd',
    'pyrpmd.low_temperature': 'pyrpmd.engine.low_temperature',
    'pyrpmd.mash': 'pyrpmd.nonadiabatic.mash',
    'pyrpmd.momentum_refresh': 'pyrpmd.engine.momentum_refresh',
    'pyrpmd.multitime': 'pyrpmd.engine.multitime',
    'pyrpmd.mv_rpmd': 'pyrpmd.nonadiabatic.mv_rpmd',
    'pyrpmd.native_ensemble': 'pyrpmd.engine.native_ensemble',
    'pyrpmd.nonadiabatic_ensemble': 'pyrpmd.nonadiabatic.nonadiabatic_ensemble',
    'pyrpmd.nonadiabatic_input': 'pyrpmd.config.nonadiabatic_input',
    'pyrpmd.nonadiabatic_registry': 'pyrpmd.nonadiabatic.nonadiabatic_registry',
    'pyrpmd.nonadiabatic_sampling': 'pyrpmd.nonadiabatic.nonadiabatic_sampling',
    'pyrpmd.nrpmd_auxiliary': 'pyrpmd.nonadiabatic.nrpmd_auxiliary',
    'pyrpmd.opes': 'pyrpmd.sampling.opes',
    'pyrpmd.path_integral': 'pyrpmd.engine.path_integral',
    'pyrpmd.path_sampling_input': 'pyrpmd.config.path_sampling_input',
    'pyrpmd.pcet': 'pyrpmd.nonadiabatic.pcet',
    'pyrpmd.pcet_input': 'pyrpmd.config.pcet_input',
    'pyrpmd.pimd_checkpoint': 'pyrpmd.workflows.pimd_checkpoint',
    'pyrpmd.pimd_methods': 'pyrpmd.engine.pimd_methods',
    'pyrpmd.plumed': 'pyrpmd.cv.plumed',
    'pyrpmd.pptis': 'pyrpmd.sampling.pptis',
    'pyrpmd.precision_artifacts': 'pyrpmd.precision.precision_artifacts',
    'pyrpmd.precision_execution': 'pyrpmd.precision.precision_execution',
    'pyrpmd.precision_jobs': 'pyrpmd.precision.precision_jobs',
    'pyrpmd.precision_ledger': 'pyrpmd.precision.precision_ledger',
    'pyrpmd.precision_planning': 'pyrpmd.precision.precision_planning',
    'pyrpmd.precision_statistics': 'pyrpmd.precision.precision_statistics',
    'pyrpmd.progress': 'pyrpmd.workflows.progress',
    'pyrpmd.progress_readers': 'pyrpmd.workflows.progress_readers',
    'pyrpmd.propagation': 'pyrpmd.engine.propagation',
    'pyrpmd.properties': 'pyrpmd.engine.properties',
    'pyrpmd.qcmd': 'pyrpmd.engine.qcmd',
    'pyrpmd.qct_constraints': 'pyrpmd.engine.qct_constraints',
    'pyrpmd.quantum_statistics': 'pyrpmd.engine.quantum_statistics',
    'pyrpmd.rate_artifacts': 'pyrpmd.app.rate_artifacts',
    'pyrpmd.reactions': 'pyrpmd.nonadiabatic.reactions',
    'pyrpmd.replica_exchange': 'pyrpmd.sampling.replica_exchange',
    'pyrpmd.resources': 'pyrpmd.app.resources',
    'pyrpmd.retis': 'pyrpmd.sampling.retis',
    'pyrpmd.rp_iesh': 'pyrpmd.nonadiabatic.rp_iesh',
    'pyrpmd.rp_mash': 'pyrpmd.nonadiabatic.rp_mash',
    'pyrpmd.rp_mash_ba': 'pyrpmd.nonadiabatic.rp_mash_ba',
    'pyrpmd.rpmdrate_import': 'pyrpmd.config.rpmdrate_import',
    'pyrpmd.runner': 'pyrpmd.app.runner',
    'pyrpmd.sampling_block': 'pyrpmd.engine.sampling_block',
    'pyrpmd.scaffold': 'pyrpmd.app.scaffold',
    'pyrpmd.shared_metadynamics': 'pyrpmd.sampling.shared_metadynamics',
    'pyrpmd.spectroscopy_input': 'pyrpmd.config.spectroscopy_input',
    'pyrpmd.spin_mapping': 'pyrpmd.nonadiabatic.spin_mapping',
    'pyrpmd.stability': 'pyrpmd.app.stability',
    'pyrpmd.steered': 'pyrpmd.sampling.steered',
    'pyrpmd.studies': 'pyrpmd.app.studies',
    'pyrpmd.surface_hopping': 'pyrpmd.nonadiabatic.surface_hopping',
    'pyrpmd.suzuki_chin': 'pyrpmd.engine.suzuki_chin',
    'pyrpmd.system': 'pyrpmd.core.system',
    'pyrpmd.thermal_nrpmd': 'pyrpmd.nonadiabatic.thermal_nrpmd',
    'pyrpmd.thermostats': 'pyrpmd.engine.thermostats',
    'pyrpmd.torch_backend': 'pyrpmd.engine.torch_backend',
    'pyrpmd.torch_normal_modes': 'pyrpmd.engine.torch_normal_modes',
    'pyrpmd.torch_rate': 'pyrpmd.engine.torch_rate',
    'pyrpmd.trajectory': 'pyrpmd.core.trajectory',
    'pyrpmd.trajectory_batch': 'pyrpmd.engine.trajectory_batch',
    'pyrpmd.trajectory_export': 'pyrpmd.core.trajectory_export',
    'pyrpmd.transition_interface': 'pyrpmd.sampling.transition_interface',
    'pyrpmd.tunnelling': 'pyrpmd.engine.tunnelling',
    'pyrpmd.units': 'pyrpmd.core.units',
    'pyrpmd.validation': 'pyrpmd.core.validation',
    'pyrpmd.ves': 'pyrpmd.sampling.ves',
    'pyrpmd.vtst_core': 'pyrpmd.vtst.vtst_core',
    'pyrpmd.vtst_path': 'pyrpmd.vtst.vtst_path',
    'pyrpmd.vtst_thermo': 'pyrpmd.vtst.vtst_thermo',
    'pyrpmd.vtst_tunnelling': 'pyrpmd.vtst.vtst_tunnelling',
    'pyrpmd.walker_exchange': 'pyrpmd.sampling.walker_exchange',
    'pyrpmd.warm_start': 'pyrpmd.app.warm_start',
}


class _AliasLoader(importlib.abc.Loader):
    """Loader that binds an alias name to its canonical ``ModuleType`` object."""

    def __init__(self, canonical: str, target_spec):
        self.canonical = canonical
        self.target_spec = target_spec
        self._created = False

    def create_module(self, spec):
        module = importlib.import_module(self.canonical)
        self._created = True
        self.target_spec = getattr(module, "__spec__", None) or self.target_spec
        return module

    def exec_module(self, module):
        if self._created:
            self._created = False
            if self.target_spec is not None:
                module.__spec__ = self.target_spec
            return
        target_spec = importlib.util.find_spec(self.canonical)
        if target_spec is not None and target_spec.loader is not None:
            module.__name__ = self.canonical
            module.__package__ = target_spec.parent
            module.__spec__ = target_spec
            target_spec.loader.exec_module(module)

    def get_code(self, fullname):
        source = (
            "import runpy as _runpy\n"
            f"_runpy.run_module({self.canonical!r}, init_globals=globals(), run_name=__name__, alter_sys=False)\n"
        )
        return compile(source, self.target_spec.origin or "<alias>", "exec")

    def get_source(self, fullname):
        loader = self.target_spec.loader
        if loader is not None and hasattr(loader, "get_source"):
            return loader.get_source(self.canonical)
        return None

    def is_package(self, fullname):
        return self.target_spec.submodule_search_locations is not None


class _CompatFinder(importlib.abc.MetaPathFinder):
    """MetaPathFinder resolving legacy ``pyrpmd.<old>`` names to canonical subpackages."""

    _pyrpmd_compat_finder = True

    def find_spec(self, fullname, path=None, target=None):
        canonical = _ALIASES.get(fullname)
        if canonical is None:
            return None
        target_spec = importlib.util.find_spec(canonical)
        if target_spec is None:
            return None
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(canonical, target_spec),
            origin=target_spec.origin,
            is_package=target_spec.submodule_search_locations is not None,
        )
        spec.has_location = target_spec.has_location
        if target_spec.cached is not None:
            spec.cached = target_spec.cached
        return spec


def install() -> None:
    """Install ``_CompatFinder`` once on ``sys.meta_path``."""
    if not any(getattr(finder, "_pyrpmd_compat_finder", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _CompatFinder())
