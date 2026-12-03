"""pyrpmd command line: one interface for Python and TOML inputs."""

from __future__ import annotations
import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
import numpy as np
from . import __version__
from .input import JobSpec, InputError
from .input_schema import TASKS
from .io import jsonable, write_json


def _input_options(p):
    p.add_argument("input", help="TOML .inp/.toml or Python file defining build()")
    p.add_argument(
        "--pes",
        help="PES target: C ABI .so/.o, module:func Python plugin, Torch .pt, provider:target, or TOML/JSON spec",
    )
    p.add_argument("--pes-manifest")
    p.add_argument("--temperature", help="Quantity, e.g. '300 K'")
    p.add_argument("--beads", type=int)
    p.add_argument("--workers", type=int, help="Concurrent trajectory/window workers")


def _pes_target_options(p):
    p.add_argument(
        "library",
        metavar="TARGET",
        help="PES target: C ABI .so, module:func Python plugin, Torch .pt, provider:target, builtin, or TOML/JSON spec",
    )
    p.add_argument("--provider", help="Explicit PES provider (e.g. cabi, python, torch, jax-dlpack, jaxpip, builtin, mace-batched)")
    p.add_argument("--manifest", help="Optional C ABI manifest file")
    p.add_argument("--device", help="Execution device for Torch/JAX/MLIP providers (e.g. cpu, cuda, auto)")
    p.add_argument("--units", help="Model units as 'length/energy' (e.g. 'angstrom/eV') or JSON object")
    p.add_argument("--derivative", choices=("force", "gradient"), help="Sign convention for Python/JAX callables")
    p.add_argument("--params", help="JSON object of provider/factory keyword parameters")
    p.add_argument("--factory", action="store_true", help="Treat module:callable as a factory returning a potential")
    p.add_argument("--periodic", action="store_true", help="Enable periodic evaluation on providers that support it")
    p.add_argument("--batched", choices=("auto", "true", "false"), help="Batch mode for Python/JAX callables")
    p.add_argument("--finite-diff-step", type=float, help="Central finite-difference step in bohr for energy-only Python functions")


def _report_shortcut_options(p):
    p.add_argument("--report", action="store_true", help="Generate saved-result figures and an HTML/JSON report (requires the plots extra)")
    p.add_argument("--report-output", help="Report directory (default: RUN/analysis-report)")
    p.add_argument("--report-overwrite", action="store_true", help="Replace an existing generated report, preserving source results")
    p.add_argument("--report-style", choices=("jctc", "nature"), help="Figure style for --report (default: jctc)")


_COMMAND_GROUPS = (
    ("Everyday", ("init", "validate", "run", "status", "analyze", "resume", "report", "info")),
    ("Workflow-specific", ("prepare", "extend", "study", "state-check", "export", "project",
                           "rate-postprocess", "subspace-correct", "nonadiabatic-rate", "instanton", "vtst")),
    ("Developer tools", ("import-rpmdrate", "precision", "checkpoint", "pes", "pesgen")),
)


class _CommandHelp(argparse.HelpFormatter):
    def _format_action(self, action):
        if not isinstance(action, argparse._SubParsersAction):
            return super()._format_action(action)
        choices = {item.dest: item for item in action._get_subactions()}
        result = []
        for title, names in _COMMAND_GROUPS:
            result.append(" " * self._current_indent + title + ":\n")
            result.extend(super(_CommandHelp, self)._format_action(choices.pop(name))
                          for name in names if name in choices)
        result.extend(super(_CommandHelp, self)._format_action(item) for item in choices.values())
        return "".join(result)


def parser():
    p = argparse.ArgumentParser(
        prog="pyrpmd", formatter_class=_CommandHelp,
        epilog="Quickstart: pyrpmd init PROJECT --task fes; see https://github.com/chen-yu-hao/PyRPMD#quickstart",
        description="PyRPMD: ring-polymer dynamics, reaction networks, enhanced sampling and PCET models",
    )
    p.add_argument("--version", action="version", version=f"PyRPMD {__version__}")
    p.add_argument("--debug", action="store_true", help="Show a traceback when a command fails")
    commands = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    importer = commands.add_parser("import-rpmdrate", help="Convert a trusted RPMDrate rate input without loading its PES")
    importer.add_argument("input", help="Trusted RPMDrate Python input")
    importer.add_argument("--temperature", type=float, required=True, help="Temperature in kelvin")
    importer.add_argument("--beads", type=int, required=True)
    importer.add_argument("--pes-module", help="Path to the PES module to use after conversion")
    importer.add_argument("--output", required=True, help="New or empty output directory")
    importer.add_argument("--allow-unmapped", action="store_true", help="Write input with explicitly reported replacements")
    from .workflows.instanton import register_parser
    register_parser(commands)
    from .workflows.vtst import register_parser as register_vtst_parser
    register_vtst_parser(commands)
    from .workflows.precision import register_parser as register_precision_parser
    register_precision_parser(commands)
    from .progress import register_parser as register_status_parser
    register_status_parser(commands)
    from .pesgen.__main__ import register_parser as register_pesgen_parser
    register_pesgen_parser(commands)
    starter = commands.add_parser("init", help="Create a self-contained workflow tutorial in a new or empty directory")
    starter.add_argument("directory", help="Directory for quickstart.inp; existing files are never overwritten")
    starter.add_argument("--task", choices=("fes", "pimd", "rate", "drpmd"), default="fes")
    r = commands.add_parser("run", help="Execute a checked scientific task")
    _input_options(r)
    r.add_argument("--output")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--stage", choices=("all", "subspace"), default="all",
                   help="Run the full workflow (default), or only the configured rate subspace postprocessing")
    r.add_argument("--init-from", metavar="RUN_OR_CHECKPOINT",
                   help="Warm-start this new run from a configuration saved by an earlier run "
                        "(its directory, or one checkpoint file). Settings, fingerprint and output "
                        "stay new; momenta are resampled and equilibration is required")
    r.add_argument("--init-index", type=int, metavar="INT",
                   help="Select one configuration from a checkpoint holding several (replicas/windows)")
    r.add_argument("--init-bias", action="store_true",
                   help="Also import the parent's metadynamics hills as an initial bias "
                        "(identical CVs; well-tempered rescaling)")
    _report_shortcut_options(r)
    v = commands.add_parser(
        "validate", help="Resolve input, units, system and resources"
    )
    _input_options(v)
    v.add_argument("--check-pes", action="store_true")
    v.add_argument("--output", help="Resolve a run destination relative to the current directory without creating it")
    v.add_argument("--write-resolved")
    q = commands.add_parser(
        "prepare", help="Prepare a task; --pilot permits numerical TS/PES checks"
    )
    _input_options(q)
    q.add_argument("--pilot", action="store_true")
    q.add_argument("--output", help="Write preparation JSON")
    state = commands.add_parser(
        "state-check", help="Check prepared vibrational states on the full PES without a collision kick"
    )
    _input_options(state)
    state.add_argument("--time", default="100 fs", help="NVE duration, e.g. '100 fs'")
    state.add_argument("--samples", type=int, default=8, help="Independent initial states")
    state.add_argument("--stride", type=int, default=10, help="Observe every N steps, plus initial/final frames")
    state.add_argument("--output", help="JSON report file relative to the current working directory")
    c = commands.add_parser(
        "resume", help="Resume using a saved resolved input and exact physics identity"
    )
    c.add_argument("directory")
    c.add_argument("--workers", type=int)
    c.add_argument("--loop-backend", choices=("auto", "native", "python"))
    c.add_argument("--block-steps", type=int)
    c.add_argument("--adaptive-max-rounds", type=int, help="Extend an exhausted adaptive pilot budget")
    c.add_argument("--adaptive-max-windows", type=int)
    c.add_argument("--adaptive-max-pilot-steps", type=int)
    c.add_argument("--auto-max-rounds", type=int,
                   help="Extend an exhausted automatic rate PMF/recrossing round budget")
    extend = commands.add_parser(
        "extend", help="Raise a saved dRPMD time or fixed-window rate production budget"
    )
    extend.add_argument("directory")
    budget = extend.add_mutually_exclusive_group(required=True)
    budget.add_argument("--max-time",
                        help="dRPMD: new total duration from launch, e.g. '20 ps' (not added time)")
    budget.add_argument("--production-steps", type=int, metavar="INT",
                        help="Fixed-window gas-phase rate: total production steps per window and replica, excluding equilibration (not added steps)")
    a = commands.add_parser(
        "analyze", help="Read results or reanalyze saved free-energy/transport data"
    )
    a.add_argument("directory")
    a.add_argument(
        "--recompute",
        action="store_true",
        help="Reanalyze saved umbrella, metadynamics, OPES or diffusion data without new dynamics",
    )
    a.add_argument(
        "--bins", nargs="+", type=int, help="FES bins per CV (implies --recompute)"
    )
    a.add_argument(
        "--bootstrap",
        type=int,
        help="Analysis bootstrap replicates (implies --recompute)",
    )
    a.add_argument("--fit-range", nargs=2, metavar=("START", "STOP"),
                   help="Diffusion lag-time fit range, e.g. '10 fs' '100 fs'")
    a.add_argument("--axes", nargs="+", type=int, choices=(0, 1, 2),
                   help="Diffusion Cartesian axes (0=x, 1=y, 2=z)")
    a.add_argument("--atoms", nargs="+", type=int, help="Diffusion atom indices")
    a.add_argument("--max-lag", type=int, help="Maximum diffusion lag in saved frames")
    export = commands.add_parser("export", help="Export a saved materials centroid trajectory as extxyz, H5MD or ASE .traj")
    export.add_argument("source", help="Run directory, trajectory manifest.json or materials trajectory .npz")
    export.add_argument("destination", help="Output .extxyz/.xyz, .h5md/.h5 or .traj file")
    export.add_argument("--replica", type=int, default=0, help="0-based replica within a run (default: 0)")
    export.add_argument("--format", choices=("extxyz", "h5md", "traj"))
    export.add_argument("--overwrite", action="store_true", help="Atomically replace an existing export after validation")
    rate = commands.add_parser(
        "rate-postprocess", help="Compute rates from saved PMF/FES and signed channel fluxes"
    )
    rate.add_argument("directory", help="Saved gas-rate or FES output directory")
    rate.add_argument("--spec", help="JSON specification for a two-dimensional dividing surface")
    rate.add_argument("--output", help="New result JSON (default: DIRECTORY/rate_postprocess.json)")
    rate.add_argument("--bootstrap", type=int, default=200)
    rate.add_argument("--seed", type=int, default=0)
    subspace = commands.add_parser(
        "subspace-correct",
        help="Correct a saved RPMD rate with an exact 1-2D subspace quantum calculation",
    )
    subspace.add_argument("input", help="TOML/JSON file with source.rate_run and optional path/subspace/quantum/rpmd settings")
    na_rate = commands.add_parser("nonadiabatic-rate", help="Run a signed thermal NRPMD population-rate workflow")
    na_rate.add_argument("input", help="TOML/JSON thermal NRPMD rate specification")
    na_rate.add_argument("--output", required=True, help="New run directory")
    projection = commands.add_parser("project", help="Boltzmann-marginalize a saved CV-density FES")
    projection.add_argument("directory")
    projection.add_argument("--axes", type=int, nargs="+", required=True, help="Retained CV axes, zero based")
    projection.add_argument("--selection", help="Boolean .npy channel mask with the complete source FES shape")
    projection.add_argument("--output", required=True)
    _report_shortcut_options(a)
    report = commands.add_parser("report", help="Automatically analyze saved results and produce scientific figures and reports")
    report.add_argument("directories", nargs="+", metavar="RUN")
    report.add_argument("--output", "-o", help="Report destination; required for multiple runs")
    report.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    report.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300 for color figures)")
    report.add_argument("--style", choices=("jctc", "nature"), default="jctc", help="Figure style and publication size (default: jctc)")
    report.add_argument("--energy-unit", choices=("kcal/mol", "kJ/mol", "eV", "hartree"), default="kcal/mol")
    report.add_argument("--length-unit", choices=("angstrom", "bohr", "nm"), default="angstrom")
    report.add_argument("--labels", nargs="+", help="One display label per run")
    report.add_argument("--series", nargs="+", help="One comparison group per run (same group may occur several times)")
    report.add_argument("--reference", help="CSV with series,temperature_K,rate,rate_unit,source and optional standard_error")
    report.add_argument("--include-estimates", action="store_true", help="Also show explicitly labelled withheld diagnostic rate estimates")
    report.add_argument("--fit-arrhenius", action="store_true", help="Opt-in descriptive log-rate fits, with >=3 distinct temperatures")
    report.add_argument("--kie", nargs=2, metavar=("NUMERATOR_SERIES", "DENOMINATOR_SERIES"))
    report.add_argument("--convergence", choices=("beads", "dt_fs", "rinf_bohr", "bmax_bohr", "samples"))
    report.add_argument("--overwrite", action="store_true", help="Replace only an owned report with an intact generated-file inventory")
    commands.add_parser("info", help="Report version and compiled native capabilities")
    study = commands.add_parser("study", help="Run temperature/isotope and numerical-convergence rate scans")
    study.add_argument("input", help="Study JSON or TOML file referencing an existing rate job")
    study.add_argument("--output", help="Study output directory; required unless --plan")
    study.add_argument("--resume", action="store_true")
    study.add_argument("--plan", action="store_true", help="Resolve and print cases without dynamics")
    checkpoint = commands.add_parser("checkpoint", help="Verify a portable NPZ checkpoint")
    checkpoint.add_argument("path")
    checkpoint.add_argument(
        "--require-integrity", action="store_true",
        help="Reject legacy files that predate the checksum envelope",
    )
    pes = commands.add_parser("pes", help="Inspect, build or test a potential adapter")
    sub = pes.add_subparsers(dest="pes_command", required=True)
    b = sub.add_parser("build")
    b.add_argument("object")
    b.add_argument("--manifest", required=True)
    b.add_argument("--output")
    i = sub.add_parser("inspect", help="Inspect metadata for any C ABI, Python, Torch, JAX, or MLIP potential")
    _pes_target_options(i)
    i.add_argument("--geometry", help="Optional XYZ/extxyz geometry for providers requiring species or cell")
    t = sub.add_parser("check", help="Check energy/force finite-difference agreement for any potential provider")
    _pes_target_options(t)
    t.add_argument("--geometry", required=True, help="XYZ/extxyz geometry at which to check forces")
    t.add_argument(
        "--step",
        type=float,
        default=1e-5,
        help="Finite-difference displacement in bohr",
    )
    t.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Absolute force tolerance in hartree/bohr",
    )
    # Accept the diagnostic flag on either side of the command (and PES action).
    # SUPPRESS preserves a value already parsed by a parent parser.
    for command_parser in (*commands.choices.values(), *sub.choices.values()):
        command_parser.add_argument(
            "--debug", action="store_true", default=argparse.SUPPRESS,
            help="Show a traceback when a command fails",
        )
    return p


def _job(args):
    s = JobSpec.from_file(args.input)
    options = {
        k: getattr(args, k, None)
        for k in ("pes", "pes_manifest", "temperature", "beads", "workers")
    }
    if args.command in ("run", "validate"):
        options["output"] = args.output
    return s.with_overrides(**options)


# Importable module name -> the PyRPMD extra that provides it.
_OPTIONAL_MODULES = {
    "torch": "gpu", "ase": "ase", "mpi4py": "mpi", "openmm": "openmm", "lammps": "lammps",
    "matplotlib": "plots", "pymbar": "analysis", "pyscf": "pyscf", "tblite": "tblite",
    "mace": "mace", "nequip": "nequip", "deepmd": "deepmd", "fairchem": "fairchem",
}


def _missing_dependency_hint(error):
    """Turn "No module named 'torch'" into the install command for its extra."""
    import re

    match = re.search(r"No module named '([A-Za-z0-9_]+)", str(error))
    extra = _OPTIONAL_MODULES.get(match.group(1)) if match else None
    if extra is None:
        return None
    return (f"The optional dependency {match.group(1)!r} is not installed. From the source "
            f"checkout run: python -m pip install -e '.[{extra}]' (extra 'pyrpmd[{extra}]'). "
            "See the Installation chapter for MPI, CUDA and other builds that must match "
            "your system.")


def _print(value):
    from .parallel import is_root

    if is_root():
        print(
            json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False)
        )


def _rate_postprocess_summary(result):
    """Keep full curves/bootstrap in the output file, not thousands of stdout lines."""
    summary = {key: value for key, value in result.items()
               if key not in ("channels", "specification", "source_rate_uncertainty")}
    channels = result.get("channels")
    summary["channels"] = None if channels is None else {
        key: channels[key] for key in (
            "status", "channel_names", "kappa_estimates", "total_kappa",
            "channel_rates_cm3_s", "channel_rate_estimates_cm3_s",
            "total_rate_estimate_cm3_s", "branching_fractions",
            "branching_fraction_estimates", "branching_fraction_standard_error",
            "plateau_detected", "parent_configurations", "independent_parent_chains",
            "rate_uncertainty", "reasons", "converged", "physical_scope",
        ) if key in channels
    }
    return summary


def _report_summary(report):
    return {"output": report["output"], "html": str(Path(report["output"]) / "index.html"),
            "json": str(Path(report["output"]) / "report.json"), "figures": len(report["figures"]),
            "findings": len(report["findings"]), "skipped": report["skipped"]}


def _report_after_result(args, result, directory):
    if not args.report and (args.report_output or args.report_overwrite or args.report_style):
        raise InputError("--report-output, --report-overwrite and --report-style require --report")
    from .parallel import is_root
    if args.report and is_root() and result is not None and directory is not None:
        try:
            from .analysis.reporting import generate_report
            report = generate_report(directory, output=args.report_output, overwrite=args.report_overwrite,
                                     style=args.report_style or "jctc")
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
            import shlex

            command = ["pyrpmd", "report", str(directory)]
            if args.report_output:
                command.extend(["--output", args.report_output])
            if args.report_overwrite:
                command.append("--overwrite")
            if args.report_style:
                command.extend(["--style", args.report_style])
            stage = "Simulation" if args.command == "run" else "Analysis"
            raise RuntimeError(
                f"{stage} completed; numerical results are saved in {directory}. "
                f"Report generation failed: {error}. Fix the reporting issue, "
                f"then retry only the saved-data report: {shlex.join(command)}"
            ) from error
        return {**result, "analysis_report": _report_summary(report)}
    return result


def _pes(args):
    import inspect
    from .input import parse_pes_cli_spec
    from .potentials import make_potential
    from .system import read_xyz

    if args.pes_command == "build":
        from .potentials.cabi import build_object

        library = Path(build_object(args.object, args.manifest))
        if args.output:
            import shutil

            target = Path(args.output).resolve()
            if target.exists():
                raise InputError(f"Output already exists: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(library, target)
            library = target
        return {"library": str(library)}
    system = read_xyz(args.geometry) if args.geometry else None
    spec = parse_pes_cli_spec(
        args.library,
        provider=args.provider,
        manifest=args.manifest,
        device=args.device,
        units=args.units,
        derivative=args.derivative,
        params=args.params,
        factory=args.factory,
        periodic=args.periodic,
        batched=args.batched,
        finite_diff_step=args.finite_diff_step,
    )
    if (
        spec.get("provider") == "python"
        and "function" in spec
        and not args.factory
    ):
        from .potentials.python import import_object

        candidate = import_object(spec["function"])
        if callable(candidate) and not hasattr(candidate, "evaluate"):
            try:
                sig = inspect.signature(candidate)
            except (TypeError, ValueError):
                sig = None
            if sig is not None and len(sig.parameters) == 0:
                spec["factory"] = spec.pop("function")
    provider = make_potential(spec, system)
    try:
        if args.pes_command == "inspect":
            return {
                "provider": spec.get("provider", spec.get("type", "cabi")),
                "metadata": getattr(provider, "metadata", {}),
                "target": args.library,
                "library": args.library,
            }
        if (
            not np.isfinite(args.step)
            or not np.isfinite(args.tolerance)
            or args.step <= 0
            or args.tolerance <= 0
        ):
            raise InputError("step and tolerance must be positive and finite")
        q = system.geometry[None, :, :].copy()
        from .potentials import check_potential, evaluate_checked

        checked = check_potential(provider, q, epsilon=args.step)
        error = checked["max_absolute_force_error"]
        if not np.isfinite(error) or error > args.tolerance:
            raise InputError(
                f"PES energy/force finite-difference check failed: max error {error:g}"
            )
        # Re-evaluate the original geometry: the diagnostic's displaced calls
        # may have overwritten provider-owned energy and result buffers.
        result = evaluate_checked(provider, q)
        return {
            "passed": True,
            "provider": spec.get("provider", spec.get("type", "cabi")),
            "max_force_error_au": error,
            "energy_hartree": result.energy.tolist(),
            "tolerance": args.tolerance,
        }
    finally:
        provider.close()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if hasattr(args, "_status_handler"):
            return args._status_handler(args)
        if hasattr(args, "_instanton_handler"):
            return args._instanton_handler(args)
        if hasattr(args, "_vtst_handler"):
            return args._vtst_handler(args)
        if hasattr(args, "_precision_handler"):
            return args._precision_handler(args)
        if hasattr(args, "_pesgen_handler"):
            return args._pesgen_handler(args)
        if args.command in ("run", "analyze") and not args.report and (args.report_output or args.report_overwrite or args.report_style):
            raise InputError("--report-output, --report-overwrite and --report-style require --report")
        if args.command == "import-rpmdrate":
            from .rpmdrate_import import import_rpmdrate

            result = import_rpmdrate(args.input, temperature=args.temperature, beads=args.beads,
                                     pes_module=args.pes_module, output=args.output,
                                     allow_unmapped=args.allow_unmapped)
            _print({"output": result["output"], "unmapped": result["unmapped"]})
        elif args.command == "init":
            from .parallel import root_call
            from .scaffold import init_project

            _print(root_call(init_project, args.directory, task=args.task))
        elif args.command == "run":
            from .runner import run

            result = run(_job(args), resume=args.resume, init_from=args.init_from,
                         init_index=args.init_index, init_bias=args.init_bias, stage=args.stage)
            if isinstance(result, Mapping) and "output" in result:
                result = _report_after_result(args, result, result["output"])
            if result is not None:
                _print(result)
        elif args.command == "validate":
            spec = _job(args)
            config, system = spec.resolve()
            from .runner import propagation_backend_plan, _append_backend_warnings

            if args.check_pes:
                from .runner import prepare

                result = prepare(spec, numerical=True)
                config = result["resolved"]
                backend_plan = result["propagation_plan"]
            else:
                from .parallel import execution_plan

                backend_plan = ([] if config.get("task") == "pcet"
                                else propagation_backend_plan(config, system))
                _append_backend_warnings(config, backend_plan)

                if config["task"] == "pcet":
                    from .workflows.pcet import prepare_pcet

                    result = {
                        "valid": True, "task": "pcet",
                        "model": prepare_pcet(config, system, numerical=False),
                        "temperature_K": config["temperature_K"],
                        "warnings": config["_warnings"],
                    }
                else:
                    result = {
                        "valid": True,
                        "task": config["task"],
                        "natoms": system.natoms,
                        "temperature_K": config["temperature_K"],
                        "beads": config["beads"],
                        "parallel": execution_plan(config["parallel"]).__dict__,
                        "warnings": config["_warnings"],
                    }
            if not args.check_pes:
                from .resources import with_resources

                result = with_resources(result, config)
            from .stability import classify_stability

            result["input_warnings"] = config.get("_warnings", [])
            result["stability"] = classify_stability(config)
            result["propagation_plan"] = backend_plan
            result["warnings"] = config.get("_warnings", result.get("warnings", []))
            if config["task"] == "rate":
                from .workflows.rate_plan import rate_pmf_plan

                result["pmf_plan"] = rate_pmf_plan(config)
            if config["task"] == "fes":
                from .input import fes_method

                result["method"] = fes_method(config)
            if "tempering" in config:
                from .workflows.tempering import resolve_tempering

                tempering = resolve_tempering(config, system)
                result["tempering"] = {
                    "mode": tempering.mode,
                    "replicas": tempering.nstates,
                    "temperatures_K": tempering.temperatures.tolist(),
                    "lambdas": tempering.lambdas.tolist(),
                    "target": tempering.target,
                    "exchange_interval_steps": tempering.exchange_interval,
                    "pairing": tempering.pairing,
                }
            if config.get("initial_ensemble"):
                result["temperature_K"] = None
                result["beta_au"] = config["beta"]
                result["temperature_interpretation"] = config["temperature_interpretation"]
                result["initial_ensemble_method"] = config["initial_ensemble"]["method"]
            result.update({
                "valid": True,
                "input": str(Path(args.input).resolve()),
                "output": config["output"]["directory"],
                "preset": config.get("preset", "pilot"),
            })
            if args.write_resolved:
                from .parallel import root_call

                root_call(
                    write_json,
                    args.write_resolved,
                    {"config": config, "model" if config["task"] == "pcet" else "system": system.to_dict()},
                )
            _print(result)
        elif args.command == "prepare":
            from .runner import prepare

            result = prepare(_job(args), numerical=args.pilot)
            if args.output:
                from .parallel import root_call

                root_call(write_json, args.output, result)
            _print(result)
        elif args.command == "state-check":
            from .parallel import root_call
            from .workflows.state_selected import check_state_selected

            result = root_call(
                check_state_selected, _job(args), duration=args.time,
                samples=args.samples, stride=args.stride, output=args.output,
            )
            _print(result)
        elif args.command == "resume":
            from .runner import resume_run

            override = (
                {"trajectory_workers": args.workers, "trajectory_groups": args.workers}
                if args.workers is not None
                else None
            )
            execution = {
                key: value for key, value in {
                    "loop_backend": args.loop_backend,
                    "block_steps": args.block_steps,
                }.items() if value is not None
            }
            adaptive_budget = {
                key: value for key, value in {
                    "max_rounds": args.adaptive_max_rounds,
                    "max_windows": args.adaptive_max_windows,
                    "max_pilot_steps": args.adaptive_max_pilot_steps,
                }.items() if value is not None
            }
            result = resume_run(args.directory, parallel=override, execution=execution or None,
                                adaptive_budget=adaptive_budget or None,
                                auto_max_rounds=args.auto_max_rounds)
            if result is not None:
                _print(result)
        elif args.command == "extend":
            from .runner import extend_run

            result = extend_run(args.directory, max_time=args.max_time,
                                production_steps=args.production_steps)
            if result is not None:
                _print(result)
        elif args.command == "analyze":
            from .runner import analyze_run

            result = analyze_run(
                    args.directory,
                    recompute=args.recompute,
                    bins=args.bins,
                    bootstrap=args.bootstrap,
                    diffusion={key: value for key, value in {
                        "fit_range": args.fit_range,
                        "axes": args.axes,
                        "atom_indices": args.atoms,
                        "max_lag": args.max_lag,
                    }.items() if value is not None} or None,
                )
            _print(_report_after_result(args, result, args.directory))
        elif args.command == "nonadiabatic-rate":
            from .workflows.nonadiabatic_rate import run_nonadiabatic_rate

            print(json.dumps(jsonable(run_nonadiabatic_rate(args.input, args.output)), indent=2, allow_nan=False))
        elif args.command == "export":
            from .trajectory_export import export_materials_trajectory
            from .parallel import root_call
            _print(root_call(export_materials_trajectory, args.source, args.destination,
                replica=args.replica, format=args.format, overwrite=args.overwrite))
        elif args.command == "rate-postprocess":
            from .analysis.rate_io import postprocess_rate
            from .parallel import root_call

            result = root_call(
                postprocess_rate, args.directory, spec=args.spec, output=args.output,
                bootstrap=args.bootstrap, seed=args.seed,
            )
            if result is not None:
                _print(_rate_postprocess_summary(result))
        elif args.command == "subspace-correct":
            from .analysis.subspace_correction import (
                check_correctable_rate_run,
                correct_rate_run as _orig_correct_rate_run,
            )
            from .analysis import subspace_pipeline as _sp_mod

            spec_opts, spec_base = _sp_mod._read_specification(args.input)
            source_dir = spec_opts["source"].get("rate_run")
            if source_dir and _sp_mod.correct_rate_run is _orig_correct_rate_run:
                resolved_source = Path(source_dir)
                if spec_base is not None and not resolved_source.is_absolute():
                    resolved_source = spec_base / resolved_source
                check_correctable_rate_run(resolved_source)
            report = _sp_mod.run_subspace_pipeline(args.input)
            if report is not None and report["corrected_rate"] is None:
                _print({
                    "rate_run": report["rate_run"],
                    "status": report["status"],
                    "dimensions_computed": report["dimensions_computed"],
                    "validity_failures": report["validity"]["failures"],
                    "solver_plans": {d: {k: p.get(k) for k in ("feasible", "status", "route", "retained_points",
                                                                 "dense_limit", "dense_memory_mb",
                                                                 "required_truncation_min",
                                                                 "recommended_truncation_min",
                                                                 "recommended_dense_limit")
                                         if k in ("feasible", "status", "route", "retained_points",
                                                  "dense_limit", "dense_memory_mb") or p.get(k) is not None}
                                     for d, p in report.get("solver_plans", {}).items()},
                    "report": "subspace_pipeline.json in the output directory",
                })
                if report["status"] == "invalid_model":
                    raise SystemExit("subspace-correct: no subspace model passed the validity gates; "
                                     "no correction factor was applied")
                if report["status"] == "solver_capacity_exceeded":
                    raise SystemExit("subspace-correct: the solver plan refused a model before solving "
                                     "(see solver_plans in subspace_pipeline.json); no correction factor was applied")
                if report["status"] == "failed":
                    raise SystemExit("subspace-correct: every subspace solve failed (see solve_failures in "
                                     "subspace_pipeline.json); no correction factor was applied")
            elif report is not None:
                corrected = report["corrected_rate"]
                unit = "s_inv" if corrected.get("task") == "surface_rate" else "cm3_s"
                _print({
                    "rate_run": report["rate_run"],
                    "curvature_width_max": report["curvature_width_path"]["maximum"],
                    "dimensions_computed": report["dimensions_computed"],
                    "correction_factors": {d: c["factor"] for d, c in report["corrections"].items()},
                    "applied_dimension": report["applied_dimension"],
                    "rpmd_rate_" + unit: corrected.get("rpmd_rate_estimate_" + unit),
                    "corrected_rate_" + unit: corrected.get("corrected_rate_estimate_" + unit),
                })
        elif args.command == "project":
            from .analysis.projection import project_run
            from .parallel import root_call
            _print(root_call(project_run, args.directory, axes=args.axes, output=args.output, selection_file=args.selection))
        elif args.command == "report":
            from .analysis.reporting import generate_report
            from .parallel import root_call
            report = root_call(generate_report, args.directories, output=args.output,
                formats=args.formats, dpi=args.dpi, style=args.style, energy_unit=args.energy_unit, length_unit=args.length_unit,
                labels=args.labels, series=args.series, reference=args.reference,
                include_estimates=args.include_estimates, arrhenius_fit=args.fit_arrhenius,
                kie=args.kie, convergence=args.convergence, overwrite=args.overwrite)
            if report is not None:
                _print(_report_summary(report))
        elif args.command == "info":
            import importlib.metadata
            import platform
            from .dynamics import native_capabilities
            from .stability import stability_registry

            dependencies = {}
            for distribution in ("numpy", "scipy", "h5py", "threadpoolctl", "mpi4py", "torch", "ase", "openmm", "lammps", "pymbar", "matplotlib"):
                try:
                    dependencies[distribution] = importlib.metadata.version(distribution)
                except importlib.metadata.PackageNotFoundError:
                    dependencies[distribution] = None
            _print(
                {
                    "name": "PyRPMD",
                    "version": __version__,
                    "environment": {
                        "python": platform.python_version(),
                        "executable": sys.executable,
                        "platform": platform.platform(),
                        "dependencies": dependencies,
                    },
                    "native": native_capabilities(),
                    "workflows": list(stability_registry()["tasks"]),
                    "stability": stability_registry(),
                    "materials": {
                        "cell": "fixed_or_isotropic_bzp",
                        "trajectory": "unwrapped_centroid",
                        "pressure_ensemble": True,
                        "fixed_atoms": True,
                        "streaming_trajectories": True,
                        "bond_constraints": "per_bead_shake_rattle_velocity_verlet_fixed_cell",
                    },
                    "trajectory_formats": ["extxyz", "h5md", "ase_traj"],
                    "integrators": ["cayley-bcb", "normal-mode-bab", "velocity-verlet"],
                    "enhanced_sampling": ["adaptive_umbrella", "replica_exchange_umbrella", "standard_metadynamics", "well_tempered_metadynamics", "shared_walker_metadynamics", "opes", "opes_explore", "adaptive_opes_bandwidth"],
                    "sampling_python_apis": ["plumed_centroid_bias", "transition_interface_sampling", "temperature_hamiltonian_replica_exchange", "positive_ensemble_retis", "audited_biased_kinetics"],
                    "path_integral_actions": ["suzuki_chin", "bosonic", "pigs"],
                    "spectroscopy_methods": ["pa-cmd", "rpmd", "trpmd", "f-cmd_quadratic_centroid_pmf", "f-qcmd_experimental_bent_triatomic", "h-cmd"],
                    "nonadiabatic_python_apis": ["adiabatic_rpsh", "quasi_diabatic_nrpmd", "two_state_mash"],
                    "ml_lifecycle": ["committee", "active_learning_candidates", "delta_rpc"],
                    "unimplemented_methods": ["qcmd"],
                    "scientific_tools": ["general_centroid_site_rates", "temperature_isotope_studies", "ring_polymer_instanton", "takahashi_imada_thermodynamics", "open_path_momentum"],
                    "initial_ensembles": ["thermal_parent", "ne_rpmd", "qct"],
                    # 1 is assumed when an input omits schema_version; 2 is the
                    # staged rate layout described in docs/rate-input-v2.md.
                    "input_schema_version": 1,
                    "supported_input_schema_versions": [1, 2],
                    "run_manifest_schema_version": 2,
                    "checkpoint_schema_version": 2,
                    "input_formats": ["TOML .inp", "Python build()"],
                    "postprocessing": ["rate-postprocess", "export"],
                    "additional_workflow_commands": ["nonadiabatic-rate"],
                }
            )
        elif args.command == "study":
            from .studies import plan_rate_study, run_rate_study

            if args.plan:
                if args.resume:
                    raise InputError("--plan and --resume cannot be combined")
                plan = plan_rate_study(args.input)
                _print({**plan, "cases": [case.to_dict() for case in plan["cases"]]})
            else:
                if not args.output:
                    raise InputError("study requires --output, or --plan to inspect the cases")
                _print(run_rate_study(args.input, output=args.output, resume=args.resume))
        elif args.command == "pes":
            _print(_pes(args))
        elif args.command == "checkpoint":
            from .checkpoint import inspect_checkpoint

            _print(inspect_checkpoint(args.path, require_integrity=args.require_integrity))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError, SyntaxError) as exc:
        if args.debug:
            raise
        from .parallel import is_root

        if is_root():
            print(f"PyRPMD error: {exc}", file=sys.stderr)
            hint = _missing_dependency_hint(exc)
            if hint:
                print(hint, file=sys.stderr)
            print("Use --debug for a traceback; use 'pyrpmd info' for environment details.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
