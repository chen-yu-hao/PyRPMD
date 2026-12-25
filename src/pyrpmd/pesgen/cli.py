"""Explicit CLI for optional molecular PES generation."""
import argparse
import json
import sys

from ..core.errors import PyRPMDError


def _add_subcommands(sub):
    build = sub.add_parser("build-native", help="build a locally supplied pinned Caracal checkout")
    build.add_argument("source")
    build.add_argument("destination")
    build.add_argument("--fortran", default="mpifort")
    build.add_argument("--cc", default="mpicc")
    build.add_argument("--cxx", default="c++")
    fit = sub.add_parser("generate", help="PySCF references, fitting, native bundle, diagnostics")
    fit.add_argument("input")
    fit.add_argument("--output", required=True)
    fit.add_argument("--resume", action="store_true")
    run = sub.add_parser("run-job", help="run an existing PyRPMD job with the fitted PES")
    run.add_argument("directory")
    run.add_argument("job")
    run.add_argument("--output", required=True)
    run.add_argument("--allow-unvalidated", action="store_true")
    run.add_argument("--resume", action="store_true")
    for name in ("jaxpip-data", "jaxpip-fit"):
        command = sub.add_parser(
            name,
            help="collect PySCF references" if name == "jaxpip-data" else "fit a JaxPIP model offline",
        )
        command.add_argument("input")
        command.add_argument("--output", required=True)
        command.add_argument("--resume", action="store_true")
    export = sub.add_parser("jaxpip-export", help="export through the native ONNX bridge's trusted script")
    export.add_argument("directory")
    export.add_argument("--exporter", required=True)
    export.add_argument("--output", required=True)
    jrun = sub.add_parser(
        "jaxpip-run",
        help="run an existing job with a fitted JaxPIP model (ONNX C-ABI or direct JAX-DLPack GPU)",
    )
    jrun.add_argument("directory")
    jrun.add_argument("job")
    jrun.add_argument("--library", default=None, help="ONNX C-ABI plugin library (required only for --backend onnx)")
    jrun.add_argument(
        "--backend",
        choices=("auto", "onnx", "jax-dlpack"),
        default="auto",
        help="Execution route: 'onnx' with --library, 'jax-dlpack' for direct GPU/CPU DLPack, or 'auto'",
    )
    jrun.add_argument("--output", required=True)
    jrun.add_argument("--device", default=None, help="Target device (defaults to 'cpu' for onnx, 'cuda' for jax-dlpack)")
    jrun.add_argument("--max-frames-per-call", type=int, default=None, help="Optional chunk size for jax-dlpack calls")
    jrun.add_argument("--allow-unvalidated", action="store_true")
    jrun.add_argument("--resume", action="store_true")
    return sub


def _dispatch(args, command_attr="command"):
    cmd = getattr(args, command_attr)
    if cmd == "build-native":
        from .build import build_native
        print(build_native(args.source, args.destination, fortran=args.fortran, c_compiler=args.cc, cxx=args.cxx))
    elif cmd == "generate":
        from .workflow import generate
        print(json.dumps(generate(args.input, args.output, resume=args.resume), indent=2, allow_nan=False))
    elif cmd == "jaxpip-data":
        from .jaxpip_data import collect_dataset
        print(json.dumps(collect_dataset(args.input, args.output, resume=args.resume), indent=2, allow_nan=False))
    elif cmd == "jaxpip-fit":
        from .jaxpip_fit import fit_jaxpip
        print(json.dumps(fit_jaxpip(args.input, args.output, resume=args.resume), indent=2, allow_nan=False))
    elif cmd == "jaxpip-export":
        from .jaxpip_export import export_jaxpip
        print(json.dumps(export_jaxpip(args.directory, args.exporter, args.output), indent=2, allow_nan=False))
    elif cmd == "jaxpip-run":
        from .jaxpip_export import run_jaxpip_job
        print(
            json.dumps(
                run_jaxpip_job(
                    args.directory,
                    args.library,
                    args.job,
                    output=args.output,
                    device=args.device,
                    backend=args.backend,
                    max_frames_per_call=args.max_frames_per_call,
                    allow_unvalidated=args.allow_unvalidated,
                    resume=args.resume,
                ),
                indent=2,
                allow_nan=False,
                default=str,
            )
        )
    else:
        from .workflow import run_generated_job
        print(
            json.dumps(
                run_generated_job(
                    args.directory,
                    args.job,
                    output=args.output,
                    allow_unvalidated=args.allow_unvalidated,
                    resume=args.resume,
                ),
                indent=2,
                allow_nan=False,
                default=str,
            )
        )


def _cli_command(args):
    _dispatch(args, command_attr="pesgen_command")
    return 0


def register_parser(commands):
    """Wire ``pyrpmd pesgen ...`` into the top-level PyRPMD CLI."""
    parser = commands.add_parser(
        "pesgen",
        help="Offline molecular PES generation, JaxPIP fitting, ONNX export, and direct JAX-DLPack runs",
    )
    sub = _add_subcommands(parser.add_subparsers(dest="pesgen_command", required=True))
    for action in sub.choices.values():
        action.set_defaults(_pesgen_handler=_cli_command)
        action.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show a traceback when a command fails",
        )


def main(argv=None):
    from ..config.input_schema import missing_dependency_hint

    parser = argparse.ArgumentParser(prog="python -m pyrpmd.pesgen", description=__doc__)
    parser.add_argument("--debug", action="store_true", help="Show a traceback when a command fails")
    sub = _add_subcommands(parser.add_subparsers(dest="command", required=True))
    for action in sub.choices.values():
        action.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show a traceback when a command fails",
        )
    args = parser.parse_args(argv)
    try:
        _dispatch(args, command_attr="command")
        return 0
    except (PyRPMDError, OSError, ImportError, ValueError, RuntimeError, SyntaxError, TypeError) as exc:
        if getattr(args, "debug", False):
            raise
        print(f"pyrpmd.pesgen error: {exc}", file=sys.stderr)
        hint = missing_dependency_hint(exc)
        if hint:
            print(hint, file=sys.stderr)
        print("Use --debug for a traceback; use 'pyrpmd info' for environment details.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
