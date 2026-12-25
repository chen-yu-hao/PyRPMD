"""CLI entrypoint for ``python -m pyrpmd.pesgen``."""
from .cli import main, register_parser

__all__ = ["main", "register_parser"]

if __name__ == "__main__":
    raise SystemExit(main())
