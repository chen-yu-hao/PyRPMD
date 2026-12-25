"""Compatibility re-export of PIMD checkpoint readers."""
from __future__ import annotations

from ..workflows.pimd_checkpoint import (  # noqa: F401
    CheckpointError,
    LEGACY_KINDS,
    TORCH_KIND,
    inspect_pimd_checkpoint,
    legacy_info,
    main,
    migrate_legacy_checkpoint,
    native_info,
    saved_run,
    torch_info,
)

pimd_checkpoint_info = inspect_pimd_checkpoint
read_pimd_checkpoint = inspect_pimd_checkpoint
_LEGACY_KINDS = LEGACY_KINDS
_TORCH_KIND = TORCH_KIND
_legacy_info = legacy_info
_native_info = native_info
_saved_run = saved_run
_torch_info = torch_info
