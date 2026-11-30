"""Safe, non-Pickle persistence and export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gvls.io.checkpoint import (
        CheckpointMetadata,
        CheckpointPayload,
        CheckpointRecord,
        CheckpointStore,
        LoadedCheckpoint,
    )

__all__ = [
    "CheckpointMetadata",
    "CheckpointPayload",
    "CheckpointRecord",
    "CheckpointStore",
    "LoadedCheckpoint",
]


def __getattr__(name: str) -> Any:
    """Load Torch-dependent checkpoint contracts only when explicitly requested."""

    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from gvls.io import checkpoint

    return getattr(checkpoint, name)
