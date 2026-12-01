"""Built-in Genesis Block Library for STEM-EELS Workbench."""
from __future__ import annotations


def load_builtin_blocks() -> None:
    from . import (  # noqa: F401
        ingest_blocks,
        geometry_blocks,
        integrate_blocks,
        partition_blocks,
        spectral_blocks,
        advisor_blocks,
    )
