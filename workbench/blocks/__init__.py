"""Explicit built-in catalog. Importing an operator never mutates the registry."""
from functools import cache
from importlib import import_module

# Installation order is also drawer order. Only reviewed fits get q-scoping,
# raw-input retention, fit/residual previews and whole-field fit exports.
_SCRATCH = (
    "frame_stack", "spatial_crop", "spatial_pooling", "eels_image_clip", "eels_image_partition",
    "q_core_band", "q_balance_scan", "spectrum_stitch", "logratio_thickness", "spectrum_normalize",
    "partition_area", "export_sink", "ingest_zlp_reference",
)
_SCRATCH_FITS = (
    "zlp_fit", "zlp_vacuum", "zlp_toolbox_pearson", "zlp_exppoly2", "zlp_exppoly3", "zlp_exppoly4",
    "zlp_power", "zlp_exp2",
)
FIT_BLOCKS = frozenset(("powerlaw_background", "pearson_background", *_SCRATCH_FITS))


def catalog_blocks():
    """Keep old identifiers for replay, but offer only the unified ZLP block."""
    from ..block_spec import BLOCK_REGISTRY
    from ..zlp_models import LEGACY
    return (block for key, block in BLOCK_REGISTRY.items() if key not in LEGACY)


@cache
def _definitions():
    from . import advisor_blocks, geometry_blocks, ingest_blocks, integrate_blocks, partition_blocks, spectral_blocks
    from ..background_scope import with_background_scope

    definitions = [
        ingest_blocks.INGEST_SYNCHRONIZED, geometry_blocks.HAADF_ROW_ALIGN, geometry_blocks.ZLP_ENERGY_ALIGN,
        integrate_blocks.EELS_SPATIAL_INTEGRATE, integrate_blocks.ENERGY_WINDOW_MAP,
        partition_blocks.AUTO_PARTITION, partition_blocks.CROSS_BRANCH_COMPARE,
        spectral_blocks.POWERLAW_BACKGROUND, spectral_blocks.PEARSON_BACKGROUND, spectral_blocks.FOURIER_KK_TRANSFORM,
        advisor_blocks.AI_WINDOW_ADVISOR,
    ]
    for name in (*_SCRATCH, *_SCRATCH_FITS):
        definition = import_module(f"..scratch_blocks.{name}", __package__).BLOCK_SPEC
        if definition.block_id != name:
            raise ValueError(f"积木 ID 与清单不一致: {name}")
        definitions.append(definition)
    return tuple(with_background_scope(d) if d.block_id in FIT_BLOCKS else d for d in definitions)


def load_builtin_blocks() -> None:
    """Install the same definitions even after an earlier import or registry reset."""
    from ..block_spec import register_block
    for definition in _definitions():
        register_block(definition)
