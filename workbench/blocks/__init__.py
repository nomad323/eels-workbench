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
    from ..block_spec import register_block
    from ..background_scope import register_background
    from ..scratch_blocks.spatial_crop import BLOCK_SPEC as crop
    from ..scratch_blocks.spatial_pooling import BLOCK_SPEC as pooling
    from ..scratch_blocks.frame_stack import BLOCK_SPEC as stack
    register_block(stack)
    register_block(crop)
    register_block(pooling)
    from ..scratch_blocks import eels_image_clip, eels_image_partition
    register_block(eels_image_clip.BLOCK_SPEC)
    register_block(eels_image_partition.BLOCK_SPEC)
    from ..scratch_blocks.q_balance_scan import BLOCK_SPEC as q_balance_scan
    register_block(q_balance_scan)
    from ..scratch_blocks import spectrum_stitch, logratio_thickness, spectrum_normalize
    for module in (spectrum_stitch, logratio_thickness, spectrum_normalize):
        register_block(module.BLOCK_SPEC)
    from ..scratch_blocks.partition_area import BLOCK_SPEC as area
    from ..scratch_blocks.export_sink import BLOCK_SPEC as output
    register_block(area)
    register_block(output)
    from ..scratch_blocks.ingest_zlp_reference import BLOCK_SPEC as reference
    register_block(reference)
    from ..scratch_blocks.zlp_vacuum import BLOCK_SPEC as vacuum
    register_background(vacuum)
    from ..scratch_blocks import (zlp_toolbox_pearson, zlp_exppoly2, zlp_exppoly3,
                                  zlp_exppoly4, zlp_power, zlp_exp2)
    for module in (zlp_toolbox_pearson, zlp_exppoly2, zlp_exppoly3, zlp_exppoly4, zlp_power, zlp_exp2):
        register_background(module.BLOCK_SPEC)
