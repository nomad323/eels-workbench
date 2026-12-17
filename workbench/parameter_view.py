"""Project block-local controls onto a known input grid. Never modify recipe parameters.

Graph-dependent selectors (references, datasets and export slots) are filled by
the engine afterwards. A released parent may have only axes, coords and shape.
"""
from .background_scope import MODE, RANGES, SEGMENTED
from .blocks import FIT_BLOCKS
from .image_lines import LINE_BLOCKS, selected_axis
from .zlp_models import UNIFIED

_REGISTRATION = {"frame_stack", "eels_spatial_integrate", "spatial_pooling", "auto_partition"}
_TIME = {"reference_frame", "spatial_align_axes", "max_shift"}
_VOIGT = {"zlp_q_mode", "zlp_bf_fraction", "zlp_fit_fwhm_factor", "zlp_auto_desaturate",
          "zlp_sat_threshold", "zlp_min_r2", "zlp_q_smile_deg", "zlp_ncc_fallback"}
_NCC = {"zlp_min_ncc", "zlp_shared_ncc"}


def _registration_hidden(block, name, values, parent):
    stack = block == "frame_stack"
    directions = values.get("spatial_align_axes", "both")
    if stack and name == "max_shift":
        return directions == "none"
    if stack and name in ("x_drift_direction", "y_drift_direction"):
        axis = name[0]
        # Leave a conflicting value visible so it can be reset after switching axes.
        return values.get(name, "free") == "free" and (
            directions not in ("both", axis) or (parent is not None and axis not in parent.axes))
    temporal = not stack and name in _TIME
    if not (temporal or name.startswith("zlp_") or name == "q_max_shift_ch"):
        return False
    enabled = values.get("align_zlp", True) if stack else values.get("register_members")
    if not enabled or (temporal and parent is not None and "t" not in parent.axes):
        return True
    method = values.get("zlp_method", "voigt_mle")
    return ((method == "cross_correlation" and name in _VOIGT)
            or (method == "voigt_mle" and name in _NCC and not values.get("zlp_ncc_fallback")))


def _source_hidden(name, output):
    if "E" not in output.axes and name in ("spectrum_scale", "override_dispersion"):
        return True
    key = {"dm4_dataset": "source_format", "haadf_dm4_dataset": "haadf_source_format"}.get(name)
    return key and (output.meta.get(key) != "dm4" or (name == "haadf_dm4_dataset" and output.modality == "HAADF"))


def _adapt_spatial_limit(spec, parent):
    axis, _, control = spec["name"].partition("_")
    if axis not in ("x", "y", "z") or control not in ("start", "stop", "factor"):
        return
    if axis not in parent.axes:
        spec["kind"] = "hidden"
        return
    length = parent.data.shape[parent.axes.index(axis)]
    spec["max_val"] = length - 1 if control == "start" else length
    if axis == "z" and "x" not in parent.axes:
        spec["label"] = spec["label"].replace("z", "x", 1)


def local_controls(definition, specs, values, parent, output):
    """Yield display copies. `values` is the detached UI dictionary, not node.params."""
    block = definition.block_id
    source = parent if parent is not None else output
    for base in specs:
        spec = dict(base)
        name = spec["name"]
        if block == UNIFIED:
            from .zlp_controls import present
            if not present(spec, values):
                continue
            if name == 'pearson_by_q' and source is not None and 'q' not in source.axes:
                continue
        if block in FIT_BLOCKS:
            segmented = values.get(MODE) == SEGMENTED
            if not segmented and (name == RANGES or name == MODE and source is not None and "q" not in source.axes):
                spec["kind"] = "hidden"
        if definition.is_root and output is not None and _source_hidden(name, output):
            spec["kind"] = "hidden"
        if block == "zlp_energy_align":
            reference = bool(values.get("ref_node_id"))
            if name in ("search_lo_pct", "search_hi_pct") and (reference or values.get("alignment_mode") == "binding"):
                spec["kind"] = "hidden"
            if name in ("reference_search_lo_pct", "reference_search_hi_pct"):
                if reference:
                    spec["advanced"] = False
                else:
                    spec["kind"] = "hidden"
        if block in LINE_BLOCKS and name == "line_axis" and parent is not None:
            spec["options"] = [dict(value=a, label=a) for a in parent.axes]
            if not values["line_axis"] and "E" in parent.axes:
                values["line_axis"] = selected_axis(parent.axes, values)
        if block in _REGISTRATION:
            if _registration_hidden(block, name, values, parent):
                spec["kind"] = "hidden"
            if name == "reference_frame" and parent is not None and "t" in parent.axes:
                spec["max_val"] = parent.data.shape[parent.axes.index("t")] - 1
        if block in ("spatial_crop", "spatial_pooling") and parent is not None:
            _adapt_spatial_limit(spec, parent)
        if block == "auto_partition" and name == "direction" and not values.get("one_direction"):
            spec["kind"] = "hidden"
        if block == "spectrum_stitch":
            manual = values.get("stitch_mode") == "manual"
            if (manual and name in ("search_ev", "shift_trials", "min_pairs")) or (not manual and name in ("gain", "shift_ev", "join_pct")):
                spec["kind"] = "hidden"
        yield spec
