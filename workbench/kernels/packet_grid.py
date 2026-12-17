"""Named spatial grids and synchronized transforms shared by packet operators."""
import numpy as np

SPATIAL = ("y", "x", "z")


def integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 须为整数")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{name} 须为整数") from None
    if not np.isfinite(number) or not number.is_integer() or number < minimum:
        raise ValueError(f"{name} 须为不小于 {minimum} 的整数")
    return int(number)


def companion_axes(pkt, array, name):
    # Supported named grids, including frame-resolved HAADF and q-resolved masks.
    if array.ndim == 0 and not any(a in SPATIAL for a in pkt.axes):
        return []  # position-integrated scalar companion, not a spatial image
    candidates = [[a for a in pkt.axes if a not in ("E", "q")],
                  [a for a in pkt.axes if a != "E"],
                  [a for a in pkt.axes if a in SPATIAL]]
    if "y" in pkt.axes and "x" in pkt.axes:
        candidates.append(["y", "x"])
    for axes in candidates:
        if axes and tuple(pkt.data.shape[pkt.axes.index(a)] for a in axes) == array.shape:
            return axes
    raise ValueError(f"{name} 与当前命名空间网格不匹配；不能伪同步裁剪/合并像素")


def transform_companions(pkt, transform):
    haadf = None if pkt.haadf is None else transform(pkt.haadf, companion_axes(pkt, pkt.haadf, "HAADF"), False)
    masks = {name: transform(np.asarray(mask, dtype=bool), companion_axes(pkt, mask, f"掩膜 {name}"), True)
             for name, mask in pkt.masks.items()}
    background = None
    if pkt.background is not None:
        if pkt.background.shape != pkt.data.shape:
            raise ValueError("背景与主科学数组网格不匹配")
        background = transform(pkt.background, pkt.axes, False)
    return haadf, masks, background


def transformed_meta(pkt):
    # Derived upstream diagnostics are not recalculated by a spatial operator.
    # Keep calibration origins (used to map HAADF coordinates), source role and
    # energy-zero flags; do not pass stale grid arrays/means to downstream tools.
    excluded = ("partition_", "zlp_shift", "zlp_valid", "zlp_good", "zlp_binding",
                "before_mean", "zlp_after_mean", "aligned_", "row_shifts", "area_mask", "window_editor", "zlp_fit", "toolbox_zlp")
    return {key: value for key, value in pkt.meta.items() if not key.startswith(excluded)}
