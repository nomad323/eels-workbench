"""Realistic synthetic STEM-EELS + HAADF dataset generator following the exact 3-class naming rule."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def ensure_demo_datasets(data_dir: str | Path) -> Path:
    """Create 3 paired synchronized datasets (`131`, `132`, `137`) if `data_dir` is empty."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob("*.npy")):
        return folder

    rng = np.random.default_rng(20261201)

    # --- Dataset 131: Sequence Synchronized EELS 131 + HAADF 131 (Oxide Interface with Scanline Drift!) ---
    ny, nx, ne = 36, 48, 320
    e_offset, e_scale = 400.0, 0.5  # 400 .. 560 eV (covers Ti-L2,3 ~458/464 eV and O-K ~532 eV!)
    e_axis = e_offset + np.arange(ne) * e_scale

    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    # Deliberate per-row horizontal scanline jitter so HAADF row alignment visibly straightens the interface!
    true_jitter = 3.2 * np.sin(np.arange(ny) * 0.45) + rng.normal(0.0, 1.1, size=ny)
    x_jittered = xx - true_jitter[:, None]

    # Sharp heterostructure interface around x=22 + bright nanocluster near (18, 34)
    interface_step = 0.5 * (1.0 + np.tanh((x_jittered - 21.0) / 2.2))
    cluster = np.exp(-(((yy - 18.0) / 5.5) ** 2 + ((x_jittered - 34.0) / 5.5) ** 2))
    haadf_131 = 120.0 + 180.0 * interface_step + 140.0 * cluster + rng.normal(0.0, 6.0, size=(ny, nx))

    # Build physical 3D EELS cube: Power-law background + Ti L3/L2 white lines + O K-edge
    bg_base = 4200.0 * ((e_axis / 400.0) ** (-3.35))
    ti_l3 = np.exp(-0.5 * ((e_axis - 458.5) / 1.4) ** 2)
    ti_l2 = 0.82 * np.exp(-0.5 * ((e_axis - 463.8) / 1.6) ** 2)
    ti_step = 0.25 * (1.0 + np.tanh((e_axis - 458.0) / 3.0))
    ti_sig = 190.0 * (ti_l3 + ti_l2 + ti_step)

    # Valence shift in cluster region (-1.1 eV chemical shift!)
    ti_cluster = 240.0 * (
        np.exp(-0.5 * ((e_axis - 457.3) / 1.5) ** 2)
        + 0.65 * np.exp(-0.5 * ((e_axis - 462.6) / 1.6) ** 2)
    )
    ok_sig = 135.0 * (
        np.exp(-0.5 * ((e_axis - 532.0) / 2.4) ** 2)
        + 0.45 * np.exp(-0.5 * ((e_axis - 541.0) / 4.0) ** 2)
        + 0.30 * (1.0 + np.tanh((e_axis - 531.0) / 3.5))
    )

    eels_131 = (
        bg_base[None, None, :] * (0.85 + 0.3 * interface_step[:, :, None])
        + (1.0 - 0.65 * interface_step[:, :, None]) * ti_sig[None, None, :]
        + cluster[:, :, None] * ti_cluster[None, None, :]
        + (0.5 + 0.5 * interface_step[:, :, None]) * ok_sig[None, None, :]
        + rng.normal(0.0, 8.5, size=(ny, nx, ne))
    )
    eels_131 = np.maximum(eels_131, 1.0).astype(np.float32)

    _write_pair(
        folder,
        mode="Sequence",
        acq_id=131,
        modality="EELS",
        eels_arr=eels_131,
        eels_cals=[
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": e_offset, "scale": e_scale, "units": "eV"},
        ],
        haadf_arr=haadf_131.astype(np.float32),
        haadf_cals=[
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
        ],
        title="STO/BTO Heterointerface Core-Loss #131",
    )

    # --- Dataset 132: Sequence Synchronized EELS 132 + HAADF 132 (Twin sample for Batch PPT test!) ---
    jitter_132 = -2.6 * np.cos(np.arange(ny) * 0.38) + rng.normal(0.0, 0.9, size=ny)
    xj2 = xx - jitter_132[:, None]
    step2 = 0.5 * (1.0 + np.tanh((xj2 - 26.0) / 2.5))
    ring2 = np.exp(-(((yy - 16.0) / 7.0) ** 2 + ((xj2 - 15.0) / 7.0) ** 2))
    haadf_132 = 110.0 + 210.0 * step2 + 125.0 * ring2 + rng.normal(0.0, 5.5, size=(ny, nx))
    eels_132 = (
        bg_base[None, None, :] * (0.9 + 0.25 * step2[:, :, None])
        + (0.4 + 0.6 * ring2[:, :, None]) * ti_sig[None, None, :] * 1.15
        + step2[:, :, None] * ok_sig[None, None, :] * 1.25
        + rng.normal(0.0, 8.0, size=(ny, nx, ne))
    )
    _write_pair(
        folder,
        mode="Sequence",
        acq_id=132,
        modality="EELS",
        eels_arr=np.maximum(eels_132, 1.0).astype(np.float32),
        eels_cals=[
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": e_offset, "scale": e_scale, "units": "eV"},
        ],
        haadf_arr=haadf_132.astype(np.float32),
        haadf_cals=[
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
            {"offset": 0.0, "scale": 0.25, "units": "nm"},
        ],
        title="STO/BTO Annealed Sample #132",
    )

    # --- Dataset 137: Sequence Synchronized EELS Image 137 + HAADF 137 (4D Momentum-Resolved E-q-z!) ---
    nz, nq, ne_vib = 20, 40, 240
    e_vib = -40.0 + np.arange(ne_vib) * 1.0  # -40 .. +199 meV!
    zz = np.arange(nz)[:, None, None]
    qq = np.linspace(-1.0, 1.0, nq)[None, :, None]
    ee = e_vib[None, None, :]

    # Slight ZLP drift across z so ZLP alignment block shines
    z_drift = 2.2 * np.sin(np.arange(nz) * 0.4)[:, None, None]
    zlp_tail = 8500.0 * (1.0 + ((ee - z_drift) / 6.5) ** 2) ** (-2.1)
    # Acoustic + optical phonon dispersion curves along momentum q!
    omega_ac = 28.0 + 38.0 * np.abs(np.sin(qq * np.pi))
    omega_op = 88.0 - 14.0 * np.cos(qq * np.pi)
    phonon_loss = 42.0 * np.exp(-0.5 * ((ee - omega_ac) / 5.5) ** 2) + 28.0 * np.exp(-0.5 * ((ee - omega_op) / 6.0) ** 2)
    eels_img_137 = (zlp_tail + phonon_loss * (1.0 + 0.02 * zz) + 8.0 + rng.normal(0.0, 3.2, size=(nz, nq, ne_vib))).astype(np.float32)
    haadf_137 = (200.0 + 80.0 * np.tanh((np.arange(nz)[:, None] - 10.0) / 2.5) + rng.normal(0.0, 4.0, size=(nz, 32))).astype(np.float32)

    _write_pair(
        folder,
        mode="Sequence",
        acq_id=137,
        modality="EELS Image",
        eels_arr=np.maximum(eels_img_137, 0.5),
        eels_cals=[
            {"offset": 0.0, "scale": 0.5, "units": "nm"},
            {"offset": -20.0, "scale": 1.0, "units": "ch"},
            {"offset": -40.0, "scale": 1.0, "units": "meV"},
        ],
        haadf_arr=haadf_137,
        haadf_cals=[
            {"offset": 0.0, "scale": 0.5, "units": "nm"},
            {"offset": 0.0, "scale": 0.5, "units": "nm"},
        ],
        title="AlGaN Momentum-Resolved Vibrational 4D-EELS #137",
    )

    return folder


def _write_pair(
    folder: Path,
    *,
    mode: str,
    acq_id: int,
    modality: str,
    eels_arr: np.ndarray,
    eels_cals: list[dict],
    haadf_arr: np.ndarray,
    haadf_cals: list[dict],
    title: str,
) -> None:
    eels_stem = f"{mode} Synchronized {modality} {acq_id}"
    haadf_stem = f"{mode} Synchronized HAADF {acq_id}"

    np.save(folder / f"{eels_stem}.npy", eels_arr, allow_pickle=False)
    (folder / f"{eels_stem}.json").write_text(
        json.dumps(
            {
                "title": title,
                "is_sequence": False,
                "dimensional_calibrations": eels_cals,
                "metadata": {"hardware_source": {"high_tension_v": 60000, "exposure_ms": 25.0}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    np.save(folder / f"{haadf_stem}.npy", haadf_arr, allow_pickle=False)
    (folder / f"{haadf_stem}.json").write_text(
        json.dumps(
            {
                "title": f"{title} (Synchronized HAADF)",
                "is_sequence": False,
                "dimensional_calibrations": haadf_cals,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
