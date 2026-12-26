"""Local study index and measurements for the research report."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

PLANES = {"axial": "z", "coronal": "y", "sagittal": "x"}


def review_series(assets: Path, registry: dict[str, Any]) -> list[dict[str, Any]]:
    """Index available slice series without returning personal or simulated fields."""
    entries = []
    folders = {p.name: p for p in (assets / "slices").glob("BraTS-GLI-*") if p.is_dir()}
    for key in dict.fromkeys([*registry, *sorted(folders)]):
        case = registry.get(key, {})
        if case.get("uploaded") and not case.get("review_import"):
            continue
        base = case.get("slice_base")
        folder = assets.parent / base if base else folders.get(key)
        if not folder or not folder.is_dir():
            continue
        ranges = {}
        center = {}
        for plane, axis in PLANES.items():
            indices = {
                int(p.stem.split("_")[1])
                for p in folder.glob(f"{plane}_*.png")
                if re.fullmatch(rf"{plane}_\d+", p.stem)
            }
            if not indices:
                break
            preferred = case.get("centroid", {}).get(axis, (min(indices) + max(indices)) // 2)
            mid = min(indices, key=lambda value: abs(value - preferred))
            lo = hi = mid
            while lo - 1 in indices:
                lo -= 1
            while hi + 1 in indices:
                hi += 1
            ranges[axis] = [lo, hi]
            center[axis] = mid
        if len(center) != 3:
            continue
        paired = bool(base and not case.get("mask_only"))
        entries.append(
            {
                "id": key,
                "name": key.removeprefix("CASE-").removesuffix("-").replace("BRATS", "BraTS"),
                "paired": paired,
                "url": "/" + folder.relative_to(assets.parent).as_posix(),
                "center": center,
                "ranges": ranges,
                "imported": bool(case.get("review_import")),
                "maskOnly": bool(case.get("mask_only", key not in registry)),
            }
        )
    return entries


def mask_measurements(assets: Path, key: str) -> dict[str, Any] | None:
    """Read only an unambiguous predicted mask for the requested study."""
    if not re.fullmatch(r"BraTS-GLI-\d{5}-\d{3}", key):
        return None
    candidates = [assets / "nifti" / f"{key}_{suffix}.nii.gz" for suffix in ("pred", "pred_seg")]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        return None
    try:
        return _measure(found[0], found[0].stat().st_mtime_ns)
    except (ImportError, RuntimeError, ValueError, OSError):
        logging.getLogger(__name__).warning("Could not read the selected prediction mask")
        return None


@lru_cache(maxsize=32)
def _measure(path: Path, modified_ns: int) -> dict[str, Any] | None:
    """Count the mutually exclusive labels used by the stored prediction masks."""
    import numpy as np
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    data = sitk.GetArrayViewFromImage(image)
    spacing = image.GetSpacing()
    if (
        data.ndim != 3
        or data.dtype.kind not in "ui"
        or data.min() < 0
        or data.max() > 3
        or not all(np.isfinite(v) and v > 0 for v in spacing)
    ):
        return None
    counts = [int(np.count_nonzero(data == k)) for k in (1, 2, 3)]
    factor = float(np.prod(spacing)) / 1000
    ncr, ed, et = counts
    return {
        "source": "prediction",
        "assumed_mm": not image.HasMetaDataKey("xyzt_units")
        or (int(image.GetMetaData("xyzt_units")) & 7) == 0,
        "sections": {
            axis: int(np.argmax(np.count_nonzero(data, axis=other)))
            for axis, other in (("z", (1, 2)), ("y", (0, 2)), ("x", (0, 1)))
        },
        "dimensions": image.GetSize(),
        "spacing": spacing,
        "volumes_cm3": {
            "wt": (ncr + ed + et) * factor,
            "tc": (ncr + et) * factor,
            "ncr": ncr * factor,
            "ed": ed * factor,
            "et": et * factor,
        },
    }
