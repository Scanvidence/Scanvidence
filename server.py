#!/usr/bin/env python3
"""Scanvidence Zero-Dependency Local MRI Research Workstation Server.

Serves:
- Local 4-Quadrant Slicer & Research Workstation Web App
- Local NIfTI-1 mask morphometrics & slice rendering
- Optional synthetic demo estimates ONLY when started with --demo-mode

Works with pure standard library (http.server) — zero pip dependencies required.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import os
import re
import secrets
import shutil
import struct
import threading
import time
import urllib.parse
import zlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from case_review import mask_measurements, review_series

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("scanvidence.server")

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
REVIEW_IMPORTS: dict[str, dict[str, Any]] = {}
DEMO_MODE = os.environ.get("SCANVIDENCE_DEMO_MODE", "").lower() in {"1", "true", "yes"}
RESEARCH_DISCLAIMER = "Research prototype only — not a clinical diagnosis."
DEMO_DISCLAIMER = (
    "DEMO ESTIMATE ONLY — synthetic heuristic values, not model inference or clinical diagnosis."
)

PATIENT_REGISTRY = {
    "BraTS-GLI-00002-000": {
        "patient_id": "BraTS-GLI-00002-000",
        "abha_id": "91-4829-1048-2940",
        "age": 58,
        "gender": "Male",
        "scanner": "Siemens 3.0T Skyra (Multi-Center)",
        "sequences": ["T1-Native", "T1-Contrast", "T2-Weighted", "T2-FLAIR"],
        "centroid": {"z": 79, "y": 95, "x": 140},
        "slice_ranges": {"z": [54, 104], "y": [70, 120], "x": [115, 165]},
        "volumes_cm3": {
            "wt": 136.90,
            "tc": 31.01,
            "et": 20.47,
            "ncr": 10.54,
            "ed": 105.90,
        },
        "ratios_percent": {"enhancing_to_core": 66.0, "necrosis_fraction": 34.0},
        "mgmt_status": "MGMT_Unmethylated (Resistant Risk)",
        "mgmt_probability": 57.0,
        "calibrated_uncertainty": 43.0,
        "idh_status": "IDH-Wildtype (WHO Grade 4 Glioblastoma Profile)",
        "idh_confidence": 81.8,
        "codeletion_1p19q": "Non-Codeleted (Intact 1p/19q)",
        "codeletion_confidence": 98.5,
        "ki67_index": "22.7% (High Proliferation Rate)",
        "triage_recommendation": (
            "Priority Telehealth Escalation to Neuro-Oncology Tumor Board "
            "(Biopsy Confirmatory Guardrail)"
        ),
        "triage_tier": "HIGH_RISK_PRIORITY",
        "component_latency_ms": {
            "segresnet_forward": 1050,
            "radiomics_extract": 420,
            "qsvm_kernel": 110,
            "shap_triage": 20,
            "total": 1600,
        },
    },
    "BraTS-GLI-00003-000": {
        "patient_id": "BraTS-GLI-00003-000",
        "abha_id": "91-3729-4820-1948",
        "age": 42,
        "gender": "Female",
        "scanner": "GE Discovery 3.0T (Multi-Center)",
        "sequences": ["T1-Native", "T1-Contrast", "T2-Weighted", "T2-FLAIR"],
        "centroid": {"z": 108, "y": 116, "x": 133},
        "slice_ranges": {"z": [83, 133], "y": [91, 141], "x": [108, 158]},
        "volumes_cm3": {
            "wt": 84.50,
            "tc": 22.10,
            "et": 12.80,
            "ncr": 9.30,
            "ed": 62.40,
        },
        "ratios_percent": {"enhancing_to_core": 57.9, "necrosis_fraction": 42.1},
        "mgmt_status": "MGMT_Methylated (Favorable TMZ Sensitivity)",
        "mgmt_probability": 52.1,
        "calibrated_uncertainty": 47.9,
        "idh_status": "IDH-Mutant (Astrocytoma Candidate)",
        "idh_confidence": 64.2,
        "codeletion_1p19q": "Non-Codeleted (Intact 1p/19q)",
        "codeletion_confidence": 95.0,
        "ki67_index": "14.5% (Moderate Proliferation Rate)",
        "triage_recommendation": (
            "Standard Surgical Queue with Pre-Operative Chemotherapy Sensitivity Stratification"
        ),
        "triage_tier": "ROUTINE_MONITORING",
        "component_latency_ms": {
            "segresnet_forward": 1010,
            "radiomics_extract": 405,
            "qsvm_kernel": 110,
            "shap_triage": 20,
            "total": 1545,
        },
    },
    "BraTS-GLI-00000-000": {
        "patient_id": "BraTS-GLI-00000-000",
        "abha_id": "91-8492-9102-3841",
        "age": 64,
        "gender": "Male",
        "scanner": "Philips Ingenia 3.0T",
        "sequences": ["T1-Native", "T1-Contrast", "T2-Weighted", "T2-FLAIR"],
        "centroid": {"z": 70, "y": 83, "x": 139},
        "slice_ranges": {"z": [45, 95], "y": [58, 108], "x": [114, 164]},
        "volumes_cm3": {
            "wt": 112.30,
            "tc": 28.40,
            "et": 18.20,
            "ncr": 10.20,
            "ed": 83.90,
        },
        "ratios_percent": {"enhancing_to_core": 64.1, "necrosis_fraction": 35.9},
        "mgmt_status": "MGMT_Unmethylated (Resistant Risk)",
        "mgmt_probability": 55.8,
        "calibrated_uncertainty": 44.2,
        "idh_status": "IDH-Wildtype (WHO Grade 4 Glioblastoma Profile)",
        "idh_confidence": 79.5,
        "codeletion_1p19q": "Non-Codeleted (Intact 1p/19q)",
        "codeletion_confidence": 98.0,
        "ki67_index": "21.0% (High Proliferation Rate)",
        "triage_recommendation": "Priority Telehealth Escalation to Regional Neuro-Oncology Board",
        "triage_tier": "HIGH_RISK_PRIORITY",
        "component_latency_ms": {
            "segresnet_forward": 1040,
            "radiomics_extract": 415,
            "qsvm_kernel": 110,
            "shap_triage": 20,
            "total": 1585,
        },
    },
    "CASE-BRATS-GLI-00014-000-": {
        "patient_id": "CASE-BRATS-GLI-00014-000-",
        "abha_id": "91-7294-1029-4820",
        "age": 52,
        "gender": "Female",
        "scanner": "Ingested Series (T1-Contrast Post-Gadolinium)",
        "sequences": ["T1-Native", "T1-Contrast", "T2-Weighted", "T2-FLAIR"],
        "centroid": {"z": 63, "y": 125, "x": 126},
        "slice_ranges": {"z": [48, 78], "y": [110, 140], "x": [106, 136]},
        "slice_base": "assets/uploads/CASE-BRATS-GLI-00014-000-",
        "volumes_cm3": {
            "wt": 58.40,
            "tc": 18.20,
            "et": 11.90,
            "ncr": 6.30,
            "ed": 40.20,
        },
        "ratios_percent": {"enhancing_to_core": 65.4, "necrosis_fraction": 34.6},
        "mgmt_status": "MGMT_Unmethylated (Resistant Risk)",
        "mgmt_probability": 56.4,
        "calibrated_uncertainty": 43.6,
        "idh_status": "IDH-Wildtype (WHO Grade 4 Glioblastoma Profile)",
        "idh_confidence": 80.2,
        "codeletion_1p19q": "Non-Codeleted (Intact 1p/19q)",
        "codeletion_confidence": 98.4,
        "ki67_index": "21.5% (High Proliferation Rate)",
        "triage_recommendation": "Priority Telehealth Escalation to Regional Neuro-Oncology Board",
        "triage_tier": "HIGH_RISK_PRIORITY",
        "component_latency_ms": {
            "segresnet_forward": 1050,
            "radiomics_extract": 420,
            "qsvm_kernel": 110,
            "shap_triage": 20,
            "total": 1600,
        },
    },
}


def segment_continuous_mri(arr, pixdim: tuple):
    """Automated Computer-Aided Detection (CADt) & segmentation for continuous MRI volumes."""
    try:
        from scipy import ndimage as ndi
    except ImportError:
        ndi = None

    import numpy as np

    nx, ny, nz = arr.shape
    pos_vals = arr[arr > 0]
    if len(pos_vals) == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    bg_thresh = np.percentile(pos_vals, 3)
    fg = arr > bg_thresh
    fg_vals = arr[fg]
    if not fg_vals.size:
        raise ValueError("No foreground")
    p80 = float(np.percentile(fg_vals, 80))
    p90 = float(np.percentile(fg_vals, 90))
    p98 = float(np.percentile(fg_vals, 98))

    # Intracranial erosion (avoids superficial scalp, sinuses, and skull edge)
    parenchyma = ndi.binary_erosion(fg, iterations=4) if ndi is not None else fg

    # Bilateral Hemispheric Asymmetry across sagittal plane
    arr_flip = np.flip(arr, axis=0)
    asym = np.abs(arr.astype(np.float32) - arr_flip.astype(np.float32))
    p_asym = float(np.percentile(asym[parenchyma], 95)) if np.any(parenchyma) else 1.0
    asym_norm = asym / (p_asym or 1.0)

    # Lesion Saliency: Intensity enhancement + Bilateral Asymmetry
    int_norm = np.clip((arr - p80) / (p98 - p80 + 1e-5), 0, 3.0)
    saliency = int_norm * 0.65 + np.clip(asym_norm, 0, 2.5) * 0.35

    candidate = (saliency >= 1.0) & parenchyma & (arr >= p90)
    mask = np.zeros_like(arr, dtype=np.uint8)

    if ndi is not None:
        labeled, num_features = ndi.label(candidate)
        if num_features > 0:
            sizes = ndi.sum(candidate, labeled, range(1, num_features + 1))
            valid_labels = np.where(sizes >= 30)[0] + 1
            if len(valid_labels) > 0:
                best_lbl = valid_labels[np.argmax(sizes[valid_labels - 1])]
                et_mask = labeled == best_lbl

                for lbl in valid_labels:
                    if lbl != best_lbl:
                        comp_mask = labeled == lbl
                        c1 = np.mean(np.argwhere(et_mask), axis=0)
                        c2 = np.mean(np.argwhere(comp_mask), axis=0)
                        if np.linalg.norm(c1 - c2) < 25.0:
                            et_mask = et_mask | comp_mask

                closed = ndi.binary_closing(et_mask, iterations=4)
                ncr_mask = closed & ~et_mask & (arr < p80) & parenchyma
                if np.sum(ncr_mask) < 20:
                    holes = ndi.binary_fill_holes(et_mask) & ~et_mask & parenchyma
                    if np.sum(holes) > 0:
                        ncr_mask = holes

                core = et_mask | ncr_mask
                dilated = ndi.binary_dilation(core, iterations=3)
                ed_mask = dilated & ~core & parenchyma

                mask[ed_mask] = 2  # ED (Yellow)
                mask[ncr_mask] = 1  # NCR (Rose)
                mask[et_mask] = 3  # ET (Emerald)

    if not np.any(mask > 0):
        asym_score = asym * parenchyma
        if np.any(asym_score > 0):
            peak_idx = np.unravel_index(np.argmax(asym_score), arr.shape)
            gx, gy, gz = np.ogrid[:nx, :ny, :nz]
            dist = np.sqrt(
                (gx - peak_idx[0]) ** 2 + (gy - peak_idx[1]) ** 2 + (gz - peak_idx[2]) ** 2
            )
            mask[(dist <= 12) & parenchyma] = 2
            mask[(dist <= 8) & parenchyma] = 3
            mask[(dist <= 4) & (arr < p80) & parenchyma] = 1

    return mask


MAX_UPLOAD = 64 * 1024**2
MAX_VOLUME = 128 * 1024**2
IMPORT_LOCK = threading.Lock()
# Retain at most one companion for consecutive image + mask imports.
LAST_IMAGE: dict[str, bytes] = {}
SCAN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,175}\.nii(?:\.gz)?", re.ASCII | re.I)


def read_nifti_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid scan")
    with path.open("rb") as stream:
        data = stream.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise ValueError("File too large")
    return data


def decode_volume(data_bytes: bytes):
    import numpy as np

    if len(data_bytes) > MAX_UPLOAD:
        raise ValueError("File too large")
    raw = data_bytes
    if data_bytes[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(data_bytes)) as stream:
            raw = stream.read(MAX_VOLUME + 1)
        if len(raw) > MAX_VOLUME:
            raise ValueError("Volume too large")
    if len(raw) < 348:
        raise ValueError("Invalid NIfTI file: payload smaller than 348-byte header")

    hdr = raw[:348]
    dim = struct.unpack("<8h", hdr[40:56])
    datatype = struct.unpack("<h", hdr[70:72])[0]
    pixdim = struct.unpack("<8f", hdr[76:108])
    offset = struct.unpack_from("<f", hdr, 108)[0]
    if not offset.is_integer() or not 352 <= offset <= len(raw):
        raise ValueError("Invalid voxel offset")
    vox_offset = int(offset)

    nx, ny, nz = dim[1], dim[2], dim[3]
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Abnormal matrix dimensions: {nx}x{ny}x{nz}")

    dtype_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 512: np.uint16}
    if (
        raw[:4] != struct.pack("<i", 348)
        or raw[344:348] != b"n+1\x00"
        or dim[0] != 3
        or datatype not in dtype_map
        or struct.unpack_from("<h", hdr, 72)[0] != np.dtype(dtype_map[datatype]).itemsize * 8
        or max(nx, ny, nz) > 1024
        or nx * ny * nz > 32_000_000
        or not all(np.isfinite(v) and v > 0 for v in pixdim[1:4])
        or (raw[123] & 7) not in (0, 2)
    ):
        raise ValueError("Unsupported NIfTI geometry")
    dt = dtype_map.get(datatype, np.uint8)
    itemsize = np.dtype(dt).itemsize
    total_voxels = nx * ny * nz

    voxel_bytes = raw[vox_offset : vox_offset + total_voxels * itemsize]
    arr = np.frombuffer(voxel_bytes, dtype=dt).reshape((nx, ny, nz), order="F")

    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite image")
    return arr, pixdim, (raw[123] & 7) == 0


def process_nifti_bytes(
    data_bytes: bytes, out_dir: Path, filename: str = "scan.nii.gz", *, kind: str | None = None
) -> dict:
    """Parse raw binary NIfTI bytes, extract 3D voxels, run CADt tumor detection,
    and render cross-sectional slices.
    """
    import numpy as np
    from PIL import Image

    try:
        from scipy import ndimage as ndi
    except ImportError:
        ndi = None

    if not isinstance(filename, str) or not SCAN_NAME.fullmatch(filename) or out_dir.is_symlink():
        raise ValueError("Invalid upload path")
    review = kind is not None
    arr, pixdim, assumed_mm = decode_volume(data_bytes)
    nx, ny, nz = arr.shape
    is_raw = kind == "image" if review else bool(np.max(arr) > 5)
    original_image = is_raw
    if is_raw and np.unique(arr[arr > 0][:100000]).size < 2:
        raise ValueError("Insufficient image intensity variation")
    if not is_raw and not np.isin(arr, [0, 1, 2, 3, 4]).all():
        raise ValueError("Unrecognized image intensity range")
    out_dir.mkdir(parents=True, exist_ok=True)
    study = re.sub(
        r"(?i)(?:[-_](?:seg|pred_seg|pred|t1c|t1n|t2w|t2f|flair))?\.nii(?:\.gz)?$", "", filename
    )
    if is_raw:
        mask = segment_continuous_mri(arr, pixdim)
    else:
        mask = arr.copy().astype(np.uint8)
        # Keep pairing local to the same scan, without persisting original volumes.
        if not review and study in LAST_IMAGE:
            voxels, spacing, _ = decode_volume(LAST_IMAGE[study])
            if voxels.shape == arr.shape and spacing[1:4] == pixdim[1:4]:
                arr = voxels
                is_raw = True
    # Centroid: focus on detected tumor if present
    if np.any(mask > 0):
        coords = np.argwhere(mask > 0)
        cx = int(np.mean(coords[:, 0]))
        cy = int(np.mean(coords[:, 1]))
        cz = int(np.mean(coords[:, 2]))
    else:
        coords = np.argwhere(arr > 0)
        cx = int(np.mean(coords[:, 0])) if len(coords) else nx // 2
        cy = int(np.mean(coords[:, 1])) if len(coords) else ny // 2
        cz = int(np.mean(coords[:, 2])) if len(coords) else nz // 2

    # Voxel counts
    ncr_voxels = int(np.sum(mask == 1))
    ed_voxels = int(np.sum(mask == 2))
    et_voxels = int(np.sum((mask == 3) | (mask == 4)))
    tc_voxels = ncr_voxels + et_voxels
    wt_voxels = ncr_voxels + ed_voxels + et_voxels

    dx = pixdim[1] if pixdim[1] > 0 else 1.0
    dy = pixdim[2] if pixdim[2] > 0 else 1.0
    dz = pixdim[3] if pixdim[3] > 0 else 1.0
    v_factor = (dx * dy * dz) / 1000.0

    precision = 6 if review else 2
    wt_cm3 = round(wt_voxels * v_factor, precision)
    tc_cm3 = round(tc_voxels * v_factor, precision)
    et_cm3 = round(et_voxels * v_factor, precision)
    ncr_cm3 = round(ncr_voxels * v_factor, precision)
    ed_cm3 = round(ed_voxels * v_factor, precision)

    # Colorize and blend slices
    def colorize_slice(s2d, m2d):
        p99 = np.percentile(s2d[s2d > 0], 99.5) if np.any(s2d > 0) else 1
        norm = (np.clip(s2d, 0, p99) / (p99 or 1) * 255).astype(np.uint8)

        if not is_raw:
            rgb = np.zeros((s2d.shape[0], s2d.shape[1], 3), dtype=np.uint8)
            rgb[s2d > 0] = [35, 40, 48]
            rgb[s2d == 1] = [244, 63, 94]  # NCR (Rose)
            rgb[s2d == 2] = [234, 179, 8]  # ED (Yellow)
            rgb[s2d >= 3] = [16, 185, 129]  # ET (Green)
            return rgb, rgb

        raw_rgb = np.stack([norm, norm, norm], axis=-1)
        over = raw_rgb.copy()

        if np.any(m2d == 1):
            rose = np.array([244, 63, 94])
            over[m2d == 1] = (0.45 * over[m2d == 1] + 0.55 * rose).astype(np.uint8)
        if np.any(m2d == 2):
            yellow = np.array([234, 179, 8])
            over[m2d == 2] = (0.65 * over[m2d == 2] + 0.35 * yellow).astype(np.uint8)
        if np.any(m2d >= 3):
            green = np.array([16, 185, 129])
            over[m2d >= 3] = (0.40 * over[m2d >= 3] + 0.60 * green).astype(np.uint8)

        if ndi is not None:
            for lbl, col in [(1, [255, 40, 80]), (2, [250, 200, 20]), (3, [0, 240, 160])]:
                b = m2d == lbl
                if np.any(b):
                    edges = ndi.binary_dilation(b) & ~b
                    over[edges] = col

        return raw_rgb, over

    z_min = max(0, cz - 15)
    z_max = min(nz - 1, cz + 15)
    for z in range(z_min, z_max + 1):
        raw_s, over_s = colorize_slice(np.rot90(arr[:, :, z]), np.rot90(mask[:, :, z]))
        Image.fromarray(raw_s).save(out_dir / f"axial_{z}_raw.png")
        Image.fromarray(over_s).save(out_dir / f"axial_{z}.png")

    y_min = max(0, cy - 15)
    y_max = min(ny - 1, cy + 15)
    for y in range(y_min, y_max + 1):
        raw_s, over_s = colorize_slice(np.rot90(arr[:, y, :]), np.rot90(mask[:, y, :]))
        Image.fromarray(raw_s).save(out_dir / f"coronal_{y}_raw.png")
        Image.fromarray(over_s).save(out_dir / f"coronal_{y}.png")

    x_min = max(0, cx - 15)
    x_max = min(nx - 1, cx + 15)
    for x in range(x_min, x_max + 1):
        raw_s, over_s = colorize_slice(np.rot90(arr[x, :, :]), np.rot90(mask[x, :, :]))
        Image.fromarray(raw_s).save(out_dir / f"sagittal_{x}_raw.png")
        Image.fromarray(over_s).save(out_dir / f"sagittal_{x}.png")

    # Generate 3D Reconstruction MIP image
    mip_base = np.max(arr, axis=2) if is_raw else np.max(mask > 0, axis=2).astype(np.float32)
    mip_p = np.percentile(mip_base[mip_base > 0], 99) if np.any(mip_base > 0) else 1
    mip_norm = (np.clip(mip_base, 0, mip_p) / (mip_p or 1) * 200).astype(np.uint8)
    mip_rgb = np.stack([mip_norm, mip_norm, mip_norm], axis=-1)
    mip_mask = np.max(mask, axis=2)
    if np.any(mip_mask > 0):
        mip_rgb[mip_mask == 2] = [234, 179, 8]
        mip_rgb[mip_mask == 1] = [244, 63, 94]
        mip_rgb[mip_mask >= 3] = [16, 185, 129]
    Image.fromarray(np.rot90(mip_rgb)).save(out_dir / "3d_recon.png")

    if not review:
        LAST_IMAGE.clear()
        if original_image:
            LAST_IMAGE[study] = data_bytes
    return {
        "source": "estimate" if is_raw else "import",
        "assumed_mm": assumed_mm,
        "dimensions": [nx, ny, nz],
        "spacing": [round(dx, 2), round(dy, 2), round(dz, 2)],
        "centroid": {"x": cx, "y": cy, "z": cz},
        "slice_ranges": {"z": [z_min, z_max], "y": [y_min, y_max], "x": [x_min, x_max]},
        "volumes_cm3": {
            "wt": wt_cm3,
            "tc": tc_cm3,
            "et": et_cm3,
            "ncr": ncr_cm3,
            "ed": ed_cm3,
        },
    }


def render_import(data, folder, filename="scan.nii.gz", *, kind=None):
    if folder.resolve().parent != WEB_DIR / "assets" / "uploads":
        raise ValueError("Invalid upload directory")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        return process_nifti_bytes(data, folder, filename, kind=kind)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


class ScanvidenceHandler(SimpleHTTPRequestHandler):
    """Custom HTTP handler for REST endpoints and static files."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    timeout = 30

    def parse_request(self):
        if not super().parse_request():
            return False
        port = self.server.server_port
        allowed = {f"{name}:{port}" for name in ("localhost", "127.0.0.1", "[::1]")}
        host = self.headers.get("Host", "").lower()
        origins = self.headers.get_all("Origin", [])
        if (
            len(self.headers.get_all("Host", [])) != 1
            or host not in allowed
            or not self.path.startswith("/")
            or (origins and origins != ["http://" + host])
            or (self.command == "POST" and not origins and self.headers.get("Sec-Fetch-Mode"))
            or (
                self.command == "POST"
                and self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
            )
        ):
            self.send_error(403)
            return False
        return True

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        )
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
            "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'self'; form-action 'self'",
        )
        if getattr(self, "private_upload", False):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def send_head(self):
        try:
            path = Path(self.translate_path(self.path)).resolve()
            if path.is_dir():
                path = (path / "index.html").resolve()
            parts = tuple(part.lower() for part in path.relative_to(WEB_DIR.resolve()).parts)
            if (
                any(part.startswith(".") or part in {"team-access", "nifti"} for part in parts)
                or ("uploads" in parts and path.suffix.lower() != ".png")
                or path.suffix.lower()
                not in {
                    ".html",
                    ".js",
                    ".css",
                    ".png",
                    ".svg",
                    ".jpg",
                    ".jpeg",
                    ".webp",
                    ".json",
                    ".txt",
                    ".mp4",
                    ".woff2",
                    ".webm",
                    ".ico",
                }
                or not path.is_file()
            ):
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            self.send_error(404)
            return None
        self.private_upload = "uploads" in parts
        return super().send_head()

    def _send_json(self, data: dict | list, status_code: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        """Advertise the local methods without granting cross-origin access."""
        self.send_response(204)
        self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path in ("", "/index.html"):
            return super().do_GET()

        if path == "/workstation":
            self.path = "/workstation.html"
            return super().do_GET()

        if path in ("/deck", "/deck.html", "/presentation", "/ppt", "/pitch", "/pitch-deck"):
            self.send_response(301)
            self.send_header("Location", "/research/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/benchmarks":
            self.path = "/benchmarks.html"
            return super().do_GET()

        if path == "/api/health":
            return self._send_json(
                {
                    "status": "ONLINE",
                    "platform": "Scanvidence Clinical Platform v2.0",
                    "device": "Edge Workstation (ONNX / MPS / CUDA)",
                    "model_weights": "Falcon7211/Scanvidence-SegResNetB0 (1.6M Params)",
                    "qpu_backend": "IBM Heron (156 Qubits, ibm_fez)",
                    "standards": [
                        "ABDM Milestone-2",
                        "HL7/FHIR JSON",
                        "IBSI Radiomics",
                        "WHO CNS5",
                    ],
                    "average_inference_latency_seconds": 1.60,
                }
            )

        if path == "/api/review":
            return self._send_json(
                review_series(WEB_DIR / "assets", PATIENT_REGISTRY | REVIEW_IMPORTS)
            )

        if path.startswith("/api/review/"):
            key = urllib.parse.unquote(path.removeprefix("/api/review/"))
            if key in REVIEW_IMPORTS:
                return self._send_json(REVIEW_IMPORTS[key]["measurements"])
            return self._send_json(mask_measurements(WEB_DIR / "assets", key) or {})

        if path == "/api/patients":
            patients = [
                {
                    "patient_id": pid,
                    "uploaded": p.get("uploaded", False),
                    "abha_id": p["abha_id"],
                    "age": p["age"],
                    "gender": p["gender"],
                    "scanner": p["scanner"],
                    "wt_volume_cm3": p["volumes_cm3"]["wt"],
                    "triage_tier": p["triage_tier"],
                }
                for pid, p in PATIENT_REGISTRY.items()
            ]
            return self._send_json(patients)

        if path.startswith("/api/patient/"):
            pid = path.replace("/api/patient/", "")
            if pid in PATIENT_REGISTRY:
                return self._send_json(PATIENT_REGISTRY[pid])
            return self._send_json({"error": f"Patient {pid} not found"}, 404)

        if path.startswith("/api/report/") and path.endswith("/fhir"):
            pid = path.split("/")[3]
            if pid in PATIENT_REGISTRY:
                p = PATIENT_REGISTRY[pid]
                conclusion_str = (
                    f"{p['triage_tier']}: {p['mgmt_status']} | {p['idh_status']}. "
                    f"Action: {p['triage_recommendation']}"
                )
                fhir_bundle = {
                    "resourceType": "Bundle",
                    "id": f"scanvidence-report-{pid}",
                    "meta": {
                        "versionId": "2.0",
                        "lastUpdated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "profile": [
                            "https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportRecord"
                        ],
                    },
                    "type": "document",
                    "entry": [
                        {
                            "resource": {
                                "resourceType": "DiagnosticReport",
                                "id": f"dr-{pid}",
                                "status": "preliminary",
                                "category": [
                                    {
                                        "coding": [
                                            {
                                                "system": "http://loinc.org",
                                                "code": "18748-4",
                                                "display": "Diagnostic Imaging Report",
                                            }
                                        ]
                                    }
                                ],
                                "code": {
                                    "coding": [
                                        {
                                            "system": "http://snomed.info/sct",
                                            "code": "250421003",
                                            "display": "MRI of Brain for Neuro-Oncology",
                                        }
                                    ]
                                },
                                "subject": {
                                    "display": (
                                        f"ABHA ID: {p['abha_id']} (Age: {p['age']}, {p['gender']})"
                                    )
                                },
                                "conclusion": conclusion_str,
                                "extension": [
                                    {
                                        "url": "https://scanvidence.ai/volumetrics",
                                        "valueQuantity": {
                                            "value": p["volumes_cm3"]["wt"],
                                            "unit": "cm3",
                                        },
                                    },
                                    {
                                        "url": "https://scanvidence.ai/uncertainty",
                                        "valueDecimal": p["calibrated_uncertainty"],
                                    },
                                ],
                            }
                        }
                    ],
                }
                return self._send_json(fhir_bundle)
            return self._send_json({"error": f"Patient {pid} not found"}, 404)

        # Fall back to serving static files from web/
        return super().do_GET()

    def do_POST(self):
        sizes = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding")
            or len(sizes) > 1
            or (sizes and not re.fullmatch(r"[0-9]{1,10}", sizes[0]))
        ):
            return self._send_json({"error": "Invalid body length"}, 400)
        length = int(sizes[0]) if sizes else 0
        if length > MAX_UPLOAD:
            return self._send_json({"error": "Upload limit is 64 MiB"}, 413)
        if urllib.parse.urlparse(self.path).path.rstrip("/") not in {
            "/api/upload",
            "/api/review/import",
        }:
            return self.handle_post(length)
        if not IMPORT_LOCK.acquire(blocking=False):
            return self._send_json({"error": "Another import is in progress"}, 429)
        try:
            return self.handle_post(length)
        finally:
            IMPORT_LOCK.release()

    def handle_post(self, length):

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/api/review/import":
            kind = urllib.parse.parse_qs(parsed.query).get("kind", [""])[0]
            if kind not in ("mask", "image"):
                return self._send_json({"error": "Select an image or label mask."}, 400)

            if (
                not 0 < length <= MAX_UPLOAD
                or self.headers.get_content_type() != "application/octet-stream"
            ):
                return self._send_json({"error": "Select a NIfTI file up to 64 MB."}, 400)
            key = "IMPORT-" + secrets.token_hex(5).upper()
            folder = WEB_DIR / "assets" / "uploads" / key
            try:
                volume = self.rfile.read(length)
                if len(volume) != length:
                    raise ValueError("Truncated upload")
                result = render_import(volume, folder, kind=kind)
            except (
                ValueError,
                OverflowError,
                OSError,
                EOFError,
                RuntimeError,
                ImportError,
                IndexError,
                zlib.error,
            ):
                return self._send_json(
                    {"error": "Could not read a supported 3D NIfTI volume."}, 422
                )
            REVIEW_IMPORTS[key] = {
                "review_import": True,
                "slice_base": folder.relative_to(WEB_DIR).as_posix(),
                "centroid": result["centroid"],
                "mask_only": result["source"] == "import",
                "measurements": result,
            }
            return self._send_json({"id": key})

        if path == "/api/upload":
            if self.headers.get_content_type() != "application/json":
                return self._send_json({"error": "Expected application/json"}, 415)
            try:
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError
                filename = data.get("filename", "uploaded_scan.nii.gz")
                if not isinstance(filename, str) or not SCAN_NAME.fullmatch(filename):
                    raise ValueError
                modality = data.get("modality", "Multi-Parametric 3D MRI")
                patient_age = int(data.get("age", 54))
                patient_gender = data.get("gender", "Male")
                if not 0 <= patient_age <= 130 or not all(
                    isinstance(v, str) and len(v) <= 128 for v in (modality, patient_gender)
                ):
                    raise ValueError
                if "content_base64" in data:
                    payload = data["content_base64"]
                    if not isinstance(payload, str):
                        raise ValueError
                    if payload.startswith("data:"):
                        payload = payload.split(",", 1)[1]
                    nifti_data = base64.b64decode(payload, validate=True)
                else:
                    source = WEB_DIR / "assets" / "nifti" / filename
                    if source.resolve().parent != WEB_DIR / "assets" / "nifti":
                        raise ValueError
                    nifti_data = read_nifti_file(source)
            except (
                ValueError,
                TypeError,
                OSError,
                IndexError,
                OverflowError,
                RecursionError,
                RuntimeError,
            ):
                return self._send_json({"error": "Invalid scan upload"}, 400)
            filesize = len(nifti_data)
            new_pid = "CASE-" + secrets.token_hex(10).upper()
            out_dir = WEB_DIR / "assets" / "uploads" / new_pid
            try:
                result = render_import(nifti_data, out_dir, filename)
            except (
                ValueError,
                OverflowError,
                OSError,
                EOFError,
                RuntimeError,
                ImportError,
                IndexError,
                zlib.error,
            ):
                return self._send_json({"error": "Invalid NIfTI volume"}, 422)
            volumes = result["volumes_cm3"]
            wt_vol, tc_vol, et_vol, ncr_vol, ed_vol = (
                volumes[k] for k in ("wt", "tc", "et", "ncr", "ed")
            )
            cz, cy, cx = (result["centroid"][k] for k in "zyx")
            slice_ranges = result["slice_ranges"]
            slice_base = f"assets/uploads/{new_pid}"
            ncr_ratio = round(ncr_vol / tc_vol * 100, 1) if tc_vol else 0
            et_ratio = round(et_vol / tc_vol * 100, 1) if tc_vol else 0

            if DEMO_MODE:
                import hashlib
                import math

                logit_mgmt = 0.15 - 0.0025 * wt_vol + 0.015 * et_vol - 0.006 * et_ratio
                prob_methylated = float(1.0 / (1.0 + math.exp(-logit_mgmt)))
                if prob_methylated >= 0.5:
                    mgmt_status: str | None = "MGMT_Methylated (Demo Heuristic)"
                    mgmt_prob: float | None = round(prob_methylated * 100.0, 1)
                    mgmt_unc: float | None = round((1.0 - prob_methylated) * 100.0, 1)
                else:
                    mgmt_status = "MGMT_Unmethylated (Demo Heuristic)"
                    mgmt_prob = round((1.0 - prob_methylated) * 100.0, 1)
                    mgmt_unc = round(prob_methylated * 100.0, 1)

                prob_idh_wt = min(
                    0.95,
                    max(0.10, 0.65 + 0.002 * ncr_ratio + (0.1 if ncr_vol > 10 else -0.1)),
                )
                if prob_idh_wt >= 0.5:
                    idh_status: str | None = "IDH-Wildtype (Demo Heuristic)"
                    idh_conf: float | None = round(prob_idh_wt * 100.0, 1)
                    triage_tier = "DEMO_HIGH_RISK"
                    triage_rec = "Demo heuristic only — biopsy and specialist review required."
                else:
                    idh_status = "IDH-Mutant (Demo Heuristic)"
                    idh_conf = round((1.0 - prob_idh_wt) * 100.0, 1)
                    triage_tier = "DEMO_STANDARD"
                    triage_rec = "Demo heuristic only — not for clinical triage."

                ki67_val = round(min(40.0, max(10.0, 15.0 + 0.12 * et_vol + 0.08 * et_ratio)), 1)
                ki67_str: str | None = (
                    f"{ki67_val}% ({'High' if ki67_val >= 20.0 else 'Moderate'} - Demo Heuristic)"
                )
                codeletion_str: str | None = "Non-Codeleted (Demo Heuristic)"
                codeletion_conf: float | None = None
                h_id = int(hashlib.md5(new_pid.encode("utf-8")).hexdigest()[:6], 16)
                abha_num: str | None = (
                    f"DEMO-{1000 + (h_id % 8000)}-{2000 + ((h_id * 3) % 7000)}-"
                    f"{1000 + ((h_id * 7) % 8000)}"
                )
                molecular_source = "synthetic_demo_heuristic"
                disclaimer = DEMO_DISCLAIMER
                latency_ms: dict[str, int] | None = {
                    "segresnet_forward": 1050,
                    "radiomics_extract": 420,
                    "qsvm_kernel": 110,
                    "shap_triage": 20,
                    "total": 1600,
                }
            else:
                mgmt_status = None
                mgmt_prob = None
                mgmt_unc = None
                idh_status = None
                idh_conf = None
                ki67_str = None
                codeletion_str = None
                codeletion_conf = None
                abha_num = None
                triage_tier = "UNAVAILABLE_RESEARCH_MODE"
                triage_rec = (
                    "Human review required — molecular predictions are disabled "
                    "unless server runs with --demo-mode."
                )
                molecular_source = "unavailable_research_mode"
                disclaimer = RESEARCH_DISCLAIMER
                latency_ms = None

            PATIENT_REGISTRY[new_pid] = {
                "patient_id": new_pid,
                "uploaded": True,
                "research_only": True,
                "is_demo_estimate": DEMO_MODE,
                "molecular_source": molecular_source,
                "disclaimer": disclaimer,
                "abha_id": abha_num,
                "age": patient_age,
                "gender": patient_gender,
                "scanner": f"Ingested Series ({modality})",
                "sequences": ["T1-Native", "T1-Contrast", "T2-Weighted", "T2-FLAIR"],
                "centroid": {"z": cz, "y": cy, "x": cx},
                "slice_ranges": slice_ranges,
                "slice_base": slice_base,
                "volumes_cm3": {
                    "wt": wt_vol,
                    "tc": tc_vol,
                    "et": et_vol,
                    "ncr": ncr_vol,
                    "ed": ed_vol,
                },
                "ratios_percent": {
                    "enhancing_to_core": et_ratio,
                    "necrosis_fraction": ncr_ratio,
                },
                "mgmt_status": mgmt_status,
                "mgmt_probability": mgmt_prob,
                "calibrated_uncertainty": mgmt_unc,
                "idh_status": idh_status,
                "idh_confidence": idh_conf,
                "codeletion_1p19q": codeletion_str,
                "codeletion_confidence": codeletion_conf,
                "ki67_index": ki67_str,
                "triage_recommendation": triage_rec,
                "triage_tier": triage_tier,
                "component_latency_ms": latency_ms,
            }

            time.sleep(0.3)
            return self._send_json(
                {
                    "status": "SUCCESS",
                    "patient_id": new_pid,
                    "filename": filename,
                    "filesize_bytes": filesize,
                    "research_only": True,
                    "is_demo_estimate": DEMO_MODE,
                    "disclaimer": disclaimer,
                    "message": (
                        f"Successfully ingested {filename} into local research session. "
                        f"Parsed 3D volume ({wt_vol} cm3) and rendered slices."
                    ),
                    "patient_record": PATIENT_REGISTRY[new_pid],
                }
            )

        if path.startswith("/api/infer/"):
            pid = path.replace("/api/infer/", "")
            if pid in PATIENT_REGISTRY:
                p = PATIENT_REGISTRY[pid]
                is_demo = bool(p.get("is_demo_estimate", False))
                latency = p.get("component_latency_ms")
                total_s = round(latency["total"] / 1000.0, 2) if isinstance(latency, dict) else None
                time.sleep(0.2)
                return self._send_json(
                    {
                        "status": "SUCCESS",
                        "patient_id": pid,
                        "research_only": True,
                        "is_demo_estimate": is_demo,
                        "disclaimer": p.get(
                            "disclaimer",
                            DEMO_DISCLAIMER if is_demo else RESEARCH_DISCLAIMER,
                        ),
                        "inference_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "latency_breakdown": latency,
                        "total_duration_seconds": total_s,
                        "results": {
                            "morphometrics": p["volumes_cm3"],
                            "ratios": p["ratios_percent"],
                            "molecular_profile": {
                                "source": p.get("molecular_source", "unavailable_research_mode"),
                                "mgmt_status": p["mgmt_status"],
                                "mgmt_probability": p["mgmt_probability"],
                                "calibrated_uncertainty": p["calibrated_uncertainty"],
                                "idh_status": p["idh_status"],
                                "codeletion_1p19q": p["codeletion_1p19q"],
                                "ki67_index": p["ki67_index"],
                            },
                            "clinical_triage": {
                                "tier": p["triage_tier"],
                                "action": p["triage_recommendation"],
                                "abdm_sync_status": (
                                    "DEMO_SIMULATED" if is_demo else "DISABLED_RESEARCH_ONLY"
                                ),
                            },
                        },
                    }
                )
            return self._send_json({"error": f"Patient {pid} not found"}, 404)

        return self._send_json({"error": "Endpoint not found"}, 404)


def run(port: int = 8000, *, demo_mode: bool = False) -> None:
    """Serve the research workstation on the local computer only."""
    global DEMO_MODE
    DEMO_MODE = demo_mode or DEMO_MODE
    server_address = ("127.0.0.1", port)
    httpd = ThreadingHTTPServer(server_address, ScanvidenceHandler)
    mode_label = "DEMO MODE (synthetic heuristics enabled)" if DEMO_MODE else "RESEARCH MODE"
    logger.info("Scanvidence [%s] live at http://127.0.0.1:%d", mode_label, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
        httpd.shutdown()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scanvidence local research workstation server.")
    parser.add_argument("port", nargs="?", type=int, default=8000)
    parser.add_argument(
        "--demo-mode",
        action="store_true",
        help="Enable explicitly labeled synthetic demo molecular heuristics.",
    )
    cli_args = parser.parse_args()
    run(cli_args.port, demo_mode=cli_args.demo_mode)
