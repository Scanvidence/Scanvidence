"""Freeze a leakage-free patient-level 70/10/5/15 split manifest.

Discovers every case under ``--data-root`` that carries the four BraTS
sequences plus a label map, groups longitudinal timepoints (e.g.
``BraTS-GLI-00477-000`` / ``-001``) by ``canonical_patient_id``, shuffles
canonical base patients with a fixed seed, and writes
``data/manifests/split_<version>.json`` alongside its SHA-256 digest.

``split_v1.json`` is preserved unmodified for audit provenance; all new
training and evaluation runs must consume ``split_v2.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from scanvidence.data.splitting import canonical_patient_id

_KEYS = ("seg", "t1n", "t1c", "t2w", "t2f")
_OUT_DIR = Path("data/manifests")


def discover(root: Path) -> dict[str, dict[str, Path]]:
    """Map every case ID to its five NIfTI files."""
    groups: dict[str, dict[str, Path]] = defaultdict(dict)
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        low = f.name.lower()
        for key in _KEYS:
            for sep in ("-", "_"):
                for ext in (".nii.gz", ".nii"):
                    suffix = f"{sep}{key}{ext}"
                    if low.endswith(suffix):
                        groups[f.name[: -len(suffix)]][key] = f
    return {case: files for case, files in groups.items() if set(_KEYS) <= set(files)}


def build_split(case_ids: list[str], seed: int = 17) -> dict:
    """Partition case IDs into train/val/calibration/test grouped by base patient."""
    by_patient: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(case_ids):
        by_patient[canonical_patient_id(cid)].append(cid)

    patients = sorted(by_patient)
    rng = random.Random(seed)
    rng.shuffle(patients)

    n_pat = len(patients)
    n_test = round(0.15 * n_pat)
    n_cal = round(0.05 * n_pat)
    n_val = round(0.10 * n_pat)

    def _expand(group: list[str]) -> list[str]:
        return sorted(cid for pid in group for cid in by_patient[pid])

    split = {
        "seed": seed,
        "grouping": "canonical_patient_id",
        "fractions": [0.7, 0.1, 0.05, 0.15],
        "unique_patients": n_pat,
        "test": _expand(patients[:n_test]),
        "calibration": _expand(patients[n_test : n_test + n_cal]),
        "val": _expand(patients[n_test + n_cal : n_test + n_cal + n_val]),
        "train": _expand(patients[n_test + n_cal + n_val :]),
    }

    partitions = (split["train"], split["val"], split["calibration"], split["test"])
    if sum(len(p) for p in partitions) != len(case_ids):
        raise RuntimeError("partitioned case count does not match the discovered cohort")
    for i, left in enumerate(partitions):
        left_base = {canonical_patient_id(cid) for cid in left}
        for right in partitions[i + 1 :]:
            overlap = left_base & {canonical_patient_id(cid) for cid in right}
            if overlap:
                raise RuntimeError(
                    f"base-patient leakage across partitions: {sorted(overlap)[:5]}"
                )
    return split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()

    split = build_split(list(discover(Path(args.data_root))), seed=args.seed)
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(split, sort_keys=True)
    out_json = _OUT_DIR / f"split_{args.version}.json"
    out_sha = _OUT_DIR / f"split_{args.version}.sha256"
    out_json.write_text(blob)
    out_sha.write_text(hashlib.sha256(blob.encode()).hexdigest())

    print({k: len(split[k]) for k in ("train", "val", "calibration", "test")})
    print("unique_patients:", split["unique_patients"])
    print("hash:", out_sha.read_text())


if __name__ == "__main__":
    main()
