"""Audit and reconcile run summaries and split manifests into a provenance registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scanvidence.data.splitting import canonical_patient_id
from scanvidence.evaluation.provenance import file_sha256, reconcile_run_summaries


def audit_split_manifest(path: Path) -> dict[str, Any]:
    """Check SHA-256 integrity and canonical base-patient overlap for one split manifest."""
    if not path.exists():
        return {"path": str(path), "status": "MISSING"}
    sha_path = path.with_suffix(".sha256")
    actual_sha = file_sha256(path)
    expected_sha = sha_path.read_text().strip() if sha_path.exists() else ""
    data = json.loads(path.read_text())
    parts = [k for k in ("train", "val", "calibration", "test") if k in data]
    sets = [{canonical_patient_id(cid) for cid in data[k]} for k in parts]
    overlap_pairs: dict[str, int] = {}
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            ov = len(sets[i] & sets[j])
            if ov:
                overlap_pairs[f"{parts[i]}<->{parts[j]}"] = ov
    return {
        "path": str(path),
        "sha256": actual_sha,
        "sha256_matches": bool(expected_sha) and actual_sha == expected_sha,
        "total_scans": sum(len(data[k]) for k in parts),
        "unique_base_patients": len(set().union(*sets)) if sets else 0,
        "cross_partition_base_overlaps": overlap_pairs,
        "status": "CLEAN" if not overlap_pairs else "LEAKAGE_DETECTED",
    }


def build_registry(
    manifest_paths: list[Path],
    summary_paths: list[Path],
) -> dict[str, Any]:
    """Assemble provenance audit dictionary across manifests and run summaries."""
    existing_summaries = [p for p in summary_paths if p.exists()]
    return {
        "manifests": [audit_split_manifest(p) for p in manifest_paths],
        "runs": reconcile_run_summaries(existing_summaries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile split manifests and run summaries.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/registry.json"),
        help="Output JSON path for the provenance registry.",
    )
    args = parser.parse_args()

    manifests = [Path("data/manifests/split_v1.json"), Path("data/manifests/split_v2.json")]
    summaries = [
        Path("runs/eval-b0-frozen-val/summary.json"),
        Path("runs/full-b0-seed17/run.json"),
        Path("checkpoints/run.json"),
    ]
    registry = build_registry(manifests, summaries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Wrote provenance registry to {args.out}")


if __name__ == "__main__":
    main()
