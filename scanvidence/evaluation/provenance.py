"""Provenance hashing and run-summary reconciliation helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_provenance_record(
    *,
    run_id: str,
    split_sha256: str,
    ckpt_sha256: str,
    eval_mode: str,
    n_cases: int,
    metrics: dict[str, float],
) -> dict[str, Any]:
    """Create a provenance-verified run record; flags missing hashes loudly."""
    complete = bool(split_sha256.strip()) and bool(ckpt_sha256.strip())
    return {
        "run_id": run_id,
        "status": "VERIFIED" if complete else "PROVENANCE_PENDING",
        "split_sha256": split_sha256,
        "ckpt_sha256": ckpt_sha256,
        "eval_mode": eval_mode,
        "n_cases": int(n_cases),
        "metrics": metrics,
    }


def reconcile_run_summaries(summary_paths: list[str | Path]) -> list[dict[str, Any]]:
    """Load run summary JSONs and mark entries missing split or checkpoint hashes."""
    records: list[dict[str, Any]] = []
    for path in summary_paths:
        p = Path(path)
        data = json.loads(p.read_text())
        split_hash = str(data.get("split_hash") or data.get("split_sha256") or "")
        ckpt_hash = str(data.get("ckpt_sha256") or data.get("checkpoint_sha256") or "")
        status = "VERIFIED" if (split_hash and ckpt_hash) else "PROVENANCE_PENDING"
        records.append(
            {
                "path": str(p),
                "status": status,
                "split_sha256": split_hash,
                "ckpt_sha256": ckpt_hash,
                "keys": sorted(data.keys()),
            }
        )
    return records
