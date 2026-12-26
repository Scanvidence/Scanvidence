"""FastAPI router for detection endpoints."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from scanvidence.tasks import AlzheimersTask, BrainTumorTask

from .schemas import DetectionRequest, DetectionResponse

router = APIRouter(prefix="/api/v1")

_TASK_REGISTRY = {
    "brain_tumor": BrainTumorTask,
    "alzheimers": AlzheimersTask,
}


@router.post("/detect/{task_name}", response_model=DetectionResponse)
async def detect(task_name: str, request: DetectionRequest):
    """Run a detection task.

    Parameters
    ----------
    task_name : str
        One of ``"brain_tumor"`` or ``"alzheimers"``.
    request : DetectionRequest
        The scan path and task configuration.
    """
    if task_name not in _TASK_REGISTRY:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown task: {task_name}. Available: {list(_TASK_REGISTRY.keys())}",
        )

    root = Path(__file__).resolve().parents[2] / "web" / "assets" / "nifti"
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,175}\.nii(?:\.gz)?", request.scan_path, re.ASCII | re.I
    ):
        raise HTTPException(status_code=400, detail="Expected a scan filename")
    scan = root / request.scan_path
    if scan.is_symlink() or scan.resolve() != scan:
        raise HTTPException(status_code=400, detail="Invalid scan path")
    task_cls = _TASK_REGISTRY[task_name]
    task = task_cls()
    result = task.run(str(scan))
    return DetectionResponse(
        task=result.task,
        prediction=result.prediction,
        confidence=result.confidence,
        uncertainty=result.uncertainty,
    )
