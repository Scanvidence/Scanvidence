"""FastAPI application factory."""

from fastapi import FastAPI

from .router import router


def create_app() -> FastAPI:
    """Create and configure the Scanvidence API application.

    Returns
    -------
    app : FastAPI
        Configured FastAPI application.
    """
    app = FastAPI(
        title="Scanvidence API",
        description=(
            "REST API for explainable, uncertainty-aware brain tumor MRI "
            "analysis and triage research."
        ),
        version="0.1.0",
    )
    app.include_router(router)
    return app
