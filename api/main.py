"""FastAPI application exposing the NL2SQL pipeline."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.config import Settings, configure_logging, get_settings
from app.llm import LLMError
from app.models import (
    AskRequest,
    AskResponse,
    HealthResponse,
    HistoryResponse,
    SchemaResponse,
)
from app.pipeline import NL2SQLPipeline

logger = logging.getLogger(__name__)


def create_app(pipeline: Any | None = None) -> FastAPI:
    """Create the FastAPI application.

    Args:
        pipeline: Optional pre-built pipeline (used by tests and embedding).
    """
    settings: Settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            try:
                app.state.pipeline = await run_in_threadpool(NL2SQLPipeline)
                logger.info("Pipeline initialised")
            except Exception:
                logger.exception("Pipeline initialisation failed; API is degraded")
        yield

    app = FastAPI(
        title="nl2sql-ollama",
        description="Local natural-language-to-SQL assistant powered by Ollama.",
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=settings.cors_origin_list != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_pipeline(request: Request) -> Any:
        instance = getattr(request.app.state, "pipeline", None)
        if instance is None:
            raise HTTPException(
                status_code=503,
                detail="Pipeline is not initialised (check the database and Ollama).",
            )
        return instance

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"name": "nl2sql-ollama", "docs": "/docs", "health": "/health"}

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        instance = get_pipeline(request)
        try:
            payload = await run_in_threadpool(instance.health)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Health check failed")
            raise HTTPException(status_code=503, detail=f"Health check failed: {exc}") from exc
        return HealthResponse(**payload)

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request) -> AskResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        instance = get_pipeline(request)
        try:
            result = await run_in_threadpool(
                instance.ask, question, payload.session_id, payload.model
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Pipeline failed for question: %s", question)
            raise HTTPException(
                status_code=500, detail="The pipeline failed to answer the question."
            ) from exc
        return AskResponse(**result)

    @app.get("/schema", response_model=SchemaResponse)
    def schema(request: Request) -> SchemaResponse:
        instance = get_pipeline(request)
        try:
            payload = instance.schema.public()
        except Exception as exc:  # pragma: no cover - defensive
            raise HTTPException(status_code=500, detail=f"Schema unavailable: {exc}") from exc
        return SchemaResponse(**payload)

    @app.get("/history", response_model=HistoryResponse)
    def history(
        request: Request,
        session_id: str = Query(..., min_length=1, max_length=128),
    ) -> HistoryResponse:
        instance = get_pipeline(request)
        turns = instance.memory.history(session_id)
        return HistoryResponse(session_id=session_id, turns=turns)

    return app


app = create_app()
