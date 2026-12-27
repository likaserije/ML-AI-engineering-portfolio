"""Web API and a minimal chat page.

Run:  uvicorn src.api:app --reload
Open: http://127.0.0.1:8000        (chat page)
      http://127.0.0.1:8000/docs   (API docs)
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .clients import OllamaError
from .rag import RagPipeline, build_pipeline

STATIC_PAGE = Path(__file__).parent / "static" / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or build_pipeline()   # loads the index once, at startup
        yield

    app = FastAPI(title="Document Q&A Assistant", version="1.0.0", lifespan=lifespan)

    @app.get("/")
    def home():
        return FileResponse(STATIC_PAGE)

    @app.get("/health")
    def health(request: Request):
        p = request.app.state.pipeline
        return {"status": "ok", "chunks_indexed": len(p.store),
                "chat_model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request):
        try:
            return request.app.state.pipeline.ask(body.question).to_dict()
        except OllamaError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
