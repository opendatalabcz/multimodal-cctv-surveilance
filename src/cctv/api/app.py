from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from cctv.analysis.camera_metadata import analyze_camera_metadata
from cctv.api.schemas import (
    ConfigResponse,
    ConversationResponse,
    PostMessageRequest,
)
from cctv.api.store import ConversationStore
from cctv.api.stream import chat_turn_stream_response
from cctv.config.agent_yaml import (
    config_with_server_catalog,
    load_agent_config,
    save_agent_config,
)
from cctv.config.models import CameraConfig
from cctv.observability.tracing import flush_traces
from cctv.utils.providers import filter_config_for_available_providers
from cctv.utils.paths import data_root, project_root

store = ConversationStore()


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    yield
    flush_traces()


def create_app() -> FastAPI:
    app = FastAPI(title="CCTV Agent API", version="0.1.0", lifespan=_lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/config", response_model=ConfigResponse)
    def get_config() -> ConfigResponse:
        config = filter_config_for_available_providers(load_agent_config())
        return ConfigResponse.model_validate(config.model_dump())

    @app.put("/api/config", response_model=ConfigResponse)
    def put_config(body: ConfigResponse) -> ConfigResponse:
        try:
            save_agent_config(config_with_server_catalog(body))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Cannot write config file ({exc.filename or 'configs/'}): permission denied",
            ) from exc
        store.refresh_idle_welcomes()
        config = filter_config_for_available_providers(load_agent_config())
        return ConfigResponse.model_validate(config.model_dump())

    @app.post("/api/cameras/{camera_id}/analyze", response_model=CameraConfig)
    def analyze_camera(camera_id: str) -> CameraConfig:
        try:
            return analyze_camera_metadata(camera_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/conversations", response_model=ConversationResponse)
    def create_conversation() -> ConversationResponse:
        return store.create().to_response()

    @app.get("/api/conversations/{conversation_id}", response_model=ConversationResponse)
    def get_conversation(conversation_id: str) -> ConversationResponse:
        conversation = store.get(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation.to_response()

    @app.post("/api/conversations/{conversation_id}/messages/stream")
    def post_message_stream(conversation_id: str, body: PostMessageRequest) -> StreamingResponse:
        conversation = store.get(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return chat_turn_stream_response(conversation, body.content)

    @app.get("/api/images/{file_path:path}")
    def get_image(file_path: str) -> FileResponse:
        root = data_root().resolve()
        target = (root / file_path).resolve()
        if root not in target.parents and target != root:
            raise HTTPException(status_code=404, detail="Image not found")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(Path(target), media_type="image/jpeg")

    frontend_dist = project_root() / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


app = create_app()
