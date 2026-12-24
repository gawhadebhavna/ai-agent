from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.agents.migration_orchestrator import MigrationOrchestratorService, public_phase_data
from app.agents.migration_progress import build_snapshot, completed_phases_for, derive_phase, suggestions_for
from app.agents.source_registry import SourceSystemRegistry
from app.config import Settings, get_settings
from app.dependencies import get_migration_orchestrator, get_session_repository, get_source_registry
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    SessionCreateResponse,
    SessionStatusResponse,
    ApprovalItem,
    MigrationPhase,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

@router.post("/sessions", response_model=SessionCreateResponse, status_code=201)
def create_session(
    orchestrator: MigrationOrchestratorService = Depends(get_migration_orchestrator),
) -> SessionCreateResponse:
    """Create a new migration session. Returns session_id."""
    return orchestrator.create_session()


@router.get("/sessions")
def list_sessions(
    limit: int = 50,
    session_repo: SessionRepository = Depends(get_session_repository),
) -> dict:
    """List recent sessions (newest first) for the session switcher."""
    return {"sessions": session_repo.list_sessions(limit=max(1, min(limit, 200)))}


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(
    session_id: str,
    orchestrator: MigrationOrchestratorService = Depends(get_migration_orchestrator),
) -> None:
    """Delete a chat and its approvals and conversation state."""
    if not orchestrator.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")


# ---------------------------------------------------------------------------
# Main chat endpoint
# ---------------------------------------------------------------------------

@router.post("/{session_id}/message", response_model=ChatResponse)
def send_message(
    session_id: str,
    body: ChatRequest,
    orchestrator: MigrationOrchestratorService = Depends(get_migration_orchestrator),
) -> ChatResponse:
    """
    Send a message to the migration assistant.

    Handles:
    - Normal conversational messages (routed through review_incoming → phase node → review_outgoing)
    - Approval resolutions (body.approval_id + body.approve)
    """
    return orchestrator.handle_message(
        session_id=session_id,
        message=body.message,
        approval_id=body.approval_id,
        approve=body.approve,
        sap_odata=body.sap_odata,
        azure_client_secret=body.azure_client_secret,
    )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

@router.get("/{session_id}/history")
def get_history(
    session_id: str,
    limit: int = 30,
    session_repo: SessionRepository = Depends(get_session_repository),
) -> dict:
    """Return paginated redacted conversation history for a session."""
    session = session_repo.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    history = session_repo.get_history(session_id, limit=limit)
    return {
        "session_id": session_id,
        "history": history,
        "count": len(history),
    }


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

@router.get("/{session_id}/status", response_model=SessionStatusResponse)
def get_status(
    session_id: str,
    session_repo: SessionRepository = Depends(get_session_repository),
    registry: SourceSystemRegistry = Depends(get_source_registry),
    settings: Settings = Depends(get_settings),
) -> SessionStatusResponse:
    """Return current phase, completed phases, and pending approvals."""
    session = session_repo.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    pending_rows = session_repo.list_pending_approvals(session_id)
    pending = [
        ApprovalItem(
            approval_id=r["approval_id"],
            summary=r["summary"],
            tool_name=r["tool_name"],
            tool_args=r["tool_args"],
            expires_at=r["expires_at"],
            cloud_resource_type=r.get("cloud_resource_type"),
        )
        for r in pending_rows
    ]

    snapshot = build_snapshot(session, settings, registry)
    phase = derive_phase(snapshot)
    source_names = [source.display_name for source in registry.list_sources()]
    return SessionStatusResponse(
        session_id=session_id,
        migration_phase=phase,
        completed_phases=completed_phases_for({**session, "migration_phase": phase}),
        pending_approvals=pending,
        phase_data=public_phase_data(session, settings),
        suggestions=suggestions_for(snapshot, source_names, bool(pending)),
    )


# ---------------------------------------------------------------------------
# Server-Sent Events stream
# ---------------------------------------------------------------------------

@router.get("/{session_id}/events")
async def event_stream(
    session_id: str,
    session_repo: SessionRepository = Depends(get_session_repository),
) -> StreamingResponse:
    """
    SSE stream for a session.

    Emits phase-change events and approval events.
    Clients connect and receive real-time updates without polling.
    """

    async def generate() -> AsyncGenerator[str, None]:
        last_progress = None
        last_approval_count = -1

        for _ in range(120):  # Max 120 iterations × 2s = 4 min window
            await asyncio.sleep(2)
            session = session_repo.get_session(session_id)
            if session is None:
                yield "event: error\ndata: {\"message\": \"Session not found\"}\n\n"
                break

            phase = session.get("migration_phase", MigrationPhase.INIT)
            pending = session_repo.list_pending_approvals(session_id)

            progress = json.dumps({"migration_phase": phase, "completed_phases": completed_phases_for(session)})
            if progress != last_progress:
                last_progress = progress
                yield f"event: phase_change\ndata: {progress}\n\n"

            if len(pending) != last_approval_count:
                last_approval_count = len(pending)
                approvals = [
                    {
                        "approval_id": r["approval_id"],
                        "summary": r["summary"],
                        "tool_name": r["tool_name"],
                        "expires_at": r["expires_at"],
                        "cloud_resource_type": r.get("cloud_resource_type"),
                    }
                    for r in pending
                ]
                payload = json.dumps({"pending_approvals": approvals})
                yield f"event: approvals_update\ndata: {payload}\n\n"

        yield "event: stream_end\ndata: {}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
