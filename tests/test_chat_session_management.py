import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.agents.source_registry import SourceSystemRegistry
from app.api.router import api_router
from app.config import Settings, get_settings
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import MigrationPhase


class ChatSessionManagementTest(unittest.TestCase):
    def setUp(self):
        db = Path("var").resolve() / f"test-session-management-{uuid4().hex}.db"
        self.addCleanup(db.unlink, missing_ok=True)
        settings = Settings(_env_file=None, sqlite_path=str(db))
        repo = self.repo = SessionRepository(db)
        registry = SourceSystemRegistry()
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(content="Ready to migrate.")
        with (
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=model),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            service = self.service = MigrationOrchestratorService(
                settings=settings, session_repo=repo, source_registry=registry,
            )
        self.addCleanup(service._checkpointer.conn.close)
        application = FastAPI()
        application.include_router(api_router)
        application.state.session_repository = repo
        application.state.migration_orchestrator = service
        application.state.source_registry = registry
        application.dependency_overrides[get_settings] = lambda: settings
        self.client = self.enterContext(TestClient(application))

    def test_cloud_selection_uses_provider_and_region_even_when_phase_was_skipped(self):
        session = self.service.create_session().session_id
        self.repo.update_phase(
            session, MigrationPhase.AZURE_AUTHENTICATED, source_system="sap_s4", cloud_provider="azure",
            phase_data_patch={"cloud_region": "eastus", "vault_config": {
                "azure_authenticated": True, "azure_credentials": {
                    "tenant_id": str(uuid4()), "client_id": str(uuid4()),
                    "subscription_id": str(uuid4()), "client_secret": "synthetic-chat-secret",
                },
            }},
        )
        self.assertNotIn("CLOUD_SELECTED", self.repo.get_session(session)["completed_phases"])
        response = self.client.get(f"/v1/chat/{session}/status")
        self.assertEqual(response.status_code, 200)
        self.assertIn("CLOUD_SELECTED", response.json()["completed_phases"])
        self.assertEqual(response.json()["phase_data"]["cloud_provider"], "azure")

        self.repo.update_phase(session, MigrationPhase.CLOUD_SELECTED)
        self.repo.update_phase(session, MigrationPhase.AZURE_AUTHENTICATED, phase_data_patch={"cloud_region": None})
        response = self.client.get(f"/v1/chat/{session}/status")
        self.assertNotIn("CLOUD_SELECTED", response.json()["completed_phases"])

    def test_delete_removes_only_the_selected_chat_and_its_state(self):
        session = self.service.create_session().session_id
        other = self.service.create_session().session_id
        self.repo.append_message(other, "user", "Keep this chat.")
        self.service.handle_message(session, "Set up this migration")
        config = {"configurable": {"thread_id": session}}
        self.assertIsNotNone(self.service._checkpointer.get_tuple(config))
        self.repo.create_approval(
            approval_id="delete-test-approval", session_id=session, tool_name="provision_storage",
            tool_args={}, summary="Create storage", expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )

        response = self.client.delete(f"/v1/chat/sessions/{session}")
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.content, b"")
        self.assertEqual(self.client.get(f"/v1/chat/{session}/status").status_code, 404)
        self.assertEqual(self.client.get(f"/v1/chat/{session}/history").status_code, 404)
        self.assertEqual(self.repo.get_history(session), [])
        self.assertIsNone(self.repo.get_approval("delete-test-approval"))
        self.assertIsNone(self.service._checkpointer.get_tuple(config))
        sessions = self.client.get("/v1/chat/sessions").json()["sessions"]
        self.assertEqual([item["session_id"] for item in sessions], [other])
        self.assertEqual(self.repo.get_history(other)[0]["content"], "Keep this chat.")
