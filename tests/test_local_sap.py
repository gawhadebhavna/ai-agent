import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from azure.core.exceptions import HttpResponseError
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app import main
from app.agents.azure_deployment import DeploymentConnectionError
from app.agents.migration_graph import make_finalize_node
from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.config import Settings
from app.schemas.chat import MigrationPhase


class LocalSapTest(unittest.TestCase):
    def test_secure_local_workflow_and_independent_diagnostics(self):
        db = Path("var").resolve() / f"local-sap-test-{uuid4().hex}.db"
        self.addCleanup(db.unlink, missing_ok=True)
        settings = Settings(
            _env_file=None, sqlite_path=str(db), app_env="development",
            azure_target_credential_key=Fernet.generate_key().decode(),
        )
        model = Mock()
        with (
            patch.object(main, "get_settings", return_value=settings),
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=model),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            app = main.create_app()
            with TestClient(app, client=("127.0.0.1", 55123)) as http:
                headers = {"X-Migration-Session-Key": "f" * 64}
                sid = http.post("/v1/chat/sessions", headers=headers).json()["session_id"]
                repo = app.state.session_repository
                tenant, client, subscription, connection = (str(uuid4()) for _ in range(4))
                repo.update_phase(
                    sid, MigrationPhase.AZURE_AUTHENTICATED, cloud_provider="azure", source_system="sap_s4",
                    phase_data_patch={
                        "source_system": "sap_s4",
                        "vault_config": {"resource_group": "rg-local-test", "resource_group_scope": "resource_only"},
                        "azure_target": {"id": connection, "source": "client", "tenant_id": tenant,
                                         "client_id": client, "subscription_id": subscription},
                    },
                )
                service = app.state.migration_orchestrator

                def say(message="", **extra):
                    response = http.post(
                        f"/v1/chat/{sid}/message", headers=headers, json={"message": message, **extra}
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                form = say("Use local SAP credentials")
                self.assertEqual(form["input_request"], "local_sap")
                supplied = {"base_url": "http://127.0.0.1:8011", "username": "test-sap-user",
                            "password": "synthetic-sap-test-secret", "client_id": "100"}
                self.assertEqual(service.handle_message(sid, "Use local SAP credentials").status, "error")
                self.assertEqual(say("password: " + supplied["password"])["input_request"], "local_sap")
                response = say("Local SAP details submitted", local_sap=supplied)
                self.assertEqual(response["migration_phase"], "VAULT_SETUP")
                data = repo.get_session(sid)["phase_data"]
                self.assertEqual(data["source_credential_store"], "local")
                self.assertNotIn("vault_uri", data["vault_config"])
                reference = data["local_source_ref"]
                path = db.parent / f"{sid}-{reference}.source-credentials.enc"
                self.addCleanup(path.unlink, missing_ok=True)
                self.assertNotIn(supplied["password"].encode(), path.read_bytes())
                self.assertEqual(service._local_source.load(sid, reference), supplied)
                with self.assertRaises(DeploymentConnectionError):
                    service._local_source.load(str(uuid4()), reference)
                self.assertNotIn("local_source_ref", json.dumps(response))
                self.assertNotIn(supplied["password"], http.get(f"/v1/chat/{sid}/history", headers=headers).text)
                self.assertFalse(model.invoke.called)

                denied = HttpResponseError("Forbidden")
                denied.status_code = 403
                with patch.object(service, "_lookup_named_resource", side_effect=[
                    denied, SimpleNamespace(), SimpleNamespace(),
                ]) as lookup:
                    diagnosis = say("Check Azure access storage: customadls, databricks: custom-workspace, data_factory: custom-factory")
                    self.assertIn("customadls:** Azure returned HTTP 403", diagnosis["message"])
                    self.assertIn("custom-factory:** Azure metadata is readable", diagnosis["message"])
                    self.assertEqual(lookup.call_count, 3)
                    self.assertEqual(diagnosis["migration_phase"], "VAULT_SETUP")
                    self.assertFalse(diagnosis["pending_approvals"])

                repo.update_phase(sid, MigrationPhase.STORAGE_PROVISIONED,
                                  phase_data_patch={"storage_config": {"storage_account": "customadls"}})
                source = MagicMock()
                source.__enter__.return_value = source
                tables = Mock()
                tables.json.return_value = {"tables": [{"name": "MARA"}]}
                columns = Mock()
                columns.json.return_value = {"fields": [{"FIELDNAME": "MATNR", "DATATYPE": "CHAR"}]}
                source.get.side_effect = [tables, columns]
                blobs = MagicMock()
                blobs.__enter__.return_value = blobs
                with (
                    patch("requests.Session", return_value=source),
                    patch.object(service, "_blob_client", return_value=blobs),
                    patch.object(service, "_build_secrets_backend") as vault,
                ):
                    service._extract_metadata_real({"source_system": "sap_s4"}, sid, MigrationPhase.STORAGE_PROVISIONED)
                    self.assertEqual(source.auth, (supplied["username"], supplied["password"]))
                    blobs.get_blob_client.assert_called_once_with("metadata", f"{sid}/sap_s4/tables.json")
                    vault.assert_not_called()
                no_deploy = make_finalize_node(model)({"source_credential_store": "local"})
                self.assertIn("needs Azure Key Vault", no_deploy["draft_response"])
                self.assertNotIn("pending_approval", no_deploy)
