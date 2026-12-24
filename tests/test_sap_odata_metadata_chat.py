import csv
import io
import json
import ssl
import sqlite3
import unittest
from base64 import b64encode
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError
from fastapi.testclient import TestClient
from requests.exceptions import ConnectTimeout, SSLError

from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.agents.source_registry import SourceSystemRegistry
from app.config import Settings, get_settings
from app.dependencies import get_migration_orchestrator, get_session_repository, get_source_registry
from app.main import create_app
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import ChatResponse, ChatStatus, MigrationPhase, SapODataInput
from app.services.blob import update_blob_bytes
from app.services.sap.metadata_config import COLUMNS, CSV_CONTAINER, CSV_PATH, ODataMetadata, csv_bytes, merge_entity


XML = b"""<?xml version="1.0" encoding="utf-8"?>
<edmx:Edmx xmlns:edmx="http://schemas.microsoft.com/ado/2007/06/edmx">
  <edmx:DataServices>
    <Schema xmlns="http://schemas.microsoft.com/ado/2008/09/edm"
            xmlns:sap="http://www.sap.com/Protocols/SAPData" Namespace="Orders">
      <EntityType Name="Order">
        <Key><PropertyRef Name="SalesOrder"/></Key>
        <Property Name="SalesOrder" Type="Edm.String" sap:label="Sales Order"/>
        <Property Name="Amount" Type="Edm.Decimal" Precision="16" Scale="3"/>
      </EntityType>
      <EntityType Name="Item">
        <Property Name="SalesOrderItem" Type="Edm.String"/>
      </EntityType>
      <EntityContainer Name="Service">
        <EntitySet Name="A_SalesOrder" EntityType="Orders.Order"/>
        <EntitySet Name="A_SalesOrderItem" EntityType="Orders.Item"/>
      </EntityContainer>
    </Schema>
  </edmx:DataServices>
</edmx:Edmx>"""
SAP_URL = "https://sap.example:44300/sap/opu/odata/sap/API_SALES_ORDER_SRV/$metadata?sap-client=100"
SAP_CONNECTION = {
    "gateway_url": "https://sap.example:44300", "service_name": "API_SALES_ORDER_SRV", "client_id": "100",
    "username": "synthetic-sap-user", "password": "synthetic-sap-password",
}


def csv_rows(content):
    return list(csv.DictReader(io.StringIO(content.decode("utf-8"))))


class SapMetadataChatTest(unittest.TestCase):
    def setUp(self):
        db = Path("var").resolve() / f"test-sap-odata-{uuid4().hex}.db"
        self.addCleanup(db.unlink, missing_ok=True)
        self.addCleanup(db.with_suffix(".azure-key").unlink, missing_ok=True)
        self.repo = SessionRepository(db)
        self.settings = Settings(_env_file=None, sqlite_path=str(db), sap_odata_allowed_origins="https://sap.example:44300")
        self.model = Mock()
        with (
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=self.model),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            self.service = MigrationOrchestratorService(settings=self.settings, session_repo=self.repo, source_registry=SourceSystemRegistry())
        self.addCleanup(self.service._checkpointer.conn.close)
        app = create_app()
        app.dependency_overrides[get_migration_orchestrator] = lambda: self.service
        app.dependency_overrides[get_session_repository] = lambda: self.repo
        app.dependency_overrides[get_source_registry] = SourceSystemRegistry
        app.dependency_overrides[get_settings] = lambda: self.settings
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.sid = self.service.create_session().session_id
        self.repo.update_phase(self.sid, MigrationPhase.STORAGE_PROVISIONED, cloud_provider="azure", source_system="sap_s4",
                               phase_data_patch={
            "cloud_region": "eastus",
            "vault_config": {
                "vault_uri": "https://test-vault.vault.azure.net/", "vault_name": "test-vault",
                "azure_authenticated": True, "azure_credentials": {
                    "tenant_id": str(uuid4()), "client_id": str(uuid4()), "subscription_id": str(uuid4()),
                    "client_secret": "test-azure-secret",
                },
            },
            "storage_config": {"provisioned": True, "storage_account": "migrationstore"},
        })

    def test_form_builds_the_metadata_request_and_exports_only_the_selected_entity(self):
        credential = MagicMock()
        vault = Mock()
        saved = {}
        vault.store_secret.side_effect = lambda address, name, value: saved.update({name: value})
        vault.get_secret.side_effect = lambda address, name: saved.get(name)
        with (
            patch.object(self.service, "_build_secrets_backend", return_value=vault),
            patch.object(self.service, "_get_azure_credential", return_value=credential),
            patch("app.services.sap.odata.requests.Session", new_callable=MagicMock) as http,
            patch("app.agents.sap_metadata.BlobClient", new_callable=MagicMock) as storage,
        ):
            sap = http.return_value.__enter__.return_value
            response = sap.get.return_value.__enter__.return_value
            response.status_code = 200
            response.iter_content.return_value = [XML]
            blob = storage.return_value.__enter__.return_value
            blob.download_blob.side_effect = ResourceNotFoundError()

            prompt = self.service.handle_message(self.sid, "Generate SAP metadata CSV")
            self.assertIn("OData service name", prompt.message)
            self.assertEqual(prompt.phase_data["sap_odata_form"]["gateway_url"], SAP_CONNECTION["gateway_url"])
            status = self.client.get(f"/v1/chat/{self.sid}/status").json()
            self.assertEqual(status["phase_data"]["sap_odata_form"], prompt.phase_data["sap_odata_form"])

            submitted = self.client.post(f"/v1/chat/{self.sid}/message", json={"sap_odata": SAP_CONNECTION})
            self.assertEqual(submitted.status_code, 200, submitted.text)
            asked = ChatResponse.model_validate(submitted.json())
            self.assertIn("Which SAP OData entity", asked.message)
            self.assertIn("A_SalesOrderItem", asked.message)
            self.assertNotIn("sap_odata_form", asked.phase_data)
            blob.upload_blob.assert_not_called()
            vault.store_secret.assert_called_once()
            self.assertFalse(sap.get.call_args.kwargs["allow_redirects"])
            self.assertEqual(sap.get.call_args.args[0], SAP_URL)
            expected = b64encode(b"synthetic-sap-user:synthetic-sap-password").decode("ascii")
            self.assertEqual(sap.get.call_args.kwargs["headers"], {"Accept": "application/xml", "Authorization": f"Basic {expected}"})

            result = self.service.handle_message(self.sid, "A_SalesOrder")
            self.assertEqual(result.status, ChatStatus.ok, result.message)
            self.assertEqual(result.migration_phase, MigrationPhase.METADATA_EXTRACTED)
            self.assertEqual(result.phase_data["sap_metadata_csv"]["field_count"], 2)
            self.assertEqual(storage.call_args.args[:3], ("https://migrationstore.blob.core.windows.net", CSV_CONTAINER, CSV_PATH))
            rows = csv_rows(blob.upload_blob.call_args.args[0])
            self.assertEqual(tuple(rows[0]), COLUMNS)
            self.assertEqual([(row["tabname"], row["fieldname"]) for row in rows], [
                ("A_SalesOrder", "SalesOrder"), ("A_SalesOrder", "Amount"),
            ])
            self.assertEqual(rows[0]["silver_tabname"], "sales_order_header")
            self.assertEqual(rows[1]["datatype"], "Edm.Decimal")
            self.assertEqual(rows[1]["silver_datatype"], "Decimal(16,3)")

            previous_csv = blob.upload_blob.call_args.args[0]
            blob.download_blob.side_effect = None
            blob.download_blob.return_value.readall.return_value = previous_csv
            blob.download_blob.return_value.properties.etag = "first-export"
            second = self.service.handle_message(self.sid, "a_salesorderitem")
            self.assertEqual(second.status, ChatStatus.ok, second.message)
            self.assertEqual(second.phase_data["sap_metadata_csv"]["entity"], "A_SalesOrderItem")
            combined = csv_rows(blob.upload_blob.call_args.args[0])
            self.assertEqual(combined[:2], rows)
            self.assertEqual([(row["tabname"], row["fieldname"]) for row in combined[2:]], [
                ("A_SalesOrderItem", "SalesOrderItem"),
            ])
            vault.store_secret.assert_called_once()
            self.assertEqual(sap.get.call_args.args[0], SAP_URL)

            history = json.dumps(self.repo.get_raw_history(self.sid))
            self.assertIn("[SAP OData connection submitted]", history)
            for value in (SAP_CONNECTION["username"], SAP_CONNECTION["password"], expected):
                self.assertNotIn(value, history + submitted.text + result.model_dump_json())

            change = self.service.handle_message(self.sid, "Change SAP service")
            self.assertEqual(change.phase_data["sap_odata_form"]["service_name"], SAP_CONNECTION["service_name"])
            canceled = self.service.handle_message(self.sid, "Cancel SAP connection")
            self.assertNotIn("sap_odata_form", canceled.phase_data)
            self.model.bind_tools.return_value.invoke.assert_not_called()

    def test_new_service_continues_the_requested_table_without_replacing_a_working_connection_early(self):
        secret_name = f"sap-odata-{self.sid}"
        self.repo.patch_phase_data(self.sid, {"sap_odata_request": {"secret_name": secret_name}})
        vault = Mock()
        vault.get_secret.return_value = json.dumps({"url": SAP_URL, "headers": {"Authorization": "Basic synthetic"}})
        custom_url = SAP_URL.replace("API_SALES_ORDER_SRV", "Z_TABLE_METADATA_SRV")
        custom_xml = XML.replace(b'Name="A_SalesOrderItem"', b'Name="VBAP"')
        previous = ODataMetadata(XML).rows("A_SalesOrder")
        with (
            patch.object(self.service, "_build_secrets_backend", return_value=vault),
            patch.object(self.service, "_get_azure_credential", return_value=MagicMock()),
            patch("app.agents.sap_metadata.fetch_metadata", side_effect=[XML, XML, custom_xml]) as fetch,
            patch("app.agents.sap_metadata.BlobClient", new_callable=MagicMock) as storage,
        ):
            requested = self.service.handle_message(self.sid, "Could you get SAP metadata for table VBAP?")
            self.assertEqual(requested.status, ChatStatus.error)
            self.assertIn("in the connection form", requested.message)
            self.assertIn("sap_odata_form", requested.phase_data)
            storage.assert_not_called()

            unmatched = self.service.handle_message(self.sid, f"curl '{SAP_URL}' -H 'Authorization: Basic synthetic'")
            self.assertEqual(unmatched.status, ChatStatus.error)
            vault.store_secret.assert_not_called()
            storage.assert_not_called()

            blob = storage.return_value.__enter__.return_value
            blob.download_blob.return_value.readall.return_value = csv_bytes(previous)
            blob.download_blob.return_value.properties.etag = "first-export"
            alternate = SapODataInput(**{**SAP_CONNECTION, "service_name": "Z_TABLE_METADATA_SRV"})
            exported = self.service.handle_message(self.sid, "", sap_odata=alternate)
            self.assertEqual(exported.status, ChatStatus.ok, exported.message)
            self.assertEqual(exported.phase_data["sap_metadata_csv"]["entity"], "VBAP")
            self.assertEqual(fetch.call_args.args[0].url, custom_url)
            vault.store_secret.assert_called_once()
            combined = csv_rows(blob.upload_blob.call_args.args[0])
            self.assertEqual(combined[:len(previous)], previous)
            self.assertEqual(combined[-1]["tabname"], "VBAP")
        self.model.bind_tools.return_value.invoke.assert_not_called()

    def test_rejected_credentials_keep_the_form_open_and_do_not_write_to_key_vault(self):
        with (
            patch.object(self.service, "_build_secrets_backend") as vault,
            patch("app.services.sap.odata.requests.Session", new_callable=MagicMock) as http,
        ):
            http.return_value.__enter__.return_value.get.return_value.__enter__.return_value.status_code = 401
            response = self.client.post(f"/v1/chat/{self.sid}/message", json={"sap_odata": SAP_CONNECTION})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("SAP rejected the connection", response.json()["message"])
            self.assertIn("sap_odata_form", response.json()["phase_data"])
            vault.return_value.store_secret.assert_not_called()

            invalid = {**SAP_CONNECTION, "password": {"value": "synthetic-invalid-password"}}
            response = self.client.post(f"/v1/chat/{self.sid}/message", json={"sap_odata": invalid})
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("synthetic-invalid-password", response.text)

    def test_legacy_chat_reconnects_azure_and_resumes_sap_after_restart(self):
        config = self.repo.get_session(self.sid)["phase_data"]["vault_config"]
        config["azure_credentials"].pop("client_secret")
        config["azure_credentials_in_vault"] = True
        self.repo.patch_phase_data(self.sid, {"vault_config": config})
        path = f"/v1/chat/{self.sid}/message"
        prompt = self.client.post(path, json={"message": "Generate SAP metadata CSV"}).json()
        self.assertTrue(prompt["phase_data"]["azure_reconnect_required"])
        self.assertIn("sap_odata_form", prompt["phase_data"])

        with patch("app.agents.sap_metadata.fetch_metadata") as fetch:
            blocked = self.client.post(path, json={"sap_odata": SAP_CONNECTION}).json()
            self.assertIn("Reconnect Azure", blocked["message"])
            fetch.assert_not_called()

        secret = "synthetic-reconnected-azure-secret"
        invalid = self.client.post(path, json={"azure_client_secret": {"value": secret}})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn(secret, invalid.text)
        with (
            patch("azure.mgmt.subscription.SubscriptionClient") as subscription,
            patch.object(self.service, "_store_secrets", return_value=([], [])),
        ):
            subscription.return_value.__enter__.return_value.subscriptions.get.return_value.display_name = "Test subscription"
            reconnected = self.client.post(path, json={"azure_client_secret": secret})

        self.assertEqual(reconnected.status_code, 200)
        self.assertIn("Continue with the SAP", reconnected.json()["message"])
        self.assertNotIn("azure_reconnect_required", reconnected.json()["phase_data"])
        self.assertIn("sap_odata_form", reconnected.json()["phase_data"])
        self.assertNotIn("azure_client_secret_encrypted", reconnected.text)
        saved = self.repo.get_session(self.sid)["phase_data"]["vault_config"]
        self.assertIn("azure_client_secret_encrypted", saved)
        self.assertNotIn(secret, json.dumps(saved) + reconnected.text + json.dumps(self.repo.get_raw_history(self.sid)))
        history = self.client.get(f"/v1/chat/{self.sid}/history").json()["history"]
        self.assertIn("[Azure reconnection submitted]", [entry["content"] for entry in history])
        self.assertNotIn(secret, json.dumps(history))

        with (
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=self.model),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            self.service = MigrationOrchestratorService(settings=self.settings, session_repo=self.repo, source_registry=SourceSystemRegistry())
        self.addCleanup(self.service._checkpointer.conn.close)
        self.assertEqual(self.service._session_azure_creds(self.sid)["client_secret"], secret)
        with (
            patch.object(self.service, "_build_secrets_backend") as vault,
            patch("app.agents.sap_metadata.fetch_metadata", return_value=XML),
        ):
            resumed = self.client.post(path, json={"sap_odata": SAP_CONNECTION}).json()
            self.assertIn("Which SAP OData entity", resumed["message"])
            vault.return_value.store_secret.assert_called_once()
        self.model.bind_tools.return_value.invoke.assert_not_called()

    def test_gateway_connect_timeout_keeps_the_sap_form_and_does_not_save_credentials(self):
        with (
            patch.object(self.service, "_build_secrets_backend") as vault,
            patch("app.services.sap.odata.requests.Session") as http,
        ):
            http.return_value.__enter__.return_value.get.side_effect = ConnectTimeout()
            response = self.client.post(f"/v1/chat/{self.sid}/message", json={"sap_odata": SAP_CONNECTION}).json()
            self.assertIn("`sap.example:44300` timed out", response["message"])
            self.assertIn("VPN or private network route", response["message"])
            self.assertIn("sap_odata_form", response["phase_data"])
            vault.return_value.store_secret.assert_not_called()

    def test_gateway_tls_rejection_explains_expiry_or_name_mismatch(self):
        for code, message in ((10, "has expired"), (64, "does not match")):
            with (
                self.subTest(verify_code=code),
                patch.object(self.service, "_build_secrets_backend") as vault,
                patch("app.services.sap.odata.requests.Session") as http,
            ):
                verification = ssl.SSLCertVerificationError("certificate verify failed")
                verification.verify_code = code
                error = SSLError("HTTPS request failed")
                error.__context__ = verification
                http.return_value.__enter__.return_value.get.side_effect = error

                response = self.client.post(f"/v1/chat/{self.sid}/message", json={"sap_odata": SAP_CONNECTION}).json()
                self.assertIn(message, response["message"])
                self.assertIn("`sap.example:44300`", response["message"])
                self.assertIn("sap_odata_form", response["phase_data"])
                vault.return_value.store_secret.assert_not_called()

    def test_chat_history_restores_prompts_and_still_redacts_secret_assignments(self):
        message = "Enter your password in the connection form.\n\nclient_secret: <secret value>"
        self.repo.append_message(self.sid, "assistant", message)
        with closing(sqlite3.connect(self.settings.sqlite_path_obj)) as conn, conn:
            conn.execute("UPDATE conversation_history SET redacted_content = ? WHERE session_id = ?",
                         ("Enter your password [REDACTED] the connection form.\n\nclient_secret: [REDACTED] value>", self.sid))
        self.repo.append_message(self.sid, "assistant", "client_secret: synthetic-value")
        history = self.client.get(f"/v1/chat/{self.sid}/history").json()["history"]
        self.assertEqual([entry["content"] for entry in history], [message, "client_secret: [REDACTED]"])

    def test_chat_rejects_a_different_origin_before_the_sap_request(self):
        url = SAP_URL.replace("sap.example", "other.example")
        with patch("app.services.sap.odata.requests.Session") as http:
            result = self.service.handle_message(self.sid, f"curl '{url}' -H 'Authorization: Basic synthetic-secret'")
        self.assertEqual(result.status, ChatStatus.error)
        self.assertIn("SAP_ODATA_ALLOWED_ORIGINS", result.message)
        self.assertNotIn("synthetic-secret", json.dumps(self.repo.get_raw_history(self.sid)))
        http.assert_not_called()

    def test_concurrent_upload_reloads_and_preserves_other_entities(self):
        metadata = ODataMetadata(XML)
        orders, items = metadata.rows("A_SalesOrder"), metadata.rows("A_SalesOrderItem")
        blob = Mock()
        old, updated = Mock(), Mock()
        old.readall.return_value = csv_bytes([])
        old.properties.etag = "old-etag"
        updated.readall.return_value = csv_bytes(items)
        updated.properties.etag = "new-etag"
        blob.download_blob.side_effect = [old, updated]
        blob.upload_blob.side_effect = [ResourceModifiedError(), None]
        update_blob_bytes(blob, lambda existing: merge_entity(existing, orders), "text/csv")
        upload = blob.upload_blob.call_args
        self.assertEqual(upload.kwargs["match_condition"], MatchConditions.IfNotModified)
        self.assertEqual(upload.kwargs["etag"], "new-etag")
        self.assertEqual({row["tabname"] for row in csv_rows(upload.args[0])}, {"A_SalesOrder", "A_SalesOrderItem"})
