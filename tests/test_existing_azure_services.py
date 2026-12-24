import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from azure.core.exceptions import HttpResponseError, ODataV4Format, ResourceNotFoundError

from app.agents.azure_deployment import ResourceGroupReadDenied
from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.agents.secrets_tools import AzureKeyVaultBackend
from app.agents.source_registry import SourceSystemRegistry
from app.config import Settings
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import MigrationPhase


class ExistingAzureServicesTest(unittest.TestCase):
    def setUp(self):
        self.db = Path("var").resolve() / f"test-resource-reuse-{uuid4().hex}.db"
        self.addCleanup(self.db.unlink, missing_ok=True)
        tenant, client, self.subscription = (str(uuid4()) for _ in range(3))
        settings = Settings(
            _env_file=None, app_env="development", allow_server_azure_target=True,
            azure_tenant_id=tenant, azure_client_id=client,
            azure_subscription_id=self.subscription, azure_client_secret="synthetic-test-secret",
        )
        self.repo = SessionRepository(self.db)
        with (
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=Mock()),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            self.service = MigrationOrchestratorService(
                settings=settings, session_repo=self.repo, source_registry=SourceSystemRegistry(),
            )
        self.sid = self.service.create_session().session_id
        self.group = "rg-customer-dev"
        self.repo.update_phase(
            self.sid, MigrationPhase.AZURE_AUTHENTICATED,
            phase_data_patch={
                "azure_target": {"id": str(uuid4()), "source": "server", "tenant_id": tenant,
                                 "client_id": client, "subscription_id": self.subscription},
                "cloud_region": "centralus",
                "resource_choices": {"resource_group": {"name": self.group, "mode": "existing"}},
            },
            cloud_provider="azure",
        )

    def say(self, text):
        return self.service.handle_message(self.sid, text)

    def approve(self, response):
        self.assertEqual(len(response.pending_approvals), 1, response.message)
        return self.service.handle_message(self.sid, "", response.pending_approvals[0].approval_id, True)

    def test_lookup_by_user_input_with_no_resource_group_read(self):
        denied = HttpResponseError("Forbidden")
        denied.status_code = 403
        vault = Mock()
        vault.get_vault.return_value = {"uri": "https://team-vault.vault.azure.net"}

        def lookup(session, tool, args):
            self.assertEqual((session, tool, args["resource_group"]), (self.sid, "select_key_vault", self.group))
            if args["vault_name"] == "denied-vault":
                raise denied
            if args["vault_name"] == "missing-vault":
                raise ResourceNotFoundError("Not found")
            self.assertEqual(args["vault_name"], "team-vault")
            return vault.get_vault.return_value

        with (
            patch.object(self.service._deployment, "check_group", side_effect=ResourceGroupReadDenied("Group read denied")) as group_check,
            patch.object(self.service, "_lookup_named_resource", side_effect=lookup) as resource_check,
            patch.object(self.service, "_build_secrets_backend", return_value=vault),
        ):
            self.assertIn("Use existing services", self.say("Retry").suggestions)
            self.assertIn("Key Vault name or resource ID", self.say("Use existing services").message)
            self.assertFalse(self.say(f"/subscriptions/{uuid4()}/resourceGroups/{self.group}/providers/Microsoft.KeyVault/vaults/team-vault").pending_approvals)
            self.assertFalse(resource_check.called)

            failure = self.say("denied-vault")
            self.assertIn("Key Vault metadata lookup (HTTP 403)", failure.message)
            self.assertIn("https://denied-vault.vault.azure.net", failure.message)
            self.assertNotIn("Create new", failure.suggestions)
            self.assertFalse(failure.pending_approvals)
            missing = self.say("missing-vault")
            self.assertIn("Create new", missing.suggestions)
            self.assertFalse(missing.pending_approvals)
            creation = self.say("Create new")
            self.assertEqual(creation.pending_approvals[0].tool_args["vault_name"], "missing-vault")
            self.assertEqual(creation.pending_approvals[0].tool_args["mode"], "new")
            vault.create_vault.assert_not_called()

            existing_id = f"/subscriptions/{self.subscription}/resourceGroups/{self.group}/providers/Microsoft.KeyVault/vaults/team-vault"
            existing = self.say(existing_id)
            self.assertEqual(self.approve(creation).status, "error")
            self.assertEqual(existing.pending_approvals[0].tool_args["mode"], "existing")
            verified = self.approve(existing)
            self.assertEqual(verified.migration_phase, MigrationPhase.VAULT_SETUP)
            vault.get_vault.assert_called_once_with(self.group, "team-vault")
            vault.check_secret_access.assert_called_once_with("https://team-vault.vault.azure.net")
            vault.create_vault.assert_not_called()
            group_check.assert_called_once()

    def test_attach_explicit_vault_uri_after_arm_denial(self):
        denied = HttpResponseError("Forbidden")
        denied.status_code = 403
        vault = Mock()
        url = "https://team-vault.vault.azure.net"
        with (
            patch.object(self.service._deployment, "check_group", side_effect=ResourceGroupReadDenied("Group read denied")),
            patch.object(self.service, "_lookup_named_resource", side_effect=denied) as arm,
            patch.object(self.service, "_build_secrets_backend", return_value=vault),
        ):
            self.assertIn("Use existing services", self.say("Retry").suggestions)
            self.say("Use existing services")
            self.assertFalse(self.say("team-vault").pending_approvals)
            for invalid in (f"{url}.example.com", f"{url}/secrets/password", f"{url}:443", "http://team-vault.vault.azure.net"):
                self.assertFalse(self.say(invalid).pending_approvals)
            vault.check_secret_access.assert_not_called()

            plan = self.say(url + "/")
            self.assertIn("can list secrets", plan.message)
            self.assertNotIn("vault_uri", self.repo.get_session(self.sid)["phase_data"]["vault_config"])
            result = self.approve(plan)
            self.assertEqual(result.migration_phase, MigrationPhase.VAULT_SETUP, result.message)
            self.assertEqual(result.phase_data["vault_config"]["vault_uri"], url)
            arm.assert_called_once()
            vault.get_vault.assert_not_called()
            vault.create_vault.assert_not_called()
            self.assertEqual([call.args for call in vault.check_secret_access.call_args_list], [(url,), (url,)])

    def test_data_plane_denial_blocks_or_invalidates_vault_approval(self):
        firewall = HttpResponseError("Forbidden")
        firewall.status_code = 403
        firewall.error = ODataV4Format({"code": "Forbidden", "innererror": {"code": "ForbiddenByFirewall"}})
        rbac = HttpResponseError("Forbidden")
        rbac.status_code = 403
        rbac.error = ODataV4Format({"code": "Forbidden", "innererror": {"code": "ForbiddenByRbac"}})
        vault = Mock()
        vault.check_secret_access.side_effect = [firewall, None, rbac]
        url = "https://team-vault.vault.azure.net"
        with patch.object(self.service, "_build_secrets_backend", return_value=vault):
            self.say("Use existing services")
            blocked = self.say(url)
            self.assertFalse(blocked.pending_approvals)
            self.assertIn("ForbiddenByFirewall", blocked.message)
            self.assertIn("private endpoint", blocked.message)
            result = self.approve(self.say("Retry"))
            self.assertEqual(result.status, "error", result.message)
            self.assertIn("ForbiddenByRbac", result.message)
            self.assertIn("Key Vault Secrets User", result.message)
            self.assertNotIn("vault_uri", result.phase_data["vault_config"])
            vault.create_vault.assert_not_called()

    def test_secret_read_preserves_azure_denials(self):
        denied = HttpResponseError("Forbidden")
        denied.status_code = 403
        backend = AzureKeyVaultBackend()
        with (
            patch.object(backend, "_get_credential", return_value=MagicMock()),
            patch("azure.keyvault.secrets.SecretClient") as client,
        ):
            client.return_value.__enter__.return_value.get_secret.side_effect = [
                ResourceNotFoundError("Missing secret"), denied,
            ]
            self.assertIsNone(backend.get_secret("team-vault", "source-password"))
            with self.assertRaises(HttpResponseError) as raised:
                backend.get_secret("team-vault", "source-password")
            self.assertIs(raised.exception, denied)

    def test_existing_storage_container_creation_needs_explicit_approval(self):
        self.repo.update_phase(
            self.sid, MigrationPhase.VAULT_SETUP,
            phase_data_patch={"vault_config": {"vault_uri": "https://team-vault.vault.azure.net",
                                               "creds_stored": True, "resource_group": self.group}},
        )
        blobs = MagicMock()
        blobs.__enter__.return_value = blobs
        missing = ResourceNotFoundError("Container not found")
        missing.error_code = "ContainerNotFound"

        def container(name):
            handle = Mock()
            if name == "bronze":
                handle.get_container_properties.side_effect = missing
            return handle

        blobs.get_container_client.side_effect = container
        with (
            patch.object(self.service, "_lookup_named_resource", return_value=SimpleNamespace(
                is_hns_enabled=True, location="centralus",
            )),
            patch.object(self.service, "_blob_client", return_value=blobs) as open_blob,
        ):
            self.assertIn("Create missing containers", self.say("clientstorage").suggestions)
            self.assertFalse(self.say("yes").pending_approvals)
            plan = self.say("Create missing containers")
            self.assertEqual(plan.pending_approvals[0].tool_args["missing_containers"], ["bronze"])
            blobs.create_container.assert_not_called()
            result = self.approve(plan)
            self.assertEqual(result.migration_phase, MigrationPhase.STORAGE_PROVISIONED, result.message)
            self.assertEqual(result.phase_data["storage_config"]["storage_account"], "clientstorage")
            blobs.create_container.assert_called_once_with("bronze")
            self.assertTrue(all(call.args == (self.sid, "clientstorage") for call in open_blob.call_args_list))
