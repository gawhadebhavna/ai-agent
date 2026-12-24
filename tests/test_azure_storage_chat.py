import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from azure.core.exceptions import HttpResponseError, ODataV4Format, ResourceNotFoundError
from langchain_core.messages import AIMessage

from app.agents.migration_orchestrator import MigrationOrchestratorService
from app.agents.source_registry import SourceSystemRegistry
from app.config import Settings
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import ChatStatus, MigrationPhase


class AzureStorageChatTest(unittest.TestCase):
    def setUp(self):
        db = Path("var").resolve() / f"test-storage-chat-{uuid4().hex}.db"
        self.addCleanup(db.unlink, missing_ok=True)
        self.addCleanup(db.with_suffix(".azure-key").unlink, missing_ok=True)
        self.group = "rg-migration-test"
        settings = Settings(
            _env_file=None, sqlite_path=str(db), azure_resource_group=self.group,
            azure_tenant_id=str(uuid4()), azure_client_id=str(uuid4()),
            azure_subscription_id=str(uuid4()), azure_client_secret="test-secret",
        )
        self.chat_credentials = {
            "tenant_id": str(uuid4()), "client_id": str(uuid4()),
            "client_secret": "synthetic-chat-secret", "subscription_id": str(uuid4()),
        }
        self.repo = SessionRepository(db)
        self.model = Mock()
        with (
            patch("app.agents.migration_orchestrator.build_runtime_chat_model", return_value=self.model),
            patch.object(MigrationOrchestratorService, "_init_mcp"),
        ):
            self.service = MigrationOrchestratorService(
                settings=settings, session_repo=self.repo, source_registry=SourceSystemRegistry(),
            )
        self.addCleanup(self.service._checkpointer.conn.close)
        self.sid = self.service.create_session().session_id
        self.repo.update_phase(
            self.sid, MigrationPhase.AZURE_AUTHENTICATED, cloud_provider="azure", source_system="sap_s4",
            phase_data_patch={"cloud_region": "eastus", "vault_config": {
                "resource_group": self.group, "azure_authenticated": True, "azure_credentials": self.chat_credentials,
            }},
        )

    def ask_for_tool(self, message, name, **args):
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": str(uuid4())}],
        )
        return self.service.handle_message(self.sid, message)

    def approve(self, response):
        self.assertEqual(len(response.pending_approvals), 1, response.message)
        return self.service.handle_message(self.sid, "", response.pending_approvals[0].approval_id, True)

    def configure_vault(self):
        self.repo.patch_phase_data(self.sid, {"vault_config": {
            "vault_uri": "https://migration-vault.vault.azure.net", "vault_name": "migration-vault",
            "resource_group": self.group, "azure_authenticated": True, "azure_credentials": self.chat_credentials,
        }})

    def mock_existing_storage(self):
        cloud = MagicMock()
        cloud.__enter__.return_value = cloud
        cloud.storage_accounts.get_properties.return_value = SimpleNamespace(
            location="eastus", kind="StorageV2", tags={"migration-session": "different-session"},
        )
        return cloud

    @staticmethod
    def denied():
        error = HttpResponseError("Private Azure diagnostics")
        error.status_code = 403
        error.error = ODataV4Format({"code": "AuthorizationFailed"})
        return error

    def test_list_vaults_reports_group_results_and_denials(self):
        key_vault = MagicMock()
        key_vault.__enter__.return_value = key_vault
        key_vault.vaults.list_by_resource_group.side_effect = [
            [SimpleNamespace(
                name="migration-vault", location="eastus",
                id=f"/subscriptions/sub/resourceGroups/{self.group}/providers/Microsoft.KeyVault/vaults/migration-vault",
            )],
            self.denied(),
        ]
        with patch("azure.mgmt.keyvault.KeyVaultManagementClient", return_value=key_vault):
            listed = self.ask_for_tool("Can you list the current Key Vault names?", "list_key_vaults")
            blocked = self.ask_for_tool("List Key Vaults", "list_key_vaults")
        self.assertIn(f"**{self.group}**", listed.message)
        self.assertIn("`migration-vault`", listed.message)
        self.assertFalse(listed.pending_approvals)
        self.assertEqual(blocked.status, ChatStatus.error)
        self.assertIn("HTTP 403, AuthorizationFailed", blocked.message)
        self.assertNotIn("Private Azure diagnostics", blocked.message)
        self.assertEqual(self.model.bind_tools.return_value.invoke.call_count, 1)

    def test_storage_waits_for_approval_and_retries_missing_containers(self):
        self.configure_vault()
        cloud = MagicMock()
        cloud.__enter__.return_value = cloud
        cloud.storage_accounts.get_properties.side_effect = [
            ResourceNotFoundError(), SimpleNamespace(tags={"migration-session": self.sid}, location="eastus"),
        ]
        cloud.blob_containers.get.side_effect = [object(), object(), ResourceNotFoundError(), ResourceNotFoundError()]
        cloud.blob_containers.create.side_effect = [None, None, self.denied(), None, None]
        cloud.storage_accounts.list_keys.return_value.keys = [SimpleNamespace(value="synthetic-storage-key")]

        with (
            patch("azure.mgmt.storage.StorageManagementClient", return_value=cloud) as storage_client,
            patch.object(self.service, "_build_secrets_backend") as secrets_backend,
        ):
            secrets_backend.return_value.store_secret.side_effect = [None, self.denied()]
            plan = self.ask_for_tool("Create storage", "provision_storage")
            self.assertEqual(plan.status, ChatStatus.approval_required)
            account = plan.pending_approvals[0].tool_args["Storage account"]
            self.service.handle_message(self.sid, "", str(uuid4()), True)
            storage_client.assert_not_called()

            blocked = self.approve(plan)
            self.assertEqual(blocked.status, ChatStatus.error)
            self.assertIn("create container `bronze`", blocked.message)
            self.assertIn("HTTP 403, AuthorizationFailed", blocked.message)
            self.assertEqual(blocked.migration_phase, MigrationPhase.VAULT_SETUP)
            self.assertNotIn("storage_config", blocked.phase_data)
            self.assertIn("Create storage", blocked.suggestions)
            secrets_backend.assert_not_called()

            retry = self.ask_for_tool("Create storage", "provision_storage")
            self.assertEqual(retry.pending_approvals[0].tool_args["Storage account"], account)
            ready = self.approve(retry)
            self.assertEqual(ready.status, ChatStatus.ok, ready.message)
            self.assertEqual(ready.migration_phase, MigrationPhase.STORAGE_PROVISIONED)
            self.assertEqual(ready.phase_data["storage_config"]["storage_account"], account)
            self.assertIn("Saved `storage-account-name` to Key Vault", ready.message)
            self.assertIn("Could not save all storage details", ready.message)
            self.assertNotIn("`storage-connection-string`", ready.message)
            self.assertNotIn("synthetic-storage-key", ready.message)
            cloud.storage_accounts.begin_create.assert_called_once()
            calls = cloud.blob_containers.create.call_args_list
            self.assertEqual([call.args[2] for call in calls], ["landing", "metadata", "bronze", "bronze", "silver"])
            self.assertEqual(secrets_backend.return_value.store_secret.call_count, 2)
            self.assertEqual(self.model.bind_tools.return_value.invoke.call_count, 2)

    def test_sign_in_and_resource_group_replies_match_the_available_choices(self):
        self.repo.patch_phase_data(self.sid, {"vault_config": {"azure_credentials": self.chat_credentials}})
        with patch("azure.mgmt.subscription.SubscriptionClient") as subscriptions:
            subscriptions.return_value.__enter__.return_value.subscriptions.get.return_value.display_name = "Test subscription"
            verified = self.service.handle_message(self.sid, "Verify Azure credentials")
        self.assertIn("Which Azure resource group", verified.message)
        self.assertIn(f"Use {self.group}", verified.suggestions)
        self.assertNotIn("Create a new Key Vault", verified.suggestions)

        group_selected = self.service.handle_message(self.sid, f"Use {self.group}")
        self.assertIn("would you like to create a Key Vault or use an existing one", group_selected.message)
        self.assertIn("Create a new Key Vault", group_selected.suggestions)
        self.assertIn("Use an existing Key Vault", group_selected.suggestions)
        self.assertNotIn(f"Use {self.group}", group_selected.suggestions)
        self.model.bind_tools.return_value.invoke.assert_not_called()

    def test_region_stops_for_chat_credentials_even_with_configured_server_identity(self):
        self.sid = self.service.create_session().session_id
        self.repo.update_phase(
            self.sid, MigrationPhase.SOURCE_CONFIGURED, source_system="sap_s4", cloud_provider="azure",
        )
        credentials = self.chat_credentials
        with (
            patch("azure.identity.ClientSecretCredential") as identity,
            patch("azure.mgmt.subscription.SubscriptionClient", new_callable=MagicMock) as subscriptions,
            patch("azure.mgmt.keyvault.KeyVaultManagementClient", new_callable=MagicMock) as vaults,
        ):
            region = self.ask_for_tool("East US", "set_cloud_target", provider="azure", region="eastus")
            self.assertEqual(region.migration_phase, MigrationPhase.CLOUD_SELECTED)
            for field in credentials:
                self.assertIn(f"{field}:", region.message)
            self.assertNotIn(f"Use {self.group}", region.suggestions)

            blocked = self.service.handle_message(self.sid, "List Key Vaults")
            self.assertIn("tenant_id:", blocked.message)
            subscriptions.assert_not_called()
            identity.assert_not_called()
            vaults.assert_not_called()

            partial = self.service.handle_message(
                self.sid, f"tenant_id: {credentials['tenant_id']}\nclient_id: {credentials['client_id']}",
            )
            self.assertIn("client_secret:", partial.message)
            self.assertIn("subscription_id:", partial.message)
            self.assertNotIn("tenant_id:", partial.message)
            subscriptions.assert_not_called()
            identity.assert_not_called()

            subscription = subscriptions.return_value.__enter__.return_value
            subscription.subscriptions.get.return_value.display_name = "Chat subscription"
            verified = self.service.handle_message(
                self.sid, f"client_secret: {credentials['client_secret']}\nsubscription_id: {credentials['subscription_id']}",
            )
            identity.assert_called_once_with(credentials["tenant_id"], credentials["client_id"], credentials["client_secret"])
            subscription.subscriptions.get.assert_called_once_with(credentials["subscription_id"])
            self.assertEqual(verified.migration_phase, MigrationPhase.AZURE_AUTHENTICATED)
            self.assertIn("Chat subscription", verified.message)
            self.assertIn(f"Use {self.group}", verified.suggestions)
            self.assertNotIn(credentials["client_secret"], verified.model_dump_json())

            group = self.service.handle_message(self.sid, f"Use {self.group}")
            self.assertIn("Use an existing Key Vault", group.suggestions)
            self.service.handle_message(self.sid, "List Key Vaults")
            self.assertEqual(vaults.call_args.args[1], credentials["subscription_id"])

    def test_previously_verified_server_chat_can_reconnect_before_using_vault(self):
        self.repo.patch_phase_data(self.sid, {"vault_config": {
            "resource_group": self.group, "azure_authenticated": True,
        }})
        with (
            patch("azure.identity.ClientSecretCredential") as identity,
            patch("azure.mgmt.subscription.SubscriptionClient", new_callable=MagicMock) as subscriptions,
        ):
            stale = self.ask_for_tool("migration-vault", "use_existing_vault", vault_name="migration-vault")
            self.assertIn("tenant_id:", stale.message)
            self.assertEqual(stale.migration_phase, MigrationPhase.CLOUD_SELECTED)
            identity.assert_not_called()

            subscriptions.return_value.__enter__.return_value.subscriptions.get.return_value.display_name = "Chat subscription"
            recovered = self.service.handle_message(
                self.sid, "\n".join(f"{field}: {value}" for field, value in self.chat_credentials.items()),
            )
            self.assertEqual(recovered.migration_phase, MigrationPhase.AZURE_AUTHENTICATED)
            self.assertIn("Use an existing Key Vault", recovered.suggestions)

    def test_vault_in_different_tenant_requires_the_vault_tenants_credentials(self):
        foreign_vault = SimpleNamespace(
            name="migration-vault", location="eastus",
            id=f"/subscriptions/sub/resourceGroups/{self.group}/providers/Microsoft.KeyVault/vaults/migration-vault",
            properties=SimpleNamespace(tenant_id=str(uuid4())),
        )
        with (
            patch("azure.mgmt.keyvault.KeyVaultManagementClient", new_callable=MagicMock) as management,
            patch.object(self.service, "_build_secrets_backend") as secrets,
        ):
            management.return_value.__enter__.return_value.vaults.get.return_value = foreign_vault
            result = self.ask_for_tool("migration-vault", "use_existing_vault", vault_name="migration-vault")
        self.assertEqual(result.status, ChatStatus.error)
        self.assertIn("belongs to a different Microsoft Entra tenant", result.message)
        self.assertNotIn("additionally_allowed_tenants", result.message)
        self.assertNotIn("vault_uri", result.phase_data["vault_config"])
        secrets.assert_not_called()
    def test_bare_name_after_reuse_uses_existing_storage_without_writes(self):
        self.configure_vault()
        cloud = self.mock_existing_storage()
        with patch("azure.mgmt.storage.StorageManagementClient", return_value=cloud) as client:
            prompt = self.service.handle_message(self.sid, "Use existing storage")
            self.assertIn("existing Azure storage account name", prompt.message)
            client.assert_not_called()

            attached = self.service.handle_message(self.sid, "existingstore")
        self.assertFalse(attached.pending_approvals)
        self.assertEqual(attached.migration_phase, MigrationPhase.STORAGE_PROVISIONED, attached.message)
        self.assertEqual(attached.phase_data["storage_config"]["storage_account"], "existingstore")
        cloud.storage_accounts.get_properties.assert_called_once_with(self.group, "existingstore")
        cloud.storage_accounts.begin_create.assert_not_called()
        cloud.blob_containers.create.assert_not_called()
        cloud.storage_accounts.list_keys.assert_not_called()
        self.model.bind_tools.return_value.invoke.assert_not_called()

    def test_switching_to_reuse_discards_pending_account_creation(self):
        self.configure_vault()
        cloud = self.mock_existing_storage()
        with patch("azure.mgmt.storage.StorageManagementClient", return_value=cloud):
            new_account = self.ask_for_tool("Create storage", "provision_storage")
            self.assertEqual(new_account.status, ChatStatus.approval_required)
            switched = self.service.handle_message(self.sid, "use existing existingstore, do not create new")
            self.approve(new_account)
        self.assertEqual(switched.migration_phase, MigrationPhase.STORAGE_PROVISIONED, switched.message)
        self.assertFalse(switched.pending_approvals)
        cloud.storage_accounts.begin_create.assert_not_called()
        cloud.blob_containers.create.assert_not_called()

    def test_missing_existing_storage_never_falls_back_to_account_creation(self):
        self.configure_vault()
        cloud = self.mock_existing_storage()
        cloud.storage_accounts.get_properties.side_effect = ResourceNotFoundError()
        with patch("azure.mgmt.storage.StorageManagementClient", return_value=cloud):
            result = self.service.handle_message(self.sid, "use existing unknownstore")
            fallback = self.ask_for_tool("Can we still use that account?", "provision_storage")
        self.assertEqual(result.status, ChatStatus.error)
        self.assertIn("Azure did not find `unknownstore`", result.message)
        self.assertFalse(result.pending_approvals)
        self.assertFalse(fallback.pending_approvals)
        self.assertEqual(fallback.migration_phase, MigrationPhase.VAULT_SETUP)
        cloud.storage_accounts.begin_create.assert_not_called()

    def test_existing_storage_only_creates_containers_on_current_approval(self):
        self.configure_vault()
        cloud = self.mock_existing_storage()
        absent = {"bronze"}

        def get_container(group, account, container):
            if container in absent:
                raise ResourceNotFoundError()

        cloud.blob_containers.get.side_effect = get_container
        with patch("azure.mgmt.storage.StorageManagementClient", return_value=cloud):
            checked = self.service.handle_message(self.sid, "use existing storage existingstore")
            self.assertIn("`bronze`", checked.message)
            self.assertIn("Create missing containers", checked.suggestions)
            self.assertFalse(checked.pending_approvals)

            plan = self.service.handle_message(self.sid, "Create missing containers")
            self.assertEqual(plan.pending_approvals[0].tool_args["Containers"], "bronze")
            cloud.blob_containers.create.assert_not_called()
            absent.add("silver")
            result = self.approve(plan)
            self.assertIn("`silver`", result.message)
            self.assertNotEqual(result.migration_phase, MigrationPhase.STORAGE_PROVISIONED)
            cloud.blob_containers.create.assert_not_called()

            revised = self.service.handle_message(self.sid, "Create missing containers")
            self.assertEqual(revised.pending_approvals[0].tool_args["Containers"], "bronze, silver")
            ready = self.approve(revised)
        self.assertEqual(ready.migration_phase, MigrationPhase.STORAGE_PROVISIONED, ready.message)
        self.assertEqual([call.args[:3] for call in cloud.blob_containers.create.call_args_list], [
            (self.group, "existingstore", "bronze"), (self.group, "existingstore", "silver"),
        ])
        cloud.storage_accounts.begin_create.assert_not_called()
