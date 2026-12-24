from __future__ import annotations

"""
Tools the chat agent uses to read and change migration state.

Every decision the user makes is recorded through a tool, and every cloud
resource is created through a tool gated by a human approval (LangGraph
interrupt). Tools return plain-text results the LLM relays to the user.
"""

import re
from typing import TYPE_CHECKING, Any, Literal

from azure.core.exceptions import AzureError, HttpResponseError, ResourceNotFoundError
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import interrupt

from app.agents.migration_progress import (
    AZURE_REGIONS,
    MigrationSnapshot,
    REGIONS_BY_PROVIDER,
    SAP_METADATA_ACTION,
    STORAGE_CHOICE_PROMPT,
    STORAGE_CONTAINERS,
    azure_credentials_prompt,
    azure_sign_in_prompt,
    normalize_region,
    vault_setup_prompt,
)
from app.core.logging import get_logger
from app.services.azure import azure_request_details

if TYPE_CHECKING:
    from app.agents.migration_orchestrator import MigrationOrchestratorService

logger = get_logger("migration.tools")

_AFFIRMATIVE = re.compile(
    r"^(y|yes|yeah|yep|yup|ok|okay|sure|approve[d]?|confirm(ed)?|go|go ahead|proceed|do it|create it|"
    r"looks good|lgtm|yes,? please|yes,? (go ahead|proceed|do it|create it|approve))[\s.!]*$",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"^(n|no|nope|cancel|stop|reject(ed)?|abort|decline[d]?|don'?t|do not|not now|no,? thanks?)[\s.!]*$",
    re.IGNORECASE,
)
_RG_NAME = re.compile(r"^[A-Za-z0-9_\-.()]{1,90}$")
_VAULT_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9-]{1,22}[A-Za-z0-9]$")
_STORAGE_NAME = re.compile(r"[a-z0-9]{3,24}")
_USE_EXISTING_STORAGE = re.compile(
    r"(?:use (?:an? )?existing|reuse) (?:azure )?(?:storage(?: account)?(?: (?:named )?`?(?P<named>[a-z0-9]{3,24})`?)?"
    r"|`?(?P<name>[a-z0-9]{3,24})`?)(?:,? do not create (?:a )?new(?: one)?)?",
)
_CREATE_STORAGE = re.compile(r"create (?:a )?(?:new )?(?:azure )?storage(?: account)?(?: (?:named )?`?(?P<name>[a-z0-9]{3,24})`?)?")


def route_azure_setup_message(snap: MigrationSnapshot, message: str, credentials_submitted: bool = False) -> tuple[str, dict] | None:
    """Keep the chat's setup buttons and short storage replies deterministic."""
    if snap.cloud_provider != "azure":
        return None
    text = message.strip().casefold().rstrip(".!")
    if not snap.cloud_region and (region := normalize_region("azure", text)):
        return "set_cloud_target", {"provider": "azure", "region": region}
    if (credentials_submitted and snap.cloud_target_set) or text in {"i have my credentials", "verify azure credentials"}:
        return "verify_azure_credentials", {}
    if text == "list key vaults":
        return "list_key_vaults", {}
    if not snap.vault_ready:
        if text == f"use {snap.resource_group.casefold()}":
            return "set_resource_group", {"name": snap.resource_group}
        if text == "use a different resource group":
            return "set_resource_group", {"name": None}
        if text == "create a new key vault":
            return "create_secrets_vault", {}
        return None
    if snap.storage_ready:
        return None
    if match := _USE_EXISTING_STORAGE.fullmatch(text):
        if match["name"] not in {"vault", "account", "container", "containers"}:
            return "use_existing_storage", {"account_name": match["named"] or match["name"]}
    if text == "create missing containers":
        return "create_missing_storage_containers", {}
    if snap.storage_reuse is not None:
        if match := _CREATE_STORAGE.fullmatch(text):
            return "provision_storage", {"account_name": match["name"]}
        name = text.strip("`\"'")
        if _STORAGE_NAME.fullmatch(name) and name not in {
            "yes", "okay", "retry", "cancel", "continue", "next", "approve", "reject", "proceed", "help", "thanks",
        }:
            return "use_existing_storage", {"account_name": name}
    return None


def _session_id(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _request_approval(
    action: str, title: str, details: dict[str, Any], resource_type: str
) -> tuple[bool, str]:
    """Pause the graph for user approval. Returns (approved, free_text_reply)."""
    lines = "\n".join(f"- **{k}:** `{v}`" for k, v in details.items())
    decision = interrupt({
        "action": action,
        "summary": title,
        "details": details,
        "cloud_resource_type": resource_type,
        "message": f"**Approval needed: {title}**\n\n{lines}\n\nUse **Approve** / **Reject** below, or tell me what to change.",
    })
    if isinstance(decision, dict) and decision.get("approved") is not None:
        return bool(decision["approved"]), ""
    reply = (decision.get("reply") if isinstance(decision, dict) else str(decision or "")) or ""
    answer = reply.strip()
    if _AFFIRMATIVE.fullmatch(answer):
        return True, ""
    if _NEGATIVE.fullmatch(answer):
        return False, ""
    return False, reply


def _not_approved(reply: str, tool_name: str) -> str:
    if reply:
        return (
            f"NOT EXECUTED. Instead of approving, the user replied: \"{reply}\". "
            f"Handle their reply (e.g. update settings with the right tool or answer the question). "
            f"Call {tool_name} again only if they still want it."
        )
    return "NOT EXECUTED. The user declined. Acknowledge it and ask what they would like to do instead."


def _explain_azure_error(exc: Exception) -> str:
    text = str(exc)
    if "AADSTS7000215" in text or "invalid client secret" in text.lower():
        return (
            "The client secret is invalid. It looks like the Secret **ID** was used instead of the secret "
            "**Value** (App registrations → Certificates & secrets → copy the *Value* column). "
            "Ask the user to paste `client_secret: <value>` again."
        )
    if "AADSTS700016" in text:
        return "The client_id (application ID) was not found in this tenant. Ask the user to double-check client_id and tenant_id."
    if "AADSTS90002" in text or "AADSTS900023" in text:
        return "The tenant_id is not valid. Ask the user to re-check the Directory (tenant) ID."
    if "AuthorizationFailed" in text:
        return (
            "The service principal lacks permission. It needs the **Contributor** role on the subscription "
            "(Subscriptions → Access control (IAM) → Add role assignment)."
        )
    if "ResourceGroupNotFound" in text:
        return "The resource group does not exist and could not be created; the service principal likely needs Contributor on the subscription."
    if "VaultAlreadyExists" in text or "already in use" in text.lower():
        return "That vault name is already taken globally."
    return text[:500]


def build_migration_tools(svc: "MigrationOrchestratorService") -> list:
    repo = svc._session_repo
    registry = svc._source_registry

    def session(sid: str) -> dict[str, Any]:
        return repo.get_session(sid) or {"phase_data": {}, "migration_phase": "INIT"}

    def patch_vault_config(sid: str, patch: dict[str, Any]) -> None:
        vault_config = dict(session(sid).get("phase_data", {}).get("vault_config", {}) or {})
        vault_config.update(patch)
        repo.patch_phase_data(sid, {"vault_config": vault_config})

    def current_phase(sid: str) -> str:
        return session(sid).get("migration_phase", "INIT")

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------

    @tool
    def select_source_system(source_id: Literal["sap_s4", "oracle"], config: RunnableConfig) -> str:
        """Record the source system to migrate from. Use 'sap_s4' for SAP S/4HANA or ECC, 'oracle' for Oracle Database."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if (snap.metadata_ready or snap.sap_metadata_csv) and snap.source_system and snap.source_system != source_id:
            return (
                f"ERROR: metadata has already been extracted from {snap.source_display}. "
                "Changing the source requires a new migration session."
            )
        plugin = registry.get_plugin(source_id)
        repo.update_phase(sid, current_phase(sid), phase_data_patch={"source_system": source_id}, source_system=source_id)
        fields = ", ".join(f"{f.key} ({f.label}{', secret' if f.secret else ''})" for f in plugin.required_cred_fields)
        return f"Saved source system: {plugin.display_name}. Connection fields needed later: {fields}."

    @tool
    def set_cloud_target(
        provider: Literal["azure", "aws", "gcp"], config: RunnableConfig, region: str | None = None
    ) -> str:
        """Record the target cloud provider and (when known) the region.

        Call it as soon as the user names a provider, even before they pick a region.
        region must be a region code, e.g. Azure 'centralus', 'eastus', 'westeurope';
        AWS 'us-east-1'; GCP 'us-central1'. Display names like 'Central US' are also accepted.
        """
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if region is None:
            if snap.vault_ready and snap.cloud_provider != provider:
                return f"ERROR: resources already exist in {snap.cloud_provider}; the provider cannot be changed now."
            patch = {"cloud_region": None} if snap.cloud_provider != provider else None
            repo.update_phase(sid, current_phase(sid), phase_data_patch=patch, cloud_provider=provider)
            return f"Saved provider: {provider.upper()}. Region not chosen yet."
        code = normalize_region(provider, region)
        if code is None:
            valid = ", ".join(REGIONS_BY_PROVIDER[provider].keys())
            return f"ERROR: '{region}' is not a known {provider} region. Valid codes: {valid}. Ask the user to pick one."
        if snap.vault_ready and (snap.cloud_provider != provider or snap.cloud_region != code):
            return (
                f"ERROR: resources already exist in {snap.cloud_provider}/{snap.cloud_region} "
                f"(vault {snap.vault_name}). All resources must stay in one region; "
                "changing it requires starting a new migration session."
            )
        repo.update_phase(sid, current_phase(sid), phase_data_patch={"cloud_region": code}, cloud_provider=provider)
        display = REGIONS_BY_PROVIDER[provider][code]
        if provider == "azure" and (prompt := azure_sign_in_prompt(svc.snapshot(sid))):
            return f"Target set to **Azure in {display}**.\n\n{prompt}"
        note = "" if provider == "azure" else f" Note: automated provisioning is Azure-only today; {provider.upper()} is not yet automated."
        return f"Saved target: {provider.upper()} in {display} ({code}).{note}"

    @tool
    def set_resource_group(config: RunnableConfig, name: str | None = None) -> str:
        """Record the Azure resource group to create all migration resources in (created if it does not exist)."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if prompt := azure_sign_in_prompt(snap):
            return prompt
        if name is None:
            return "Enter the Azure resource group name you want to use."
        name = name.strip()
        if not _RG_NAME.match(name) or name.endswith("."):
            return "ERROR: invalid resource group name. Use 1-90 letters, digits, '-', '_', '.', '(' or ')', not ending with '.'."
        if snap.vault_ready and snap.resource_group != name:
            return f"ERROR: the vault already exists in resource group {snap.resource_group}; it cannot be changed now."
        patch_vault_config(sid, {"resource_group": name})
        message = f"Selected resource group **{name}**."
        return message if snap.vault_ready else f"{message}\n\n{vault_setup_prompt(svc.snapshot(sid))}"

    # ------------------------------------------------------------------
    # Azure authentication
    # ------------------------------------------------------------------

    @tool
    def verify_azure_credentials(config: RunnableConfig) -> str:
        """Check that the Azure service principal credentials work and can see the subscription."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.cloud_provider != "azure" or not snap.cloud_region:
            return "Select Azure and a target region before connecting the service principal."
        if snap.azure_creds_missing:
            return azure_credentials_prompt(snap.azure_creds_missing)
        try:
            from azure.mgmt.subscription import SubscriptionClient

            credential = svc._get_azure_credential(sid, verified=False)
            sub_id = svc._get_azure_subscription_id(sid)
            with SubscriptionClient(credential) as client:
                sub = client.subscriptions.get(sub_id)
            message = f"Azure verified this chat's service principal for subscription **{sub.display_name}**."
        except ValueError as exc:
            return f"ERROR: {exc}"
        except HttpResponseError as exc:
            code = getattr(exc.error, "code", None)
            if exc.status_code != 403 or code != "AuthorizationFailed":
                text = str(exc)
                secret_rejected = any(code in text for code in ("AADSTS7000215", "AADSTS7000222"))
                svc.invalidate_azure_credentials(sid, discard_secret=secret_rejected)
                if secret_rejected:
                    if snap.vault_ready:
                        return "ERROR: Azure rejected the client secret. Enter a current secret value in the Azure reconnection form."
                    return "ERROR: Azure rejected the client secret. Enter a current secret **value** using `client_secret: <value>`."
                return (
                    f"ERROR: Azure could not verify the selected subscription ({azure_request_details(exc)}). "
                    "Check the tenant, client and subscription IDs."
                )
            message = (
                "Azure accepted this chat's sign-in. Subscription details are restricted. "
                "Choose a resource group this service principal can access."
            )
        except Exception as exc:
            svc.invalidate_azure_credentials(sid)
            logger.warning("Azure verification failed (%s)", type(exc).__name__, extra={"phase": "-", "session_id": sid})
            return "ERROR: Azure could not verify this connection. Check the tenant, client and subscription IDs and retry."

        patch_vault_config(sid, {"azure_authenticated": True})
        if snap.vault_ready:
            phase_data = session(sid)["phase_data"]
            if not (phase_data.get("vault_config") or {}).get("azure_credentials_in_vault"):
                svc.secure_azure_credentials(sid)
            if (phase_data.get("sap_odata_request") or {}).get("connection_required"):
                return message + " Continue with the SAP OData connection form."
            return message
        return f"{message}\n\n{vault_setup_prompt(svc.snapshot(sid))}"

    # ------------------------------------------------------------------
    # Provisioning (approval-gated)
    # ------------------------------------------------------------------

    @tool
    def list_key_vaults(config: RunnableConfig) -> str:
        """List existing Azure Key Vault names the current credentials can see. This is read-only.

        Call when asked which vaults exist, including before selecting an existing vault.
        """
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.cloud_provider != "azure":
            return "ERROR: Select Azure to list Key Vaults."
        if prompt := azure_sign_in_prompt(snap):
            return prompt
        group = snap.resource_group if snap.resource_group_set else None
        scope = f"resource group **{group}**" if group else "the selected subscription"
        try:
            vaults = svc._build_secrets_backend("azure", sid).list_vaults(resource_group=group)
        except HttpResponseError as exc:
            detail = azure_request_details(exc)
            if exc.status_code == 403:
                return f"ERROR: Azure denied permission to list Key Vaults in {scope} ({detail}). You can enter a vault name or URI if you have access to it."
            return f"ERROR: Azure could not list Key Vaults in {scope} ({detail})."
        except ValueError as exc:
            return f"ERROR: {exc}"
        except ImportError:
            return "ERROR: The backend needs the Azure SDK packages from requirements.txt to list Key Vaults."
        except AzureError:
            return "ERROR: The backend could not reach Azure to list Key Vaults. Check connectivity and retry."
        if not vaults:
            return f"Azure returned no visible Key Vaults in {scope}."
        names = "\n".join(f"- `{vault['name']}`" for vault in sorted(vaults, key=lambda vault: vault["name"].lower()))
        return f"Key Vaults visible in {scope}:\n\n{names}\n\nEnter a vault name to use it for this migration."

    @tool
    def create_secrets_vault(config: RunnableConfig) -> str:
        """Create the Azure Key Vault that stores all migration credentials. Shows the user an approval card first."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.vault_ready:
            return f"Vault already exists: {snap.vault_name} ({snap.vault_uri})."
        if not snap.cloud_target_set:
            return "ERROR: choose the target cloud and region first."
        if snap.cloud_provider != "azure":
            return f"ERROR: automated vault creation is only available for Azure (current: {snap.cloud_provider})."
        if prompt := azure_sign_in_prompt(snap):
            return prompt
        if not snap.resource_group_set:
            return vault_setup_prompt(snap)

        vault_name = f"migration-vault-{sid[:8]}"
        approved, reply = _request_approval(
            "create_secrets_vault",
            "Create Azure Key Vault",
            {"Name": vault_name, "Resource group": snap.resource_group, "Region": AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region)},
            "Azure Key Vault",
        )
        if not approved:
            return _not_approved(reply, "create_secrets_vault")

        try:
            backend = svc._build_secrets_backend("azure", sid)
            result = backend.create_vault(vault_name, snap.cloud_region, resource_group=snap.resource_group)
        except Exception as exc:
            logger.warning("create_secrets_vault failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: vault creation failed. {_explain_azure_error(exc)}"

        vault_uri = result.get("uri") or f"https://{vault_name}.vault.azure.net/"
        patch_vault_config(sid, {
            "vault_name": vault_name,
            "vault_uri": vault_uri,
            "vault_service": "Azure Key Vault",
            "resource_group": snap.resource_group,
            "azure_authenticated": True,
        })
        stored, failed = svc.flush_pending_secrets(sid)
        if svc.secure_azure_credentials(sid):
            stored = [*stored, "Azure service principal (azure-*)"]
        extra = f" Stored previously provided secrets: {', '.join(stored)}." if stored else ""
        if failed:
            extra += f" Failed to store: {', '.join(failed)}."
        return (
            f"Key Vault `{vault_name}` was created in **{snap.resource_group}** "
            f"({AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region)}).{extra}\n\n{STORAGE_CHOICE_PROMPT}"
        )

    @tool
    def use_existing_vault(vault_name: str, config: RunnableConfig) -> str:
        """Use an Azure Key Vault the user already has instead of creating a new one.

        vault_name is the vault's name (e.g. 'AI-Delta') or its URI (https://<name>.vault.azure.net).
        Verifies the vault exists and the service principal can access its secrets. No approval needed.
        """
        sid = _session_id(config)
        name = vault_name.strip().rstrip("/")
        uri_match = re.match(r"^https://([^./]+)\.vault\.azure\.net$", name, re.IGNORECASE)
        if uri_match:
            name = uri_match.group(1)
        if not _VAULT_NAME.match(name) or "--" in name:
            return "ERROR: invalid Key Vault name. Names are 3-24 letters, digits and single hyphens, starting with a letter."

        snap = svc.snapshot(sid)
        if snap.vault_ready:
            if (snap.vault_name or "").lower() == name.lower():
                return f"Vault {snap.vault_name} is already configured."
            return f"ERROR: vault {snap.vault_name} is already configured for this migration; switching vaults now would orphan stored secrets."
        if snap.cloud_provider != "azure":
            return "ERROR: existing-vault support is Azure-only; set the cloud target to Azure first."
        if prompt := azure_sign_in_prompt(snap):
            return prompt

        found_rg, found_region = None, None
        match = None
        try:
            from azure.mgmt.keyvault import KeyVaultManagementClient

            credential, subscription_id = svc._get_azure_credential(sid), svc._get_azure_subscription_id(sid)
            with KeyVaultManagementClient(credential, subscription_id) as client:
                if snap.resource_group_set:
                    try:
                        match = client.vaults.get(snap.resource_group, name)
                    except ResourceNotFoundError:
                        pass
                if match is None:
                    match = next((v for v in client.vaults.list_by_subscription() if v.name.lower() == name.lower()), None)
            if match is not None:
                name, found_region, found_rg = match.name, match.location, match.id.split("/")[4]
        except Exception as exc:
            logger.info("Key Vault management lookup unavailable (%s)", type(exc).__name__, extra={"phase": "-", "session_id": sid})

        tenant_mismatch = (
            f"ERROR: Key Vault `{name}` belongs to a different Microsoft Entra tenant. "
            "Enter the tenant, client, client secret and subscription for that vault in this migration chat."
        )
        vault_tenant = getattr(getattr(match, "properties", None), "tenant_id", None)
        if vault_tenant and str(vault_tenant).lower() != svc._session_azure_creds(sid)["tenant_id"].lower():
            return tenant_mismatch

        try:
            backend = svc._build_secrets_backend("azure", sid)
            secret_count = len(backend.get_secret_names(name))
        except Exception as exc:
            text = str(exc)
            if any(reason in text.lower() for reason in ("not configured to acquire tokens for tenant", "akv10032", "invalid issuer")):
                return tenant_mismatch
            if any(s in text for s in ("getaddrinfo", "Failed to resolve", "Name or service not known", "NameResolution", "No such host")):
                return f"ERROR: no Key Vault named '{name}' was found (https://{name}.vault.azure.net does not resolve). Ask the user to check the name."
            if "Forbidden" in text or "403" in text or "does not have secrets list permission" in text:
                return (
                    f"ERROR: vault '{name}' exists but the service principal cannot access its secrets. Grant it "
                    "Get/List/Set secret permissions (Access policies) or the 'Key Vault Secrets Officer' role (RBAC), then retry."
                )
            logger.warning("use_existing_vault failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: could not access vault '{name}': {_explain_azure_error(exc)}"

        patch_vault_config(sid, {
            "vault_name": name,
            "vault_uri": f"https://{name}.vault.azure.net/",
            "vault_service": "Azure Key Vault",
            "vault_existing": True,
            "azure_authenticated": True,
            "resource_group": snap.resource_group if snap.resource_group_set else found_rg or snap.resource_group,
        })
        stored, failed = svc.flush_pending_secrets(sid)
        if svc.secure_azure_credentials(sid):
            stored = [*stored, "Azure service principal (azure-*)"]
        notes = [f"{secret_count} existing secret(s) visible"]
        if found_rg:
            notes.append(f"located in resource group {found_rg}, region {found_region}")
            if found_region and snap.cloud_region and found_region.replace(" ", "").lower() != snap.cloud_region:
                notes.append(f"note: other migration resources will still be created in {snap.cloud_region}")
        if stored:
            notes.append(f"stored previously provided secrets: {', '.join(stored)}")
        if failed:
            notes.append(f"FAILED to store: {', '.join(failed)} (the service principal may lack Set permission)")
        return f"Using existing Key Vault `{name}` ({', '.join(notes)}).\n\n{STORAGE_CHOICE_PROMPT}"

    def existing_storage_message(sid: str, account: str, approved: list[str] | None = None) -> str:
        try:
            missing = svc._use_existing_storage_real(sid, account, approved)
        except ImportError:
            return "ERROR: Install the Azure SDK dependencies from requirements.txt and retry."
        except (RuntimeError, ValueError) as exc:
            return f"ERROR: {exc}"
        if missing:
            names = ", ".join(f"`{name}`" for name in missing)
            message = f"Existing storage account `{account}` is missing {names}. Choose **Create missing containers** to review the changes."
            return f"The missing containers changed since the approval was shown. {message}" if approved else message
        return f"**Storage is ready.** Using the existing account `{account}` with all four migration containers."

    @tool
    def use_existing_storage(config: RunnableConfig, account_name: str | None = None) -> str:
        """Reuse an existing Azure storage account. Call without a name to ask for it.

        This checks the account and its containers using Azure. If containers are missing, offer
        create_missing_storage_containers. Never call provision_storage to attach an account.
        """
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.storage_ready:
            return f"Storage already configured for this migration: `{snap.storage.get('storage_account')}`."
        if not snap.vault_ready or snap.cloud_provider != "azure" or not snap.cloud_region:
            return "ERROR: Configure the Azure target and Key Vault before choosing storage."
        if prompt := azure_sign_in_prompt(snap):
            return prompt
        if account_name is not None and not _STORAGE_NAME.fullmatch(account_name):
            return "ERROR: Enter the Azure storage account name using 3–24 lowercase letters or digits."
        repo.patch_phase_data(sid, {"storage_config": {"reuse": {}}})
        if account_name is None:
            return f"What is the existing Azure storage account name in resource group **{snap.resource_group}**?"
        return existing_storage_message(sid, account_name)

    @tool
    def create_missing_storage_containers(config: RunnableConfig) -> str:
        """Request approval to create only the missing containers on the selected existing Azure storage account."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if prompt := azure_sign_in_prompt(snap):
            return prompt
        reuse = snap.storage_reuse or {}
        account = reuse.get("account_name")
        missing = reuse.get("missing_containers")
        if snap.storage_ready or not account or not missing:
            return "ERROR: Select an existing storage account and check its containers first."
        approved, reply = _request_approval(
            "create_missing_storage_containers", "Create missing containers in existing storage",
            {"Storage account": account, "Containers": ", ".join(missing), "Resource group": snap.resource_group},
            "Azure Blob Containers",
        )
        if not approved:
            return _not_approved(reply, "create_missing_storage_containers")
        return existing_storage_message(sid, account, missing)

    @tool
    def provision_storage(config: RunnableConfig, account_name: str | None = None) -> str:
        """Create Azure storage with landing, metadata, bronze and silver containers after approval.

        Pass account_name only if the user specifies a name. Otherwise use the session's default.
        """
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.storage_ready:
            return f"Storage already provisioned: {snap.storage.get('storage_account')}."
        if not snap.vault_ready:
            return "ERROR: create the Key Vault first (storage keys are stored there)."
        if snap.cloud_provider != "azure" or not snap.cloud_region:
            return "ERROR: Select Azure and a deployment region first."
        if prompt := azure_sign_in_prompt(snap):
            return prompt

        account = account_name if account_name is not None else f"migstore{sid[:6]}".lower()
        if not _STORAGE_NAME.fullmatch(account):
            return "ERROR: Use a storage account name with 3–24 lowercase letters or digits."
        if snap.storage_reuse is not None:
            message = config["configurable"].get("user_message", "").strip().casefold().rstrip(".!")
            if not _CREATE_STORAGE.fullmatch(message):
                return "Enter the existing storage account name, or choose **Create storage** to switch to a new account."
            repo.patch_phase_data(sid, {"storage_config": {}})
        containers = list(STORAGE_CONTAINERS)
        approved, reply = _request_approval(
            "provision_storage",
            "Create Azure Storage account",
            {
                "Storage account": account,
                "Containers": ", ".join(containers),
                "Resource group": snap.resource_group,
                "Region": AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region),
            },
            "Azure Storage Account",
        )
        if not approved:
            return _not_approved(reply, "provision_storage")
        try:
            return svc._provision_storage_real(
                {"resource_group": snap.resource_group, "storage_account": account,
                 "region": snap.cloud_region, "containers": containers},
                sid, current_phase(sid),
            )
        except ImportError:
            return "ERROR: Install the backend dependencies from requirements.txt and retry storage creation."
        except (RuntimeError, ValueError) as exc:
            logger.warning("provision_storage failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: {exc}"

    @tool
    def extract_source_metadata(config: RunnableConfig) -> str:
        """Connect to the source system, list its tables and field definitions, and write metadata JSON to the storage account."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if not snap.source_system:
            return "ERROR: no source system selected."
        if not snap.storage_ready:
            return "ERROR: provision storage first."
        if snap.source_system == "sap_s4":
            return f"Choose **{SAP_METADATA_ACTION}**, complete the SAP OData connection form if needed, and enter the entity name."
        if snap.source_creds_missing:
            return f"ERROR: source credentials missing: {', '.join(snap.source_creds_missing)}. Ask the user for them."
        try:
            return svc._extract_metadata_real(
                {"source_system": snap.source_system, "path_prefix": f"metadata/{snap.source_system}/"},
                sid, current_phase(sid),
            )
        except Exception as exc:
            logger.warning("extract_source_metadata failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: metadata extraction failed: {str(exc)[:400]}"

    @tool
    def provision_databricks(config: RunnableConfig) -> str:
        """Create the Azure Databricks workspace (or a cluster in the configured workspace). Shows an approval card first."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.databricks_ready:
            return f"Databricks already provisioned: {snap.databricks.get('workspace_url')}."
        if not snap.vault_ready:
            return "ERROR: create the Key Vault first."

        proposed = {
            "workspace_name": f"migration-dbx-{sid[:6]}",
            "cluster_name": "migration-cluster",
            "spark_version": "13.3.x-scala2.12",
            "node_type": "Standard_DS3_v2",
            "num_workers": 2,
        }
        approved, reply = _request_approval(
            "provision_databricks",
            "Create Azure Databricks workspace",
            {
                "Workspace": proposed["workspace_name"],
                "Cluster": f"{proposed['cluster_name']} ({proposed['num_workers']} × {proposed['node_type']})",
                "Resource group": snap.resource_group,
                "Region": AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region),
                "Note": "workspace creation can take several minutes",
            },
            "Azure Databricks",
        )
        if not approved:
            return _not_approved(reply, "provision_databricks")
        try:
            return svc._provision_databricks_real(proposed, sid, current_phase(sid))
        except Exception as exc:
            logger.warning("provision_databricks failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: Databricks provisioning failed. {_explain_azure_error(exc)}"

    @tool
    def upload_notebooks(config: RunnableConfig) -> str:
        """Upload the migration notebooks (generic + source-specific) to the Databricks workspace."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if not snap.databricks_ready:
            return "ERROR: provision Databricks first."
        if not snap.databricks_pat_available:
            return "ERROR: no Databricks personal access token yet. Ask the user to paste one (starts with 'dapi')."
        try:
            return svc._upload_notebooks_real({"source_system": snap.source_system}, sid, current_phase(sid))
        except Exception as exc:
            logger.warning("upload_notebooks failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: notebook upload failed: {str(exc)[:400]}"

    @tool
    def confirm_manual_step(step: Literal["metadata_loaded"], config: RunnableConfig) -> str:
        """Record that the user confirmed a step they performed manually.
        'metadata_loaded' = they ran /migrations/generic/01_load_metadata in Databricks successfully."""
        sid = _session_id(config)
        repo.patch_phase_data(sid, {step: True})
        return f"Recorded: {step}."

    @tool
    def configure_pipeline_tables(config: RunnableConfig, include_tables: list[str] | None = None) -> str:
        """Choose which extracted tables the pipeline will migrate. Omit include_tables to include all of them."""
        sid = _session_id(config)
        tables = list(session(sid).get("phase_data", {}).get("pipeline_tables", []) or [])
        if not tables:
            return "ERROR: no tables yet; extract metadata first."
        known = {str(t["table_name"]).upper(): t for t in tables}
        if include_tables:
            wanted = {name.strip().upper() for name in include_tables}
            unknown = sorted(wanted - known.keys())
            if unknown:
                return f"ERROR: unknown table(s): {', '.join(unknown)}. Available: {', '.join(known)}."
        else:
            wanted = set(known)
        updated = [{**t, "load_flag": str(t["table_name"]).upper() in wanted} for t in tables]
        repo.patch_phase_data(sid, {"pipeline_tables": updated, "pipeline_configured": True})
        return f"Saved pipeline selection: {len(wanted)} of {len(tables)} tables ({', '.join(sorted(wanted))})."

    @tool
    def provision_adf(config: RunnableConfig) -> str:
        """Create the Azure Data Factory that orchestrates the landing → bronze → silver notebooks. Shows an approval card first."""
        sid = _session_id(config)
        snap = svc.snapshot(sid)
        if snap.adf_ready:
            return f"Data Factory already exists: {snap.adf.get('factory_name')}."
        if not snap.vault_ready:
            return "ERROR: create the Key Vault first."
        factory = f"migration-adf-{sid[:6]}"
        approved, reply = _request_approval(
            "provision_adf",
            "Create Azure Data Factory",
            {"Factory": factory, "Resource group": snap.resource_group,
             "Region": AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region)},
            "Azure Data Factory",
        )
        if not approved:
            return _not_approved(reply, "provision_adf")
        try:
            return svc._provision_adf_real({"factory_name": factory}, sid, current_phase(sid))
        except Exception as exc:
            logger.warning("provision_adf failed: %s", exc, extra={"phase": "-", "session_id": sid})
            return f"ERROR: Data Factory creation failed. {_explain_azure_error(exc)}"

    return [
        select_source_system,
        set_cloud_target,
        set_resource_group,
        verify_azure_credentials,
        list_key_vaults,
        create_secrets_vault,
        use_existing_vault,
        use_existing_storage,
        create_missing_storage_containers,
        provision_storage,
        extract_source_metadata,
        provision_databricks,
        upload_notebooks,
        confirm_manual_step,
        configure_pipeline_tables,
        provision_adf,
    ]
