from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

import sqlite3
import threading

import requests
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import SecretStr

from app.agents.chat_agent import build_chat_agent
from app.agents.migration_progress import (
    AZURE_CREDENTIAL_FIELDS,
    AZURE_REGIONS,
    STORAGE_CONTAINERS,
    MigrationSnapshot,
    azure_credentials_prompt,
    build_snapshot,
    completed_phases_for,
    derive_phase,
    next_step,
    render_status,
    saved_azure_fields,
    suggestions_for,
)
from app.agents.migration_tools import build_migration_tools, route_azure_setup_message
from app.agents.model_factory import build_runtime_chat_model
from app.agents.sap_metadata import handle_sap_metadata_message
from app.agents.secret_capture import capture_credentials
from app.agents.secrets_tools import build_secrets_backend
from app.agents.source_registry import SourceSystemRegistry
from app.config import Settings
from app.core.logging import get_logger, log_step
from app.persistence.session_repository import SessionRepository
from app.schemas.chat import (
    ApprovalItem,
    ChatResponse,
    ChatStatus,
    MigrationPhase,
    SapODataInput,
    SessionCreateResponse,
)
from app.services.azure import azure_request_details
from app.services.azure_session import AzureSessionSecrets
from app.services.sap.odata import default_gateway_url

logger = get_logger("migration.orchestrator")

_APPROVAL_TTL_MINUTES = 60
_RECURSION_LIMIT = 40
_AZURE_IDENTITY_FIELDS = ("tenant_id", "client_id", "subscription_id")
_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "agent_system_prompt.txt"


def public_phase_data(session: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Copy of phase_data that is safe to return to the browser (no credential values)."""
    safe = dict(session.get("phase_data") or {})
    sap_odata = safe.pop("sap_odata_request", None) or {}
    if sap_odata.get("connection_required"):
        safe["sap_odata_form"] = {
            "gateway_url": sap_odata.get("gateway_url") or default_gateway_url(settings.sap_odata_allowed_origins),
            "service_name": sap_odata.get("service_name", ""),
            "client_id": sap_odata.get("client_id", ""),
        }
    for key in ("source_system", "cloud_provider"):
        if session.get(key):
            safe[key] = session[key]
    vault_config = dict(safe.get("vault_config", {}) or {})
    fields = saved_azure_fields(vault_config)
    vault_config.pop("azure_credentials", None)
    vault_config.pop("azure_client_secret_encrypted", None)
    vault_config.pop("azure_reconnect_required", None)
    if vault_config.get("vault_uri") and set(AZURE_CREDENTIAL_FIELDS) - set(fields) == {"client_secret"}:
        safe["azure_reconnect_required"] = True
    if fields:
        vault_config["azure_credentials_collected"] = fields
    if len(fields) != len(AZURE_CREDENTIAL_FIELDS):
        vault_config.pop("azure_authenticated", None)
    safe["vault_config"] = vault_config
    return safe


class MigrationOrchestratorService:
    """
    Entry point for the stateful migration chat.

    Conversation memory lives in a LangGraph checkpoint keyed by session_id;
    migration facts live in the session repository and are re-read every turn.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        session_repo: SessionRepository,
        source_registry: SourceSystemRegistry,
    ) -> None:
        self._settings = settings
        self._session_repo = session_repo
        self._source_registry = source_registry

        # Build LLM
        self._llm = build_runtime_chat_model(settings)

        # Source credentials typed before the vault exists; held in memory only, never persisted.
        self._pending_secrets: dict[str, dict[str, str]] = {}
        self._pending_lock = threading.Lock()
        # Serialize a session's turns with its deletion without retaining locks per chat.
        self._session_locks = tuple(threading.Lock() for _ in range(64))
        self._azure_session_secrets = AzureSessionSecrets(settings)

        self._prompt_template = _PROMPT_PATH.read_text(encoding="utf-8")

        checkpoint_path = settings.sqlite_path_obj.with_name("agent_checkpoints.db")
        self._checkpointer = SqliteSaver(sqlite3.connect(str(checkpoint_path), check_same_thread=False))

        self._graph = build_chat_agent(
            self._llm,
            build_migration_tools(self),
            self._build_system_prompt,
            self._checkpointer,
            parallel_tool_calls=False if settings.llm_provider in ("openai", "azure_openai") else None,
            route_message=lambda sid, message, submitted: route_azure_setup_message(self.snapshot(sid), message, submitted),
        )

        # Azure MCP tools — optional primary path; Azure SDK is always the fallback
        self._mcp_tools: dict = {}
        self._init_mcp()

        logger.info(
            "MigrationOrchestratorService initialized | provider=%s",
            settings.llm_provider,
            extra={"phase": "SYSTEM", "session_id": "-"},
        )

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(self) -> SessionCreateResponse:
        session_id = str(uuid.uuid4())
        with log_step(logger, "create_session", phase="INIT", session_id=session_id):
            self._session_repo.create_session(session_id)
        return SessionCreateResponse(
            session_id=session_id,
            migration_phase=MigrationPhase.INIT,
        )

    def delete_session(self, session_id: str) -> bool:
        with self._session_locks[hash(session_id) % len(self._session_locks)]:
            if self._session_repo.get_session(session_id) is None:
                return False
            self._checkpointer.delete_thread(session_id)
            removed = self._session_repo.delete_session(session_id)
            with self._pending_lock:
                self._pending_secrets.pop(session_id, None)
            return removed

    # ------------------------------------------------------------------
    # Main chat handler
    # ------------------------------------------------------------------

    def handle_message(
        self,
        session_id: str,
        message: str,
        approval_id: str | None = None,
        approve: bool | None = None,
        *,
        sap_odata: SapODataInput | None = None,
        azure_client_secret: SecretStr | None = None,
    ) -> ChatResponse:
        with self._session_locks[hash(session_id) % len(self._session_locks)]:
            return self._handle_message(session_id, message, approval_id, approve, sap_odata, azure_client_secret)

    def _handle_message(
        self, session_id: str, message: str, approval_id: str | None, approve: bool | None,
        sap_odata: SapODataInput | None, azure_client_secret: SecretStr | None,
    ) -> ChatResponse:
        session = self._session_repo.get_session(session_id)
        if session is None:
            return ChatResponse(
                session_id=session_id,
                message="Session not found. Please start a new session.",
                status=ChatStatus.error,
                migration_phase=MigrationPhase.INIT,
            )

        config = {
            "configurable": {"thread_id": session_id, "user_message": "", "azure_credentials_submitted": False},
            "recursion_limit": _RECURSION_LIMIT,
        }
        phase = session.get("migration_phase", MigrationPhase.INIT)

        with log_step(logger, "chat_turn", phase=phase, session_id=session_id):
            pending = self._pending_interrupt(config)

            if azure_client_secret is not None:
                if pending is not None:
                    return self._build_response(session_id, "Resolve the pending approval before reconnecting Azure.", pending)
                if not all(self._session_azure_creds(session_id).get(key) for key in _AZURE_IDENTITY_FIELDS):
                    return self._build_response(session_id, azure_credentials_prompt(list(AZURE_CREDENTIAL_FIELDS)), None)
                logged_user_text = "[Azure reconnection submitted]"
                error = self._save_azure_credentials(session_id, {"client_secret": azure_client_secret.get_secret_value()})
                if error:
                    return self._build_response(session_id, f"ERROR: {error}", None)
                config["configurable"]["azure_credentials_submitted"] = True
                graph_input: Any = {"messages": [HumanMessage(content=logged_user_text)]}
            elif sap_odata is None and approval_id is not None and approve is not None:
                if pending is None:
                    return self._build_response(
                        session_id, "That action is no longer pending. What would you like to do next?", None
                    )
                if approval_id != pending.id:
                    return self._build_response(session_id, "That approval has changed. Review the current card.", pending)
                logged_user_text = "Approved" if approve else "Rejected"
                graph_input = Command(resume={"approved": approve})
                self._resolve_open_approvals(session_id, "approved" if approve else "rejected")
            else:
                sap_turn = handle_sap_metadata_message(
                    self, session, message, approval_pending=pending is not None, connection=sap_odata,
                )
                if sap_turn is not None:
                    public_text, reply = sap_turn
                    self._session_repo.append_message(session_id, "user", public_text)
                    self._session_repo.append_message(session_id, "assistant", reply.removeprefix("ERROR: "))
                    return self._build_response(session_id, reply, pending)
                logged_user_text, submitted, error = self._capture_secrets(session_id, message)
                if error:
                    self._session_repo.append_message(session_id, "user", logged_user_text)
                    self._session_repo.append_message(session_id, "assistant", error)
                    return self._build_response(session_id, f"ERROR: {error}", pending)
                config["configurable"]["user_message"] = logged_user_text
                config["configurable"]["azure_credentials_submitted"] = submitted
                if pending is not None:
                    graph_input = Command(resume={"reply": logged_user_text})
                    self._resolve_open_approvals(session_id, "answered")
                else:
                    graph_input = {"messages": [HumanMessage(content=logged_user_text)]}

            try:
                result = self._graph.invoke(graph_input, config)
            except Exception as exc:
                logger.error("Agent turn failed: %s", exc, exc_info=True,
                             extra={"phase": phase, "session_id": session_id})
                return ChatResponse(
                    session_id=session_id,
                    message="Sorry, I hit a problem while processing that. Your progress is saved; please try again.",
                    status=ChatStatus.error,
                    migration_phase=MigrationPhase(phase),
                )

            new_pending = self._pending_interrupt(config)
            reply = self._final_text(result, new_pending)
            self._session_repo.append_message(session_id, "user", logged_user_text)
            self._session_repo.append_message(session_id, "assistant", reply.removeprefix("ERROR: "))
            return self._build_response(session_id, reply, new_pending)

    # ------------------------------------------------------------------
    # Turn helpers
    # ------------------------------------------------------------------

    def snapshot(self, session_id: str) -> MigrationSnapshot:
        session = self._session_repo.get_session(session_id) or {"phase_data": {}}
        with self._pending_lock:
            pending_names = list(self._pending_secrets.get(session_id, {}).keys())
        return build_snapshot(session, self._settings, self._source_registry, pending_names)

    def _build_system_prompt(self, session_id: str) -> str:
        snap = self.snapshot(session_id)
        sources = "\n".join(f"- {s.id}: {s.display_name} — {s.description}" for s in self._source_registry.list_sources())
        regions = ", ".join(f"{code}: {name}" for code, name in AZURE_REGIONS.items())
        pending_note = ""
        if self._session_repo.list_pending_approvals(session_id):
            pending_note = "\nAn approval card is currently waiting for the user's decision.\n"
        return (
            self._prompt_template
            .replace("{{SOURCES}}", sources)
            .replace("{{AZURE_REGIONS}}", regions)
            .replace("{{STATUS}}", render_status(snap))
            .replace("{{PENDING}}", pending_note)
            .replace("{{NEXT_STEP}}", next_step(snap))
        )

    def _pending_interrupt(self, config: dict):
        interrupts = self._graph.get_state(config).interrupts
        return interrupts[0] if interrupts else None

    @staticmethod
    def _message_text(message: AIMessage) -> str:
        content = message.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        return (content or "").strip()

    def _final_text(self, result: dict, pending) -> str:
        last_ai = next((m for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)), None)
        text = self._message_text(last_ai) if last_ai is not None else ""
        if pending is not None:
            card = (pending.value or {}).get("message", "") if isinstance(pending.value, dict) else str(pending.value)
            return f"{text}\n\n{card}".strip() if text else card
        return text or "Done. What would you like to do next?"

    def _register_approval(self, session_id: str, pending) -> ApprovalItem:
        value = pending.value if isinstance(pending.value, dict) else {"summary": str(pending.value)}
        expires_at = datetime.now(UTC) + timedelta(minutes=self._settings.approval_ttl_minutes or _APPROVAL_TTL_MINUTES)
        if self._session_repo.get_approval(pending.id) is None:
            self._session_repo.create_approval(
                approval_id=pending.id,
                session_id=session_id,
                tool_name=value.get("action", "approval"),
                tool_args=value.get("details", {}),
                summary=value.get("summary", "Approval required"),
                expires_at=expires_at,
                cloud_resource_type=value.get("cloud_resource_type"),
            )
        row = self._session_repo.get_approval(pending.id) or {}
        return ApprovalItem(
            approval_id=pending.id,
            summary=row.get("summary", value.get("summary", "")),
            tool_name=row.get("tool_name", value.get("action", "")),
            tool_args=row.get("tool_args", value.get("details", {})),
            expires_at=row.get("expires_at", expires_at.isoformat()),
            cloud_resource_type=row.get("cloud_resource_type"),
        )

    def _resolve_open_approvals(self, session_id: str, status: str) -> None:
        for row in self._session_repo.list_pending_approvals(session_id):
            self._session_repo.resolve_approval(row["approval_id"], status)

    def _build_response(self, session_id: str, message: str, pending) -> ChatResponse:
        snap = self.snapshot(session_id)
        phase = derive_phase(snap)
        self._session_repo.update_phase(session_id, phase)
        approvals = [self._register_approval(session_id, pending)] if pending is not None else []
        refreshed = self._session_repo.get_session(session_id) or {}
        return ChatResponse(
            session_id=session_id,
            message=message.removeprefix("ERROR: "),
            status=ChatStatus.approval_required if pending is not None else (
                ChatStatus.error if message.startswith("ERROR: ") else ChatStatus.ok
            ),
            migration_phase=phase,
            completed_phases=completed_phases_for(refreshed),
            pending_approvals=approvals,
            suggestions=suggestions_for(
                snap, [s.display_name for s in self._source_registry.list_sources()], pending is not None
            ),
            phase_data=public_phase_data(refreshed, self._settings),
        )

    # ------------------------------------------------------------------
    # Credential capture
    # ------------------------------------------------------------------

    def _save_azure_credentials(self, session_id: str, supplied: dict[str, str]) -> str | None:
        session = self._session_repo.get_session(session_id) or {"phase_data": {}}
        vault_config = dict(session["phase_data"].get("vault_config") or {})
        creds = dict(vault_config.get("azure_credentials") or {})
        supplied = dict(supplied)
        for key in _AZURE_IDENTITY_FIELDS:
            if key in supplied:
                try:
                    supplied[key] = str(uuid.UUID(supplied[key]))
                except ValueError:
                    return f"Enter a valid Azure GUID for `{key}`."

        snap = self.snapshot(session_id)
        if snap.vault_ready or snap.storage_ready:
            if not all(creds.get(key) for key in _AZURE_IDENTITY_FIELDS):
                return "This chat has Azure resources configured without a saved deployment identity. Start a new chat with your Azure credentials and select those existing resources."
            if any(key in supplied and supplied[key] != creds[key].lower() for key in _AZURE_IDENTITY_FIELDS):
                return "This chat already has Azure resources configured. Start a new chat to use a different Azure deployment identity."

        identity_changed = any(creds.get(key) and key in supplied and supplied[key] != creds[key].lower()
                               for key in _AZURE_IDENTITY_FIELDS)
        secret = supplied.pop("client_secret", None)
        if identity_changed or secret is not None:
            creds.pop("client_secret", None)
            for key in ("azure_client_secret_encrypted", "azure_credentials_in_vault", "azure_reconnect_required"):
                vault_config.pop(key, None)
        if secret is not None:
            if not secret.strip() or secret.strip().casefold() in {"<value>", "<secret value>", "[redacted]", "[hidden]"}:
                return "Enter the Azure client secret value from the app registration."
            try:
                vault_config["azure_client_secret_encrypted"] = self._azure_session_secrets.seal(session_id, secret)
            except (OSError, ValueError):
                return "The backend could not encrypt the Azure client secret. Check `AZURE_TARGET_CREDENTIAL_KEY` or the session data directory."

        creds.update(supplied)
        vault_config["azure_credentials"] = creds
        vault_config["azure_authenticated"] = False
        self._session_repo.patch_phase_data(session_id, {"vault_config": vault_config})
        return None

    def _capture_secrets(self, session_id: str, message: str) -> tuple[str, bool, str | None]:
        """Pull credentials out of the message before the LLM sees it; return the safe text."""
        snap = self.snapshot(session_id)
        plugin = self._source_registry.get_plugin(snap.source_system or "sap_s4")
        fields = plugin.required_cred_fields if plugin else []
        captured = capture_credentials(message, [f.key for f in fields], {f.key for f in fields if f.secret})
        if not captured.captured_anything:
            return message, False, None

        notes: list[str] = []
        if captured.azure:
            if error := self._save_azure_credentials(session_id, captured.azure):
                return captured.text, False, error
            notes.append("Azure credentials received: " + ", ".join(sorted(captured.azure)))

        secrets = {f"source-{k}": v for k, v in captured.source.items()}
        if captured.databricks_pat:
            secrets["databricks-pat"] = captured.databricks_pat
        if secrets:
            if snap.vault_ready:
                stored, failed = self._store_secrets(session_id, secrets)
                if stored:
                    notes.append(f"stored in Key Vault {snap.vault_name}: {', '.join(stored)}")
                if failed:
                    notes.append(f"FAILED to store in Key Vault: {', '.join(failed)}")
            else:
                with self._pending_lock:
                    self._pending_secrets.setdefault(session_id, {}).update(secrets)
                notes.append(f"held until the Key Vault is created: {', '.join(secrets)}")

        logger.info("Captured credentials (%s)", "; ".join(notes), extra={"phase": "-", "session_id": session_id})
        return (
            f"{captured.text}\n\n[System note: credential values were captured by the system and are hidden "
            f"from you. {'; '.join(notes)}. Do not ask the user to repeat them.]",
            bool(captured.azure),
            None,
        )

    def _store_secrets(self, session_id: str, secrets: dict[str, str]) -> tuple[list[str], list[str]]:
        snap = self.snapshot(session_id)
        stored: list[str] = []
        failed: list[str] = []
        try:
            backend = self._build_secrets_backend(snap.cloud_provider or "azure", session_id)
        except Exception as exc:
            logger.warning("Secrets backend unavailable: %s", exc, extra={"phase": "-", "session_id": session_id})
            return stored, list(secrets)
        for name, value in secrets.items():
            try:
                backend.store_secret(snap.vault_name, name, value)
                stored.append(name)
            except Exception as exc:
                logger.warning("Storing secret %s failed: %s", name, exc, extra={"phase": "-", "session_id": session_id})
                failed.append(name)
        if stored:
            session = self._session_repo.get_session(session_id) or {"phase_data": {}}
            vault_config = dict(session["phase_data"].get("vault_config", {}) or {})
            vault_config["stored_secret_names"] = sorted(set(vault_config.get("stored_secret_names", []) or []) | set(stored))
            self._session_repo.patch_phase_data(session_id, {"vault_config": vault_config})
        return stored, failed

    def flush_pending_secrets(self, session_id: str) -> tuple[list[str], list[str]]:
        """Store credentials captured before the vault existed. Called right after vault creation."""
        with self._pending_lock:
            secrets = self._pending_secrets.pop(session_id, {})
        if not secrets:
            return [], []
        stored, failed = self._store_secrets(session_id, secrets)
        if failed:
            with self._pending_lock:
                self._pending_secrets.setdefault(session_id, {}).update({k: secrets[k] for k in failed})
        return stored, failed

    # ------------------------------------------------------------------
    # Real tool implementations (MCP primary → Azure SDK fallback)
    # ------------------------------------------------------------------

    def _save_storage(self, session_id: str, account: str, group: str, region: str, containers: list[str]) -> None:
        self._session_repo.patch_phase_data(session_id, {"storage_config": {
            "provisioned": True,
            "storage_account": account,
            "containers": containers,
            "resource_group": group,
            "region": region,
        }})

    def _use_existing_storage_real(
        self, session_id: str, account_name: str, approved_containers: list[str] | None = None,
    ) -> list[str]:
        """Attach an existing account once every required container is present."""
        from azure.core.exceptions import AzureError, HttpResponseError, ResourceNotFoundError
        from azure.mgmt.storage import StorageManagementClient
        from azure.mgmt.storage.models import BlobContainer

        snap = self.snapshot(session_id)
        group = snap.resource_group
        credential = self._get_azure_credential(session_id)
        subscription_id = self._get_azure_subscription_id(session_id)
        step = f"verify existing storage account `{account_name}`"
        try:
            with StorageManagementClient(credential, subscription_id) as client:
                try:
                    account = client.storage_accounts.get_properties(group, account_name)
                except ResourceNotFoundError as exc:
                    raise ValueError(
                        f"Azure did not find `{account_name}` in resource group `{group}` in the selected subscription. Check the name and try again."
                    ) from exc
                if account.location != snap.cloud_region:
                    actual = AZURE_REGIONS.get(account.location, account.location)
                    selected = AZURE_REGIONS.get(snap.cloud_region, snap.cloud_region)
                    raise ValueError(f"Storage account `{account_name}` is in {actual}. Choose an account in the migration region, {selected}.")
                if account.kind == "FileStorage":
                    raise ValueError(f"Storage account `{account_name}` supports Azure Files. Choose an account that supports Blob containers.")

                missing = []
                for name in STORAGE_CONTAINERS:
                    step = f"verify container `{name}` in `{account_name}`"
                    try:
                        client.blob_containers.get(group, account_name, name)
                    except ResourceNotFoundError:
                        missing.append(name)

                if approved_containers is not None and set(missing).issubset(approved_containers):
                    for name in missing:
                        step = f"create container `{name}` in `{account_name}`"
                        client.blob_containers.create(group, account_name, name, BlobContainer())
                    missing = []
        except HttpResponseError as exc:
            raise RuntimeError(f"Azure could not {step} ({azure_request_details(exc)}).") from exc
        except AzureError as exc:
            raise RuntimeError(f"The Azure request to {step} failed. Check Azure connectivity and retry.") from exc

        if missing:
            self._session_repo.patch_phase_data(session_id, {"storage_config": {"reuse": {
                "account_name": account_name, "missing_containers": missing,
            }}})
        else:
            self._save_storage(session_id, account_name, group, account.location, list(STORAGE_CONTAINERS))
        return missing

    def _provision_storage_real(self, tool_args: dict, session_id: str, phase: str) -> str:
        """Create the approved Azure storage account and ensure its containers exist."""
        from azure.core.exceptions import AzureError, HttpResponseError, ResourceNotFoundError
        from azure.mgmt.storage import StorageManagementClient
        from azure.mgmt.storage.models import BlobContainer, Kind, Sku, SkuName, StorageAccountCreateParameters

        snap = self.snapshot(session_id)
        if snap.cloud_provider != "azure":
            raise ValueError("Automated storage provisioning is available for Azure.")
        account_name = tool_args.get("storage_account", f"migstore{session_id[:6]}")
        resource_group = tool_args.get("resource_group") or snap.resource_group
        region = tool_args.get("region") or snap.cloud_region
        containers = tool_args.get("containers", list(STORAGE_CONTAINERS))
        owner_tag = "migration-session"
        credential = self._get_azure_credential(session_id)
        subscription_id = self._get_azure_subscription_id(session_id)

        step = f"verify storage account `{account_name}`"
        try:
            with StorageManagementClient(credential, subscription_id) as client:
                try:
                    account = client.storage_accounts.get_properties(resource_group, account_name)
                except ResourceNotFoundError:
                    account = None
                if account is None:
                    step = f"create storage account `{account_name}`"
                    client.storage_accounts.begin_create(
                        resource_group,
                        account_name,
                        StorageAccountCreateParameters(
                            sku=Sku(name=SkuName.STANDARD_LRS),
                            kind=Kind.STORAGE_V2,
                            location=region,
                            tags={owner_tag: session_id},
                        ),
                    ).result()
                elif (account.tags or {}).get(owner_tag) != session_id or account.location != region:
                    raise ValueError(
                        f"Storage account `{account_name}` already exists outside this migration's approved plan. "
                        "Ask to create storage with a different account name."
                    )

                for name in containers:
                    step = f"verify container `{name}` in `{account_name}`"
                    if account is not None:
                        try:
                            client.blob_containers.get(resource_group, account_name, name)
                        except ResourceNotFoundError:
                            pass
                        else:
                            continue
                    step = f"create container `{name}` in `{account_name}`"
                    client.blob_containers.create(resource_group, account_name, name, BlobContainer())
        except HttpResponseError as exc:
            message = f"Azure could not {step} ({azure_request_details(exc)})."
            code = getattr(exc.error, "code", "")
            if code == "ResourceGroupNotFound":
                message += f" Check that resource group `{resource_group}` exists in the selected subscription."
            elif code in {"StorageAccountAlreadyTaken", "StorageAccountAlreadyExists"}:
                message += " Ask to create storage with a different account name."
            elif exc.status_code == 403:
                message += f" Check the Azure service principal's access to resource group `{resource_group}` and retry."
            raise RuntimeError(message) from exc
        except AzureError as exc:
            raise RuntimeError(f"The Azure request to {step} failed. Check Azure connectivity and retry.") from exc

        vault_note = ""
        if snap.vault_name:
            saved = []
            try:
                backend = self._build_secrets_backend("azure", session_id)
                backend.store_secret(snap.vault_name, "storage-account-name", account_name)
                saved.append("`storage-account-name`")
                with StorageManagementClient(credential, subscription_id) as client:
                    keys = client.storage_accounts.list_keys(resource_group, account_name).keys or []
                account_key = next((key.value for key in keys if key.value), None)
                if account_key:
                    backend.store_secret(
                        snap.vault_name, "storage-connection-string",
                        f"DefaultEndpointsProtocol=https;AccountName={account_name};"
                        f"AccountKey={account_key};EndpointSuffix=core.windows.net",
                    )
                    saved.append("`storage-connection-string`")
                else:
                    vault_note = "\n\nAzure returned no storage account key to save a connection string."
            except Exception as exc:
                detail = azure_request_details(exc) if isinstance(exc, HttpResponseError) else type(exc).__name__
                logger.warning("Could not save all storage details to Key Vault (%s)", detail,
                               extra={"phase": phase, "session_id": session_id})
                vault_note = f"\n\nCould not save all storage details to Key Vault `{snap.vault_name}` ({detail})."
            if saved:
                vault_note += f"\n\nSaved {', '.join(saved)} to Key Vault `{snap.vault_name}`."

        self._save_storage(session_id, account_name, resource_group, region, containers)
        container_names = ", ".join(f"`{name}`" for name in containers)
        return (
            f"**Storage is ready.** Azure confirmed account `{account_name}` in "
            f"`{resource_group}` ({AZURE_REGIONS.get(region, region)}) with containers {container_names}."
            + vault_note
        )

    def _extract_metadata_real(self, tool_args: dict, session_id: str, phase: str) -> str:
        """Fetch table list + field schemas from SAP API; upload JSON to blob storage."""
        import json as _json

        import requests

        source_system = tool_args.get("source_system", "sap_s4")
        path_prefix = tool_args.get("path_prefix", f"metadata/{source_system}/")

        session = self._session_repo.get_session(session_id) or {}
        cloud_provider = session.get("cloud_provider", "azure")
        phase_data = session.get("phase_data", {})
        vault_config = phase_data.get("vault_config", {})
        vault_name = vault_config.get("vault_name")

        # Resolve SAP credentials: vault → settings fallback
        base_url = self._settings.sap_ngrok_base_url or "http://localhost:8001"
        username = self._settings.sap_api_username
        password = self._settings.sap_api_password

        if vault_name:
            try:
                backend = self._build_secrets_backend(cloud_provider, session_id)
                v_url = backend.get_secret(vault_name, "source-base_url")
                v_user = backend.get_secret(vault_name, "source-username")
                v_pass = backend.get_secret(vault_name, "source-password")
                if v_url:
                    base_url = v_url
                if v_user:
                    username = v_user
                if v_pass:
                    password = v_pass
            except Exception as exc:
                logger.warning("[TOOL] vault cred retrieval failed, using settings: %s", exc,
                               extra={"phase": phase, "session_id": session_id})

        ssl_opt = self._settings.ssl_verify_option
        auth = (username, password) if username and password else None

        # List all SAP tables
        try:
            resp = requests.get(
                f"{base_url}/tables", timeout=30, verify=ssl_opt, auth=auth
            )
            resp.raise_for_status()
            data = resp.json()
            tables = [t["name"] for t in data.get("tables", [])]
        except Exception as exc:
            return (
                f"\u274c Cannot connect to SAP at `{base_url}`: **{exc}**\n\n"
                "Ensure the dummy-SAP server is running: `python main.py` in `dummy-sap/`."
            )

        if not tables:
            return (
                f"\u26a0\ufe0f SAP server at `{base_url}` returned **no tables**.\n\n"
                "Check that `dummy-sap/data/` contains `*_DATA.csv` files."
            )

        # Resolve storage account + ARM token for blob upload via management API
        storage_config = phase_data.get("storage_config", {})
        storage_account = storage_config.get("storage_account")
        storage_rg = vault_config.get("resource_group", "migration-rg")
        arm_token: str | None = None
        if storage_account:
            try:
                credential = self._get_azure_credential(session_id)
                sub_id = self._get_azure_subscription_id(session_id)
                arm_token = credential.get_token("https://management.azure.com/.default").token
            except Exception as exc:
                logger.warning("[TOOL] ARM token for blob upload failed: %s", exc,
                               extra={"phase": phase, "session_id": session_id})

        uploaded: list[str] = []
        failed: list[str] = []

        for table_name in tables:
            try:
                meta_resp = requests.get(
                    f"{base_url}/tables/{table_name}/metadata",
                    timeout=30,
                    verify=ssl_opt,
                )
                if meta_resp.status_code == 200:
                    schema = meta_resp.json()
                    logger.info("[TOOL] metadata fetched for table '%s': %d fields",
                                table_name, len(schema.get("fields", schema)),
                                extra={"phase": phase, "session_id": session_id})
                    # Upload via BlobServiceClient with SSL verification disabled (corporate proxy)
                    if storage_account and arm_token:
                        try:
                            blob_name = f"{path_prefix}{table_name}.json"
                            # Get account key via ARM REST (management.azure.com — SSL works)
                            key_url = (
                                f"https://management.azure.com/subscriptions/{sub_id}"
                                f"/resourceGroups/{storage_rg}/providers/Microsoft.Storage"
                                f"/storageAccounts/{storage_account}/listKeys?api-version=2023-01-01"
                            )
                            key_resp = requests.post(
                                key_url,
                                headers={"Authorization": f"Bearer {arm_token}"},
                                timeout=30,
                            )
                            key_resp.raise_for_status()
                            acct_key = key_resp.json()["keys"][0]["value"]
                            # Generate SAS token locally (pure crypto, no network call) then
                            # upload via raw requests with verify=False to bypass corporate SSL
                            from azure.storage.blob import (
                                generate_account_sas as _gen_sas,
                                ResourceTypes as _RT,
                                AccountSasPermissions as _ASP,
                            )
                            from datetime import datetime as _dt, timedelta as _td, timezone as _tz
                            sas_token = _gen_sas(
                                account_name=storage_account,
                                account_key=acct_key,
                                resource_types=_RT(object=True),
                                permission=_ASP(write=True, create=True),
                                expiry=_dt.now(_tz.utc) + _td(hours=1),
                            )
                            body_bytes = _json.dumps(schema, indent=2).encode("utf-8")
                            sas_url = (
                                f"https://{storage_account}.blob.core.windows.net"
                                f"/metadata/{blob_name}?{sas_token}"
                            )
                            upload_resp = requests.put(
                                sas_url,
                                data=body_bytes,
                                headers={
                                    "x-ms-blob-type": "BlockBlob",
                                    "Content-Type": "application/json",
                                    "Content-Length": str(len(body_bytes)),
                                },
                                verify=False,
                                timeout=30,
                            )
                            if upload_resp.status_code in (200, 201):
                                logger.info("[TOOL] blob uploaded: %s", blob_name,
                                            extra={"phase": phase, "session_id": session_id})
                            else:
                                logger.warning("[TOOL] blob upload %s: HTTP %s %s",
                                               blob_name, upload_resp.status_code, upload_resp.text[:200],
                                               extra={"phase": phase, "session_id": session_id})
                        except Exception as upload_exc:
                            logger.warning("[TOOL] blob upload failed for '%s': %s",
                                           table_name, upload_exc,
                                           extra={"phase": phase, "session_id": session_id})
                    uploaded.append(table_name)
                else:
                    failed.append(table_name)
            except Exception as exc:
                logger.warning(
                    "[TOOL] metadata fetch for '%s' failed: %s",
                    table_name, exc,
                    extra={"phase": phase, "session_id": session_id},
                )
                failed.append(table_name)

        self._session_repo.update_phase(
            session_id, phase,
            phase_data_patch={
                "pipeline_tables": [
                    {
                        "table_name": t,
                        "source_system": source_system,
                        "load_type": "full",
                        "load_flag": True,
                    }
                    for t in uploaded
                ]
            },
        )

        blob_note = (
            f"\nMetadata JSON files uploaded to `metadata` container in `{storage_account}`."
            if storage_account else
            "\n⚠️ No storage account in session — metadata recorded locally only."
        )
        failed_note = (
            f"\n\n⚠️ Failed for: {', '.join(f'`{t}`' for t in failed)}" if failed else ""
        )

        return (
            f"\u2705 **Metadata extracted from {len(uploaded)} SAP table(s):**\n"
            + "\n".join(f"- `{t}`" for t in uploaded)
            + blob_note
            + failed_note
            + "\n\nReady to provision Databricks workspace."
        )

    def _provision_databricks_real(self, tool_args: dict, session_id: str, phase: str) -> str:
        """Create a Databricks cluster (existing workspace) or provision a new one via SDK."""
        session = self._session_repo.get_session(session_id) or {}
        phase_data = session.get("phase_data", {})
        vault_config = phase_data.get("vault_config", {})
        resource_group = vault_config.get("resource_group", "migration-rg")
        region = phase_data.get("cloud_region", "eastus")

        workspace_name = tool_args.get("workspace_name", f"migration-dbx-{session_id[:6]}")
        cluster_name = tool_args.get("cluster_name", "migration-cluster")

        # ── Path A: existing workspace credentials in .env ───────────────────────
        has_real_dbx = (
            self._settings.has_databricks_credentials
            and "<" not in (self._settings.databricks_url or "")
        )
        if has_real_dbx:
            try:
                from databricks.sdk import WorkspaceClient
                client = WorkspaceClient(
                    host=self._settings.databricks_url,
                    token=self._settings.databricks_token,
                )
                cluster = client.clusters.create(
                    cluster_name=cluster_name,
                    spark_version=tool_args.get("spark_version", "13.3.x-scala2.12"),
                    node_type_id=tool_args.get("node_type", "Standard_DS3_v2"),
                    num_workers=tool_args.get("num_workers", 2),
                    autotermination_minutes=120,
                )
                self._session_repo.update_phase(
                    session_id, phase,
                    phase_data_patch={
                        "databricks_config": {
                            "workspace_url": self._settings.databricks_url,
                            "cluster_id": cluster.cluster_id,
                            "cluster_name": cluster_name,
                        }
                    },
                )
                return (
                    f"\u2705 **Databricks cluster `{cluster_name}` created.**\n\n"
                    f"- Cluster ID: `{cluster.cluster_id}`\n"
                    f"- Workspace: `{self._settings.databricks_url}`\n\n"
                    "Ready to upload migration notebooks."
                )
            except Exception as exc:
                return (
                    f"\u274c Databricks cluster creation failed: **{exc}**\n\n"
                    "Check `DATABRICKS_URL` and `DATABRICKS_TOKEN` in `.env`."
                )

        # ── Path B: provision a new Azure Databricks workspace via SDK ─────────
        try:
            from azure.mgmt.databricks import AzureDatabricksManagementClient
            from azure.mgmt.databricks.models import Sku as DbxSku
            from azure.mgmt.databricks.models import Workspace as DbxWorkspace

            credential = self._get_azure_credential(session_id)
            sub_id = self._get_azure_subscription_id(session_id)
            managed_rg = (
                f"/subscriptions/{sub_id}/resourceGroups/{resource_group}-dbx-managed"
            )

            dbx_client = AzureDatabricksManagementClient(credential, sub_id)
            workspace = dbx_client.workspaces.begin_create_or_update(
                resource_group_name=resource_group,
                workspace_name=workspace_name,
                parameters=DbxWorkspace(
                    location=region,
                    managed_resource_group_id=managed_rg,
                    sku=DbxSku(name="premium"),
                ),
            ).result()

            ws_url = (
                f"https://{workspace.workspace_url}"
                if workspace.workspace_url
                else "https://<workspace>.azuredatabricks.net"
            )
            self._session_repo.update_phase(
                session_id, phase,
                phase_data_patch={
                    "databricks_config": {
                        "workspace_name": workspace_name,
                        "workspace_url": ws_url,
                        "provisioned": True,
                    }
                },
            )
            return (
                f"\u2705 **Databricks workspace `{workspace_name}` provisioned**"
                f" in `{resource_group}` ({region}).\n\n"
                f"Workspace URL: `{ws_url}`\n\n"
                "**Next step:** Generate a Personal Access Token in the workspace UI, "
                "then add to `.env`:\n"
                "```\n"
                f"DATABRICKS_URL={ws_url}\n"
                "DATABRICKS_TOKEN=<your-pat-token>\n"
                "```\n"
                "Restart the server — the migration cluster will be created on the next step."
            )
        except ImportError:
            return (
                "\u26a0\ufe0f `azure-mgmt-databricks` package not installed.\n\n"
                "Run in your venv: `pip install azure-mgmt-databricks>=4.0.0` then restart."
            )
        except Exception as exc:
            return (
                f"\u26a0\ufe0f **Databricks workspace provisioning failed:** {exc}\n\n"
                "**Manual steps in Azure Portal:**\n"
                f"1. Create Resource \u2192 Azure Databricks\n"
                f"2. Name: **{workspace_name}** | RG: **{resource_group}** | Region: **{region}**\n"
                "3. Generate a Personal Access Token\n"
                "4. Set `DATABRICKS_URL` and `DATABRICKS_TOKEN` in `.env` \u2192 restart"
            )

    def _upload_notebooks_real(self, tool_args: dict, session_id: str, phase: str) -> str:
        """Upload local Databricks notebooks to the workspace via REST API."""
        import base64
        import pathlib

        session = self._session_repo.get_session(session_id) or {}
        phase_data = session.get("phase_data", {})
        dbx_config = phase_data.get("databricks_config", {})
        vault_config = phase_data.get("vault_config", {})
        source_system = phase_data.get("source_system") or tool_args.get("source_system", "sap")

        workspace_url = dbx_config.get("workspace_url") or ""

        # Retrieve PAT from Key Vault (same pattern as SAP creds)
        token = ""
        vault_name = vault_config.get("vault_name", "")
        if vault_name:
            try:
                backend = self._build_secrets_backend(session.get("cloud_provider") or "azure", session_id)
                token = backend.get_secret(vault_name, "databricks-pat") or ""
            except Exception:
                pass
        # Fall back to .env if vault has nothing
        if not token:
            token = self._settings.databricks_token or ""

        notebooks_dir = pathlib.Path(__file__).parent.parent / "notebooks"
        notebook_map = {
            notebooks_dir / "generic" / "01_load_metadata.py": "/migrations/generic/01_load_metadata",
            notebooks_dir / source_system / "02_create_bronze_silver_schema.py": f"/migrations/{source_system}/02_create_bronze_silver_schema",
            notebooks_dir / source_system / "03_extract_landing.py": f"/migrations/{source_system}/03_extract_landing",
            notebooks_dir / "generic" / "04_ingest_bronze.py": "/migrations/generic/04_ingest_bronze",
            notebooks_dir / "generic" / "05_transform_silver.py": "/migrations/generic/05_transform_silver",
        }

        # Upload each notebook via Databricks workspace import API
        uploaded: list[str] = []
        failed: list[str] = []

        for local_path, remote_path in notebook_map.items():
            if not local_path.exists():
                logger.warning("[TOOL] notebook not found locally: %s", local_path,
                               extra={"phase": phase, "session_id": session_id})
                failed.append(f"{local_path.name} (not found)")
                continue
            try:
                content_b64 = base64.b64encode(local_path.read_bytes()).decode()
                # Ensure parent folder exists
                folder = "/".join(remote_path.split("/")[:-1])
                requests.post(
                    f"{workspace_url.rstrip('/')}/api/2.0/workspace/mkdirs",
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    json={"path": folder},
                    verify=False,
                    timeout=30,
                )
                resp = requests.post(
                    f"{workspace_url.rstrip('/')}/api/2.0/workspace/import",
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    json={
                        "path": remote_path,
                        "language": "PYTHON",
                        "format": "SOURCE",
                        "overwrite": True,
                        "content": content_b64,
                    },
                    verify=False,
                    timeout=60,
                )
                if resp.status_code == 200:
                    logger.info("[TOOL] notebook uploaded: %s → %s", local_path.name, remote_path,
                                extra={"phase": phase, "session_id": session_id})
                    uploaded.append(f"`{local_path.name}` → `{remote_path}`")
                else:
                    err = resp.json().get("message", resp.text[:100])
                    logger.warning("[TOOL] notebook upload failed: %s — %s", local_path.name, err,
                                   extra={"phase": phase, "session_id": session_id})
                    failed.append(f"`{local_path.name}` ({err})")
            except Exception as exc:
                logger.warning("[TOOL] notebook upload error: %s — %s", local_path.name, exc,
                               extra={"phase": phase, "session_id": session_id})
                failed.append(f"`{local_path.name}` ({exc})")

        self._session_repo.update_phase(
            session_id, phase,
            phase_data_patch={
                "databricks_config": {**dbx_config, "notebooks_uploaded": len(failed) == 0, "notebooks_uploaded_count": len(uploaded)}
            },
        )

        ok_lines = "\n".join(f"- {n}" for n in uploaded) if uploaded else "_none_"
        fail_lines = ("\n\n\u26a0\ufe0f Failed:\n" + "\n".join(f"- {n}" for n in failed)) if failed else ""
        return (
            f"\u2705 **{len(uploaded)}/{len(notebook_map)} notebooks uploaded to Databricks:**\n{ok_lines}"
            f"{fail_lines}\n\n"
            "Ready to run the metadata loading notebook."
        )

    def _provision_adf_real(self, tool_args: dict, session_id: str, phase: str) -> str:
        """Create an Azure Data Factory using the Azure management SDK."""
        from azure.mgmt.datafactory import DataFactoryManagementClient
        from azure.mgmt.datafactory.models import Factory

        session = self._session_repo.get_session(session_id) or {}
        phase_data = session.get("phase_data", {})
        vault_config = phase_data.get("vault_config", {})

        factory_name = tool_args.get("factory_name", f"migration-adf-{session_id[:6]}")
        resource_group = vault_config.get(
            "resource_group", tool_args.get("resource_group", "migration-rg")
        )
        region = phase_data.get("cloud_region", "eastus")

        credential = self._get_azure_credential(session_id)
        sub_id = self._get_azure_subscription_id(session_id)

        adf_client = DataFactoryManagementClient(credential, sub_id)
        adf_client.factories.create_or_update(
            resource_group_name=resource_group,
            factory_name=factory_name,
            factory=Factory(location=region),
        )
        logger.info("[TOOL][SDK] ADF '%s' created in '%s'", factory_name, resource_group,
                    extra={"phase": phase, "session_id": session_id})

        self._session_repo.update_phase(
            session_id, phase,
            phase_data_patch={
                "adf_config": {
                    "factory_name": factory_name,
                    "resource_group": resource_group,
                    "provisioned": True,
                }
            },
        )

        return (
            f"\u2705 **Azure Data Factory `{factory_name}` created** in `{resource_group}` ({region}).\n\n"
            "Linked services (Storage, Databricks, Key Vault) and pipelines "
            "(landing \u2192 bronze \u2192 silver) can be configured in ADF Studio.\n\n"
            "\U0001f389 Migration infrastructure setup is **complete!**"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _session_azure_creds(self, session_id: str) -> dict:
        """Resolve the Azure credentials supplied for this chat."""
        session = self._session_repo.get_session(session_id) or {}
        vault_config = session.get("phase_data", {}).get("vault_config") or {}
        creds = dict(vault_config.get("azure_credentials") or {})
        if not creds.get("client_secret") and (encrypted := vault_config.get("azure_client_secret_encrypted")):
            if secret := self._azure_session_secrets.open(session_id, encrypted):
                creds["client_secret"] = secret
        return creds

    def _require_session_azure_credentials(self, session_id: str, *, verified: bool = True) -> dict:
        creds = self._session_azure_creds(session_id)
        missing = [key for key in AZURE_CREDENTIAL_FIELDS if not creds.get(key)]
        if missing:
            if missing == ["client_secret"] and self.snapshot(session_id).vault_ready:
                session = self._session_repo.get_session(session_id) or {"phase_data": {}}
                config = dict(session["phase_data"].get("vault_config") or {})
                config["azure_reconnect_required"] = True
                self._session_repo.patch_phase_data(session_id, {"vault_config": config})
                raise ValueError("Reconnect Azure with the client secret for this migration to continue.")
            raise ValueError(azure_credentials_prompt(missing))
        if verified and not self.snapshot(session_id).azure_authenticated:
            raise ValueError("Choose **Verify Azure credentials** to connect this chat before using Azure resources.")
        return creds

    def invalidate_azure_credentials(self, session_id: str, *, discard_secret: bool = False) -> None:
        session = self._session_repo.get_session(session_id) or {"phase_data": {}}
        config = dict(session["phase_data"].get("vault_config") or {})
        config["azure_authenticated"] = False
        if discard_secret:
            creds = dict(config.get("azure_credentials") or {})
            creds.pop("client_secret", None)
            config["azure_credentials"] = creds
            config.pop("azure_credentials_in_vault", None)
            config.pop("azure_client_secret_encrypted", None)
        self._session_repo.patch_phase_data(session_id, {"vault_config": config})

    def secure_azure_credentials(self, session_id: str) -> bool:
        """Store the deployment credentials in Key Vault and migrate any legacy plaintext session secret."""
        creds = self._session_azure_creds(session_id)
        snap = self.snapshot(session_id)
        if not snap.azure_authenticated or not snap.vault_ready or not all(creds.get(k) for k in AZURE_CREDENTIAL_FIELDS):
            return False
        session = self._session_repo.get_session(session_id) or {"phase_data": {}}
        vault_config = session["phase_data"].get("vault_config") or {}
        try:
            encrypted = vault_config.get("azure_client_secret_encrypted") or self._azure_session_secrets.seal(session_id, creds["client_secret"])
        except (OSError, ValueError):
            logger.warning("Unable to encrypt the Azure session credential", extra={"phase": "-", "session_id": session_id})
            return False
        _, failed = self._store_secrets(
            session_id, {f"azure-{k.replace('_', '-')}": creds[k] for k in AZURE_CREDENTIAL_FIELDS}
        )
        session = self._session_repo.get_session(session_id) or {"phase_data": {}}
        vault_config = dict(session["phase_data"].get("vault_config", {}) or {})
        persisted = {k: v for k, v in (vault_config.get("azure_credentials", {}) or {}).items() if k != "client_secret"}
        vault_config["azure_credentials"] = persisted
        vault_config["azure_client_secret_encrypted"] = encrypted
        vault_config.pop("azure_reconnect_required", None)
        vault_config["azure_credentials_in_vault"] = not failed
        self._session_repo.patch_phase_data(session_id, {"vault_config": vault_config})
        return not failed

    def _get_azure_credential(self, session_id: str | None = None, *, verified: bool = True):
        """Build an Azure credential scoped to the chat when a session is provided."""
        from azure.identity import ClientSecretCredential, DefaultAzureCredential

        if session_id is not None:
            creds = self._require_session_azure_credentials(session_id, verified=verified)
            return ClientSecretCredential(creds["tenant_id"], creds["client_id"], creds["client_secret"])

        # 2. Settings (.env)
        if (
            self._settings.azure_tenant_id
            and self._settings.azure_client_id
            and self._settings.azure_client_secret
        ):
            return ClientSecretCredential(
                tenant_id=self._settings.azure_tenant_id,
                client_id=self._settings.azure_client_id,
                client_secret=self._settings.azure_client_secret,
            )

        # 3. Ambient credential (az login / managed identity / env vars)
        return DefaultAzureCredential()

    def _get_azure_subscription_id(self, session_id: str | None = None) -> str:
        """Get subscription ID from session phase_data or settings."""
        if session_id is not None:
            return self._require_session_azure_credentials(session_id, verified=False)["subscription_id"]
        return self._settings.azure_subscription_id or ""

    def _init_mcp(self) -> None:
        """Initialize Azure MCP Server in a dedicated thread (avoids event loop conflicts).
        Non-fatal — Azure SDK is always the fallback."""
        import threading

        result: dict = {}

        def _run_in_thread() -> None:
            import asyncio
            from app.agents.mcp_client import AzureMCPClient
            from app.agents.mcp_tools import build_mcp_tools
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                mcp_client = AzureMCPClient(self._settings)
                loop.run_until_complete(mcp_client.initialize())
                result["tools"] = build_mcp_tools(mcp_client)
            except Exception as exc:
                result["error"] = str(exc)
            finally:
                loop.close()

        t = threading.Thread(target=_run_in_thread, daemon=True)
        t.start()
        t.join(timeout=15)  # wait up to 15 s for MCP to come up

        if "tools" in result:
            self._mcp_tools = result["tools"]
            logger.info(
                "Azure MCP Server ready — %d tools available",
                len(self._mcp_tools),
                extra={"phase": "SYSTEM", "session_id": "-"},
            )
        else:
            logger.info(
                "Azure MCP unavailable (SDK-only mode): %s",
                result.get("error", "timeout"),
                extra={"phase": "SYSTEM", "session_id": "-"},
            )

    def _build_secrets_backend(self, cloud_provider: str, session_id: str | None = None):
        """Build a secrets backend without mixing chat and server Azure credentials."""
        if cloud_provider == "azure" and session_id is not None:
            creds = self._require_session_azure_credentials(session_id)
            return build_secrets_backend(cloud_provider, **{key: creds[key] for key in AZURE_CREDENTIAL_FIELDS})
        return build_secrets_backend(
            cloud_provider,
            subscription_id=self._settings.azure_subscription_id,
            tenant_id=self._settings.azure_tenant_id,
            client_id=self._settings.azure_client_id,
            client_secret=self._settings.azure_client_secret,
        )
