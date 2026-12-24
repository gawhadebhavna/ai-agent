from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from azure.core.exceptions import AzureError, ClientAuthenticationError, HttpResponseError
from azure.storage.blob import BlobClient

from app.agents.migration_progress import SAP_METADATA_ACTION, SAP_ODATA_CHANGE_ACTION, azure_sign_in_prompt
from app.services.azure import azure_request_details
from app.services.blob import update_blob_bytes
from app.services.sap.metadata_config import CSV_CONTAINER, CSV_PATH, ODataMetadata, merge_entity
from app.services.sap.odata import (
    ENTITY_NAME, MetadataRequest, SapAuthenticationError, SapMetadataError, build_metadata_request,
    contains_curl, fetch_metadata, parse_curl,
)

if TYPE_CHECKING:
    from app.agents.migration_orchestrator import MigrationOrchestratorService
    from app.schemas.chat import SapODataInput

CONNECTION_PROMPT = "Enter the SAP Gateway address, OData service name, SAP client, username, and password in the connection form."
_EXPLICIT_ENTITY = re.compile(
    r"(?:please |(?:can|could|would) you )?"
    r"(?:(?:(?:extract|generate|export|get|fetch) )?(?:the )?(?:sap )?metadata for (?:the )?(?:entity |table )?"
    r"|(?:entity|table)(?: name)?\s*:\s*)`?([A-Za-z_][A-Za-z0-9_]{0,127})`?(?:,? please)?[.!?]?",
    re.IGNORECASE,
)
_SENSITIVE_REQUEST = re.compile(r"(?i)\bcurl(?:\.exe)?\s+(?:-|[\"']?https)|\bauthorization\s*:\s*(?:basic|bearer)\s+|\bcookie\s*:\s*[^\r\n=]+=")


def _requested_entity(text: str, profile: dict) -> str | None:
    if explicit := _EXPLICIT_ENTITY.fullmatch(text):
        return explicit[1]

    candidate = text.strip("`")
    if not ENTITY_NAME.fullmatch(candidate) or candidate.casefold() in {"yes", "no", "ok", "thanks", "help", "cancel"}:
        return None
    if profile.get("awaiting_entity"):
        return candidate
    if profile.get("secret_name") and (
        any(candidate.casefold() == name.casefold() for name in profile.get("entities", []))
        or "_" in candidate or (len(candidate) >= 4 and candidate.isupper()) or re.search(r"[a-z][A-Z]", candidate)
    ):
        return candidate
    return None


def _entity_prompt(metadata: ODataMetadata | None = None) -> str:
    if metadata is None:
        return "Which SAP OData entity should I export? Enter an entity name such as `A_SalesOrder`."
    preferred = [name for name in ("A_SalesOrder", "A_SalesOrderItem") if name in metadata.entities]
    names = list(dict.fromkeys([*preferred, *metadata.entities]))[:6]
    return "Which SAP OData entity should I export? This service includes " + ", ".join(f"`{name}`" for name in names) + "."


def handle_sap_metadata_message(
    service: MigrationOrchestratorService, session: dict, message: str, *, approval_pending: bool,
    connection: SapODataInput | None = None,
) -> tuple[str, str] | None:
    """Handle explicit SAP metadata inputs before chat history or LangGraph sees them."""
    session_id = session["session_id"]
    data = session.get("phase_data") or {}
    saved = data.get("sap_odata_request") or {}
    text = message.strip()
    pasted = contains_curl(message) or _SENSITIVE_REQUEST.search(message) is not None
    name = _requested_entity(text, saved)
    action = text.casefold()
    start = action in {SAP_METADATA_ACTION.casefold(), "extract metadata", "extract sap metadata", "sap odata"}
    change = action in {SAP_ODATA_CHANGE_ACTION.casefold(), "connect sap odata", "connect to sap"}
    cancel = action == "cancel sap connection"
    incoming_connection = connection is not None or pasted
    is_sap = session.get("source_system") == "sap_s4" or data.get("source_system") == "sap_s4"
    if not incoming_connection and (not is_sap or not (start or name or change or cancel)):
        return None

    public_text = "[SAP OData connection submitted]" if connection is not None else ("[SAP OData request submitted]" if pasted else text)
    snapshot = service.snapshot(session_id)
    if approval_pending:
        return public_text, "Resolve the pending approval before generating SAP metadata."
    if not is_sap or snapshot.cloud_provider != "azure" or not snapshot.vault_ready or not snapshot.storage_ready:
        return public_text, "ERROR: Select SAP S/4HANA and set up Azure Key Vault and storage before submitting a SAP metadata request."
    profile = dict(saved)
    if cancel and not incoming_connection:
        profile.pop("connection_required", None)
        profile.pop("entity", None)
        if not profile.get("secret_name"):
            profile.pop("awaiting_entity", None)
        service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
        return public_text, "SAP connection setup canceled."
    if not incoming_connection and (start or change):
        if start:
            profile.pop("entity", None)
        profile["awaiting_entity"] = True
        if change or not profile.get("secret_name"):
            profile["connection_required"] = True
        service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
        if prompt := azure_sign_in_prompt(snapshot):
            return public_text, prompt
        return public_text, CONNECTION_PROMPT if profile.get("connection_required") else _entity_prompt()

    if prompt := azure_sign_in_prompt(snapshot):
        if incoming_connection and not profile.get("connection_required"):
            profile["connection_required"] = True
            service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
        return public_text, prompt

    try:
        if connection is not None:
            profile["connection_required"] = True
            service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
            request = build_metadata_request(
                connection.gateway_url, connection.service_name, connection.client_id,
                connection.username, connection.password.get_secret_value(),
            )
            name = profile.get("entity")
        elif pasted:
            request, explicit_name = parse_curl(message)
            name = explicit_name or profile.get("entity")
        else:
            profile["entity"] = name
            profile["awaiting_entity"] = True
            if not profile.get("secret_name"):
                profile["connection_required"] = True
                service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
                return public_text, f"Selected **{name}**. {CONNECTION_PROMPT}"
            service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})

        backend = service._build_secrets_backend("azure", session_id)
        if not incoming_connection:
            stored = backend.get_secret(snapshot.vault_uri, profile["secret_name"])
            if not stored:
                raise SapAuthenticationError("The saved SAP connection could not be read from Key Vault. Reconnect using the form.")
            try:
                request = MetadataRequest(**json.loads(stored))
            except (ValueError, TypeError) as exc:
                raise SapAuthenticationError("The saved SAP connection is invalid. Reconnect using the form.") from exc

        xml = fetch_metadata(request, allowed_origins=service._settings.sap_odata_allowed_origins,
                             ca_bundle=service._settings.ssl_ca_bundle)
        metadata = ODataMetadata(xml)
        entities = list(metadata.entities)
        if name and name not in metadata.entities:
            matches = [entity for entity in entities if entity.casefold() == name.casefold()]
            if len(matches) != 1:
                profile.update(entity=name, awaiting_entity=True, connection_required=True)
                if not incoming_connection:
                    profile["entities"] = entities
                service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
                return public_text, (
                    f"ERROR: This SAP service does not expose `{name}`. Enter a service that exposes it in the connection form. "
                    + (_entity_prompt(metadata) if not incoming_connection else "")
                ).strip()
            name = matches[0]
        if incoming_connection:
            secret_name = f"sap-odata-{session_id}"
            backend.store_secret(snapshot.vault_uri, secret_name, json.dumps({"url": request.url, "headers": request.headers}))
            profile = {"secret_name": secret_name, "awaiting_entity": True, "entities": entities}
            if connection is not None:
                profile.update(gateway_url=connection.gateway_url.strip(), service_name=connection.service_name.strip(),
                               client_id=connection.client_id)
            if name:
                profile["entity"] = name
            service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
        if not name:
            return public_text, "SAP OData connection verified and saved in Key Vault. " + _entity_prompt(metadata)

        rows = metadata.rows(name)
        account = snapshot.storage.get("storage_account", "")
        if not re.fullmatch(r"[a-z0-9]{3,24}", account):
            raise SapMetadataError("The selected Azure storage account is missing or invalid in this chat.")
        with service._get_azure_credential(session_id) as credential:
            with BlobClient(f"https://{account}.blob.core.windows.net", CSV_CONTAINER, CSV_PATH, credential=credential) as blob:
                update_blob_bytes(blob, lambda existing: merge_entity(existing, rows), "text/csv; charset=utf-8")

        profile.pop("entity", None)
        profile.pop("awaiting_entity", None)
        profile.pop("connection_required", None)
        profile["entities"] = entities
        service._session_repo.patch_phase_data(session_id, {
            "sap_odata_request": profile,
            "sap_metadata_csv": {"entity": name, "field_count": len(rows), "storage_account": account,
                                 "container": CSV_CONTAINER, "path": CSV_PATH},
        })
        return public_text, (
            f"**SAP metadata CSV saved.** Exported {len(rows)} field definitions for `{name}` to "
            f"`{CSV_CONTAINER}/{CSV_PATH}` in storage account `{account}`.\n\n"
            "Enter another entity name to add its fields to the same CSV."
        )
    except SapAuthenticationError as exc:
        profile["connection_required"] = True
        service._session_repo.patch_phase_data(session_id, {"sap_odata_request": profile})
        return public_text, f"ERROR: {exc}"
    except SapMetadataError as exc:
        return public_text, f"ERROR: {exc}"
    except HttpResponseError as exc:
        if isinstance(exc, ClientAuthenticationError) and any(code in str(exc) for code in ("AADSTS7000215", "AADSTS7000222")):
            service.invalidate_azure_credentials(session_id, discard_secret=True)
            return public_text, "ERROR: Azure rejected the client secret. Enter a current secret value in the Azure reconnection form."
        return public_text, f"ERROR: Azure could not complete the Key Vault or landing CSV operation ({azure_request_details(exc)})."
    except AzureError:
        return public_text, "ERROR: The backend could not reach Azure to save the SAP connection or metadata CSV."
    except ValueError as exc:
        # Azure session credential errors are raised before a service client is constructed.
        return public_text, f"ERROR: {exc}" if str(exc).startswith(("Enter the Azure", "Choose **Verify Azure", "Reconnect Azure")) else (
            "ERROR: The SAP metadata request could not be processed with the current connection settings."
        )
