from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

from azure.core.exceptions import ClientAuthenticationError, HttpResponseError
from azure.identity import ClientSecretCredential
from cryptography.fernet import Fernet, InvalidToken

from app.agents.resource_choices import RESOURCE_GROUP
from app.config import Settings

ARM_SCOPE = "https://management.azure.com/.default"
LOCAL_ENVS = {"development", "dev", "local", "test", "testing"}


class DeploymentConnectionError(RuntimeError):
    """An Azure deployment error safe to display in chat."""


class ResourceGroupReadDenied(DeploymentConnectionError):
    """A denied parent read can be handled with direct resource lookups."""


def azure_http_error_details(exc: HttpResponseError) -> str:
    error = exc.error
    inner = getattr(error, "innererror", None)
    codes = (getattr(error, "code", None), inner.get("code") if isinstance(inner, dict) else None)
    safe_codes = [code for code in codes if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_]+", code)]
    detail = f"HTTP {exc.status_code}" if exc.status_code else "Azure request failed"
    if safe_codes:
        detail += f" ({'/'.join(dict.fromkeys(safe_codes))})"
    headers = getattr(exc.response, "headers", None) or {}
    request_id = headers.get("x-ms-request-id") or headers.get("x-ms-correlation-request-id")
    if isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9-]{1,64}", request_id):
        detail += f", request ID `{request_id}`"
    return detail


@dataclass(frozen=True)
class DeploymentIdentity:
    tenant_id: str
    client_id: str
    subscription_id: str
    client_secret: str = field(repr=False)

    @classmethod
    def create(cls, tenant_id: str, client_id: str, subscription_id: str, client_secret: str):
        try:
            identifiers = [str(UUID(value.strip())) for value in (tenant_id, client_id, subscription_id)]
        except (AttributeError, ValueError):
            raise DeploymentConnectionError("Enter valid GUIDs for the Azure tenant, client, and subscription IDs.") from None
        if not client_secret.strip() or len(client_secret) > 4096:
            raise DeploymentConnectionError("Enter the client secret value for the deployment app.")
        return cls(*identifiers, client_secret)

    def credential(self) -> ClientSecretCredential:
        return ClientSecretCredential(
            self.tenant_id, self.client_id, self.client_secret,
            connection_timeout=5, read_timeout=10, retry_total=1,
        )


class AzureDeployment:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def allow_server_connection(self) -> bool:
        enabled = self.settings.allow_server_azure_target
        if enabled is None:
            enabled = self.settings.app_env.lower() in LOCAL_ENVS
        return enabled and all((
            self.settings.azure_tenant_id, self.settings.azure_client_id,
            self.settings.azure_subscription_id, self.settings.azure_client_secret,
        ))

    def server_identity(self) -> DeploymentIdentity:
        if not self.allow_server_connection:
            raise DeploymentConnectionError("The server's Azure test connection is unavailable. Connect a client Azure account.")
        return DeploymentIdentity.create(
            self.settings.azure_tenant_id or "", self.settings.azure_client_id or "",
            self.settings.azure_subscription_id or "", self.settings.azure_client_secret or "",
        )

    def credential_cipher(self) -> Fernet:
        configured = self.settings.azure_target_credential_key
        if configured:
            try:
                return Fernet(configured.get_secret_value().strip().encode())
            except (ValueError, TypeError):
                raise DeploymentConnectionError("The server's deployment credential encryption key is invalid. Ask the app administrator to check its configuration.") from None
        if self.settings.app_env.lower() not in LOCAL_ENVS:
            raise DeploymentConnectionError("The server needs a deployment credential encryption key before it can save client connections. Ask the app administrator to configure it.")
        path = self.settings.sqlite_path_obj.with_suffix(".azure-key")
        try:
            if not path.exists():
                self._create_local_key(path)
            return Fernet(path.read_bytes())
        except (OSError, TypeError, ValueError):
            raise DeploymentConnectionError("The server could not open its local deployment credential key. Ask the app administrator to check the key and database directory.") from None

    @staticmethod
    def _create_local_key(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_name(f".{uuid4().hex}.azure-key")
        try:
            fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(Fernet.generate_key())
            try:
                os.link(draft, path)
            except FileExistsError:
                pass
        finally:
            draft.unlink(missing_ok=True)

    def seal(self, session_id: str, connection_id: str, identity: DeploymentIdentity) -> str:
        payload = json.dumps([session_id, connection_id, identity.client_secret]).encode()
        return self.credential_cipher().encrypt(payload).decode()

    def resolve(self, session_id: str, data: dict) -> DeploymentIdentity:
        target = data.get("azure_target") or {}
        if target.get("source") == "server":
            identity = self.server_identity()
            if any(getattr(identity, key) != target.get(key) for key in ("tenant_id", "client_id", "subscription_id")):
                raise DeploymentConnectionError("The server's Azure connection changed. Choose the deployment connection again in chat.")
            return identity
        if target.get("source") != "client":
            raise DeploymentConnectionError("Connect a deployment Azure account in chat first.")
        try:
            sid, cid, secret = json.loads(self.credential_cipher().decrypt(data["azure_target_secret"].encode()))
            if sid != session_id or cid != target["id"]:
                raise InvalidToken()
        except (InvalidToken, KeyError, ValueError, TypeError):
            raise DeploymentConnectionError("The saved deployment credentials are unavailable. Reconnect the Azure account in chat.") from None
        return DeploymentIdentity.create(target["tenant_id"], target["client_id"], target["subscription_id"], secret)

    @staticmethod
    def check_identity(identity: DeploymentIdentity) -> None:
        try:
            with identity.credential() as credential:
                credential.get_token(ARM_SCOPE)
        except ClientAuthenticationError as exc:
            detail = str(exc).lower()
            if any(text in detail for text in (
                "unable to connect to proxy", "failed to establish a new connection",
                "name resolution", "certificate verify failed", "connection timed out",
            )):
                raise DeploymentConnectionError("The backend could not reach Azure sign-in. Check its network, proxy, or trusted certificates and retry.") from None
            if "aadsts7000215" in detail:
                raise DeploymentConnectionError("Azure rejected the client secret. Enter the secret value from the app registration.") from None
            if "aadsts7000222" in detail:
                raise DeploymentConnectionError("The Azure client secret has expired. Reconnect using a valid secret value.") from None
            raise DeploymentConnectionError("Azure could not authenticate this deployment connection. Check the tenant, client ID, and client secret value.") from None
        except Exception:
            raise DeploymentConnectionError("The backend could not reach Azure sign-in. Check its network access and retry.") from None

    @staticmethod
    def group_name(value: str) -> str:
        name = value.strip()
        if not re.fullmatch(RESOURCE_GROUP.name_pattern, name):
            raise DeploymentConnectionError("Enter a valid Azure resource group name, with no trailing period.")
        return name

    @staticmethod
    def resource_client(identity: DeploymentIdentity):
        try:
            from azure.mgmt.resource.resources import ResourceManagementClient
        except ImportError:
            from azure.mgmt.resource import ResourceManagementClient
        return ResourceManagementClient(
            identity.credential(), identity.subscription_id,
            connection_timeout=5, read_timeout=10, retry_total=1,
        )

    def check_group(self, identity: DeploymentIdentity, group: str):
        error_type = DeploymentConnectionError
        try:
            with self.resource_client(identity) as client:
                return client.resource_groups.get(group)
        except HttpResponseError as exc:
            code = getattr(getattr(exc, "error", None), "code", None)
            if exc.status_code == 403 or code == "AuthorizationFailed":
                error_type = ResourceGroupReadDenied
                reason = (
                    f"Azure denied resource-group read access ({azure_http_error_details(exc)}). "
                    "Verify the group and subscription with IT support."
                )
            elif exc.status_code == 404 or code in {"ResourceGroupNotFound", "SubscriptionNotFound"}:
                reason = "Azure could not find this resource group in the selected subscription. Check the group name and subscription."
            elif exc.status_code == 401:
                reason = "Azure rejected the deployment credentials. Reconnect the target account in chat."
            else:
                reason = "Azure could not verify the resource group. Retry the read check or change the deployment connection."
        except Exception:
            reason = "The backend could not complete the Azure resource-group check. Check its Azure connectivity and retry."
        raise error_type(
            f"I couldn't verify **{group}** in subscription \x60{identity.subscription_id}\x60 using client "
            f"\x60{identity.client_id}\x60. {reason}"
        )
