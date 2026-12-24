from __future__ import annotations

import json
import os
from uuid import UUID, uuid4

from cryptography.fernet import InvalidToken

from app.agents.azure_deployment import AzureDeployment, DeploymentConnectionError, LOCAL_ENVS


class LocalSourceCredentials:
    """An encrypted credential file for a single local-development session."""

    def __init__(self, deployment: AzureDeployment) -> None:
        self._deployment = deployment

    @property
    def enabled(self) -> bool:
        return self._deployment.settings.app_env.lower() in LOCAL_ENVS

    def _path(self, session_id: str, reference: str):
        if not self.enabled:
            raise DeploymentConnectionError("Local SAP credential storage is available only in development.")
        folder = self._deployment.settings.sqlite_path_obj.parent
        return folder / f"{UUID(session_id)}-{UUID(reference)}.source-credentials.enc"

    def save(self, session_id: str, fields: dict[str, str]) -> str:
        reference = str(uuid4())
        path = self._path(session_id, reference)
        data = self._deployment.credential_cipher().encrypt(json.dumps([session_id, reference, fields]).encode())
        created = False
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
        except OSError:
            if created:
                self.discard(session_id, reference)
            raise DeploymentConnectionError("The backend could not save the encrypted local SAP credentials.") from None
        return reference

    def load(self, session_id: str, reference: str) -> dict[str, str]:
        try:
            path = self._path(session_id, reference)
            sid, ref, fields = json.loads(self._deployment.credential_cipher().decrypt(path.read_bytes()))
            if sid != session_id or ref != reference:
                raise InvalidToken()
            return fields
        except (OSError, InvalidToken, ValueError, TypeError):
            raise DeploymentConnectionError("The saved local SAP credentials are unavailable. Enter them again in the local SAP form.") from None

    def discard(self, session_id: str, reference: str) -> None:
        try:
            self._path(session_id, reference).unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
