from __future__ import annotations

import json
import os
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken

from app.config import Settings


class AzureSessionSecrets:
    """Keep session-bound Azure secrets encrypted across backend restarts."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._path = settings.sqlite_path_obj.with_suffix(".azure-key")

    def _cipher(self, *, create: bool) -> Fernet:
        setting = self._settings.azure_target_credential_key
        if setting:
            return Fernet(setting.get_secret_value().strip().encode())
        if self._settings.app_env.lower() not in {"development", "dev", "local", "test", "testing"}:
            raise ValueError("Azure credential encryption key unavailable")
        if create and not self._path.exists():
            draft = self._path.with_name(f".{uuid4().hex}.azure-key")
            try:
                fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(Fernet.generate_key())
                try:
                    os.link(draft, self._path)
                except FileExistsError:
                    pass
            finally:
                draft.unlink(missing_ok=True)
        return Fernet(self._path.read_bytes())

    def seal(self, session_id: str, secret: str) -> str:
        return self._cipher(create=True).encrypt(json.dumps([session_id, secret]).encode()).decode()

    def open(self, session_id: str, encrypted: str) -> str | None:
        try:
            owner, secret = json.loads(self._cipher(create=False).decrypt(encrypted.encode()))
            if owner == session_id and isinstance(secret, str):
                return secret
        except (InvalidToken, OSError, ValueError, TypeError):
            pass
        return None
