from __future__ import annotations

import re

from azure.core.exceptions import HttpResponseError
from azure.storage.blob import BlobServiceClient

from app.config import Settings
from app.core.exceptions import ProviderConfigurationError


def resource_management_client(credential, subscription_id: str):
    try:
        from azure.mgmt.resource.resources import ResourceManagementClient
    except ImportError:
        from azure.mgmt.resource import ResourceManagementClient

    return ResourceManagementClient(credential, subscription_id)


def azure_request_details(exc: HttpResponseError) -> str:
    code = getattr(exc.error, "code", None)
    status = f"HTTP {exc.status_code}" if exc.status_code else "Azure request failed"
    if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_]+", code):
        return f"{status}, {code}"
    return status


class AzureBlobClientFactory:
    """Creates Azure Blob Storage clients from settings.

    Mirrors the AWSClientFactory pattern.
    """

    def __init__(self, settings: Settings) -> None:
        if not settings.has_azure_blob_credentials:
            raise ProviderConfigurationError(
                "AZURE_STORAGE_CONNECTION_STRING is required for Azure Blob Storage."
            )
        self._connection_string = settings.azure_storage_connection_string
        self._ssl_verify = settings.ssl_verify_option

    def blob_service(self) -> BlobServiceClient:
        return BlobServiceClient.from_connection_string(
            self._connection_string,
            connection_verify=self._ssl_verify,
        )
