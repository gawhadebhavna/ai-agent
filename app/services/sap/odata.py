from __future__ import annotations

import base64
import re
import shlex
import ssl
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit

import requests

MAX_METADATA_BYTES = 8 * 1024 * 1024
ENTITY_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_CURL = re.compile(r"(?im)^\s*(?:```(?:bash|sh|shell|powershell|text)?\s*)?curl(?:\.exe)?(?:\s|$)")
_ENTITY_LINE = re.compile(r"(?im)^\s*(?:entity|table)(?: name)?\s*:\s*`?([A-Za-z_][A-Za-z0-9_]{0,127})`?[ \t]*$")
_METADATA_PATH = re.compile(r"/sap/opu/odata/sap/[A-Za-z0-9_]+/\$metadata", re.IGNORECASE)


class SapMetadataError(ValueError):
    """An SAP metadata error with a message safe to display in chat."""


class SapAuthenticationError(SapMetadataError):
    """SAP rejected the username or password for the metadata request."""


@dataclass(frozen=True)
class MetadataRequest:
    url: str
    headers: dict[str, str] = field(repr=False)


def contains_curl(message: str) -> bool:
    return _CURL.search(message) is not None


def parse_curl(message: str) -> tuple[MetadataRequest, str | None]:
    """Accept the request fields from a pasted curl command without executing it."""
    match = _CURL.search(message)
    if match is None or len(message) > 24_000:
        raise SapMetadataError("Paste a single SAP OData metadata curl command.")
    entity = _ENTITY_LINE.search(message)
    command = _ENTITY_LINE.sub("", message[match.start():])
    command = re.sub(r"(?m)^\s*```(?:bash|sh|shell|powershell|text)?\s*$", "", command)
    command = re.sub(r"(?:\\+|`|\^)\s*\r?\n", " ", command)
    command = command.replace(r"https\://", "https://").replace(r"\--", "--")
    try:
        tokens = shlex.split(command)
    except ValueError:
        raise SapMetadataError("Check the quotes in the SAP metadata curl command and paste it again.") from None

    url = None
    headers = {"Accept": "application/xml"}
    arguments = iter(tokens[1:])
    for token in arguments:
        if token in {"--location", "-L"}:
            continue
        if token in {"--request", "-X"} and next(arguments, "").upper() == "GET":
            continue
        if token in {"--header", "-H"}:
            name, separator, value = next(arguments, "").partition(":")
            name = name.strip().lower()
            value = value.strip()
            if not separator or not value or any(ord(char) < 32 for char in value):
                raise SapMetadataError("Check the Accept, Authorization and Cookie headers in the SAP request.")
            if name in {"authorization", "cookie"}:
                headers[name.title()] = value
            elif name != "accept":
                raise SapMetadataError("Use the Accept, Authorization and Cookie headers for the SAP metadata request.")
        elif token == "--url" and url is None:
            url = next(arguments, "")
        elif token.lower().startswith("https://") and url is None:
            url = token
        else:
            raise SapMetadataError("Paste an HTTPS GET curl command for SAP `$metadata` with its request headers.")

    if not url or not ({"Authorization", "Cookie"} & headers.keys()):
        raise SapMetadataError("Include the SAP `$metadata` HTTPS URL and its Authorization or Cookie header.")
    return MetadataRequest(url, headers), entity[1] if entity else None


def _https_origin(url: str) -> tuple[str, int]:
    if any(char.isspace() or char == "\\" for char in url):
        raise ValueError
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.fragment:
        raise ValueError
    return parts.hostname.casefold(), parts.port or 443


def _gateway_origin(url: str) -> str:
    _https_origin(url)
    parts = urlsplit(url)
    if parts.path not in {"", "/"} or parts.query:
        raise ValueError
    return f"https://{parts.netloc}"


def default_gateway_url(allowed_origins: str) -> str:
    origins = [origin.strip() for origin in allowed_origins.split(",") if origin.strip()]
    try:
        return _gateway_origin(origins[0]) if len(origins) == 1 else ""
    except ValueError:
        return ""


def build_metadata_request(gateway_url: str, service_name: str, client_id: str, username: str, password: str) -> MetadataRequest:
    service_name = service_name.strip()
    username = username.strip()
    try:
        gateway = _gateway_origin(gateway_url.strip())
    except ValueError:
        raise SapMetadataError("Enter the SAP Gateway HTTPS address with its hostname and port.") from None
    if not re.fullmatch(r"[A-Za-z0-9_]{1,128}", service_name):
        raise SapMetadataError("Enter the SAP service name, such as `API_SALES_ORDER_SRV`.")
    if not re.fullmatch(r"[0-9]{3}", client_id):
        raise SapMetadataError("Enter a three-digit SAP client ID, such as `100`.")
    if not username or ":" in username or not password or any(char in username + password for char in "\r\n\x00"):
        raise SapMetadataError("Enter a valid SAP username and password.")

    path = f"/sap/opu/odata/sap/{service_name}/$metadata"
    url = f"{gateway}{path}?{urlencode({'sap-client': client_id})}"
    authorization = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return MetadataRequest(url, {"Accept": "application/xml", "Authorization": f"Basic {authorization}"})


def validate_metadata_url(url: str, allowed_origins: str) -> None:
    try:
        origin = _https_origin(url)
        parts = urlsplit(url)
        query = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=True)
        if not _METADATA_PATH.fullmatch(parts.path) or len(query) > 1:
            raise ValueError
        if query and (query[0][0] != "sap-client" or not re.fullmatch(r"[0-9]{3}", query[0][1])):
            raise ValueError
    except ValueError:
        raise SapMetadataError("Use a SAP Gateway OData V2 service `$metadata` URL with an optional three-digit `sap-client`.") from None
    try:
        configured = {_https_origin(value.strip()) for value in allowed_origins.split(",") if value.strip()}
    except ValueError:
        raise SapMetadataError("Check the backend's `SAP_ODATA_ALLOWED_ORIGINS` configuration.") from None
    if origin not in configured:
        raise SapMetadataError("The SAP Gateway origin must be configured in `SAP_ODATA_ALLOWED_ORIGINS` on the backend.")


def _tls_error_message(address: str, error: requests.exceptions.SSLError) -> str:
    cause: BaseException | None = error
    while cause is not None and not isinstance(cause, ssl.SSLCertVerificationError):
        cause = cause.__cause__ or cause.__context__

    if isinstance(cause, ssl.SSLCertVerificationError):
        # OpenSSL X.509 verification codes for expiry and hostname or IP mismatch.
        if cause.verify_code == 10:
            return f"The SAP Gateway TLS certificate for `{address}` has expired. Ask your SAP administrator to renew the certificate, then retry."
        if cause.verify_code in {62, 64}:
            return f"The SAP Gateway TLS certificate does not match `{address}`. Use the Gateway hostname listed on the certificate."
    return f"The backend reached `{address}` but could not verify the SAP TLS certificate. Check the Gateway hostname and `SSL_CA_BUNDLE`."


def fetch_metadata(request: MetadataRequest, *, allowed_origins: str, ca_bundle: str | None) -> bytes:
    validate_metadata_url(request.url, allowed_origins)
    gateway = urlsplit(request.url)
    address = gateway.netloc if gateway.port else f"{gateway.netloc}:443"
    try:
        with requests.Session() as client:
            # Use the supplied SAP authentication without inheriting a netrc login or proxy.
            client.trust_env = False
            with client.get(request.url, headers=request.headers, allow_redirects=False, stream=True,
                            verify=ca_bundle or True, timeout=(8, 30)) as response:
                if response.status_code in {401, 403}:
                    raise SapAuthenticationError("SAP rejected the connection. Check the credentials and access to this service, then reconnect.")
                if 300 <= response.status_code < 400:
                    raise SapMetadataError("SAP redirected the request. Check that the connection points to the direct Gateway address.")
                if response.status_code == 404:
                    raise SapMetadataError("SAP could not find the OData service. Check the service name and SAP client.")
                if response.status_code != 200:
                    raise SapMetadataError(f"SAP returned HTTP {response.status_code} for the metadata request.")
                payload = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    payload.extend(chunk)
                    if len(payload) > MAX_METADATA_BYTES:
                        raise SapMetadataError("The SAP metadata document exceeds the 8 MB limit.")
                return bytes(payload)
    except requests.exceptions.SSLError as exc:
        raise SapMetadataError(_tls_error_message(address, exc)) from None
    except requests.exceptions.ConnectTimeout:
        raise SapMetadataError(
            f"The connection from the backend to SAP Gateway `{address}` timed out. Check the VPN or private network route and port from the backend machine."
        ) from None
    except requests.exceptions.ReadTimeout:
        raise SapMetadataError(f"The backend connected to SAP Gateway `{address}`, but SAP did not return metadata before the request timed out.") from None
    except requests.exceptions.ConnectionError:
        raise SapMetadataError(f"The backend could not connect to SAP Gateway `{address}`. Verify the Gateway address and test its port from the backend machine.") from None
    except requests.RequestException:
        raise SapMetadataError(f"The backend could not complete the SAP metadata request to `{address}`.") from None
