from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceChoice:
    key: str
    label: str
    name_pattern: str
    name_hint: str
    existing_field: str = "name"


RESOURCE_GROUP = ResourceChoice("resource_group", "resource group", r"[\w().-]{1,89}[\w()-]|[\w()-]", "Use up to 90 letters, digits, underscores, hyphens, periods or parentheses. The last character cannot be a period.")
KEY_VAULT = ResourceChoice("vault", "Key Vault", r"(?!.*--)[a-zA-Z][a-zA-Z0-9-]{1,22}[a-zA-Z0-9]", "Use 3–24 letters, digits or hyphens. Start with a letter, end with a letter or digit, and avoid consecutive hyphens.")
STORAGE = ResourceChoice("storage", "storage account", r"[a-z0-9]{3,24}", "Use 3–24 lowercase letters or digits.")
WORKSPACE = ResourceChoice("workspace", "Databricks workspace", r"[a-zA-Z0-9_-]{3,64}", "Use 3–64 letters, digits, hyphens or underscores.")
CLUSTER = ResourceChoice("cluster", "Databricks cluster", r"[\w][\w .()-]{0,99}", "Use a cluster name for new compute, or the cluster ID to reuse compute.", existing_field="cluster ID")
FACTORY = ResourceChoice("factory", "Data Factory", r"(?!.*--)[a-zA-Z0-9][a-zA-Z0-9-]{1,61}[a-zA-Z0-9]", "Use 3–63 letters, digits or hyphens. Start and end with a letter or digit and avoid consecutive hyphens.")
CATALOG = ResourceChoice("catalog", "Unity Catalog catalog", r"[a-zA-Z][a-zA-Z0-9_]{0,62}", "Start with a letter and use up to 63 letters, digits or underscores.")
PIPELINE = ResourceChoice("pipeline", "Data Factory pipeline", r"[a-zA-Z][a-zA-Z0-9_]{0,62}", "Start with a letter and use up to 63 letters, digits or underscores.")

ARM_TYPES = {
    KEY_VAULT.key: "Microsoft.KeyVault/vaults",
    STORAGE.key: "Microsoft.Storage/storageAccounts",
    WORKSPACE.key: "Microsoft.Databricks/workspaces",
    FACTORY.key: "Microsoft.DataFactory/factories",
}


def resource_id_name(spec: ResourceChoice, text: str, subscription_id: str, group: str) -> str:
    prefix = f"/subscriptions/{subscription_id}/resourceGroups/{group}/providers/{ARM_TYPES[spec.key]}/"
    name = text[len(prefix):]
    if not text.casefold().startswith(prefix.casefold()) or not re.fullmatch(spec.name_pattern, name):
        raise ValueError(f"Enter the {spec.label} resource ID from the selected subscription and resource group **{group}**.")
    return name


def public_key_vault_name(url: str) -> str:
    match = re.fullmatch(rf"https://({KEY_VAULT.name_pattern})\.vault\.azure\.net/?", url, re.IGNORECASE | re.ASCII)
    if not match:
        raise ValueError("Enter the Azure Key Vault URI in the form `https://<vault-name>.vault.azure.net`.")
    return match[1].lower()


def public_key_vault_url(name: str) -> str:
    url = f"https://{name.lower()}.vault.azure.net"
    public_key_vault_name(url)
    return url


def collect_resource_choice(
    spec: ResourceChoice, previous: dict, message: str, interpret
) -> tuple[dict, str, list[str]]:
    """Collect a resource mode and identifier. Only an explicit approval can execute it."""
    choice = dict(previous)
    typed = message.strip().strip("\x60\"'")
    lower = typed.casefold()
    if lower == "change choice":
        choice.clear()
    elif lower in {"use existing", "create new"}:
        mode = "existing" if lower == "use existing" else "new"
        missing = choice.pop("not_found", False)
        if choice.get("mode") not in (None, mode) and not (missing and mode == "new"):
            choice.pop("name", None)
        choice["mode"] = mode
    elif lower not in {"", "yes", "no", "ok", "retry", "proceed", "continue", "approve", "ready", "start", "next", "review resource group", "create missing containers"}:
        if re.fullmatch(r"[\w().-]+", typed):
            choice.pop("not_found", None)
            choice["name"] = typed
        else:
            data = interpret(
                f"""Extract the user's choice for the {spec.label} currently being configured.
Return {{"mode": null, "name": null}}. Set mode to "existing" only for an explicit request
to reuse a resource, and "new" only for an explicit request to create one. Extract
the literal {spec.label} name or {spec.existing_field} from the user's message. Do not
extract names of other resources, assume defaults, or treat questions as choices.
If the message is ambiguous, leave the fields null.
User message: {json.dumps(message)}""",
                {},
            )
            if isinstance(data, dict):
                mode, name = data.get("mode"), data.get("name")
                if mode == "existing" or (mode == "new" and re.search(r"\b(create|new|provision)\b", lower)):
                    if choice.get("mode") not in (None, mode):
                        choice.pop("name", None)
                    choice["mode"] = mode
                if isinstance(name, str) and name.strip():
                    name = name.strip()
                    if re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])", message):
                        choice.pop("not_found", None)
                        choice["name"] = name

    name = choice.get("name")
    mode = choice.get("mode")
    if name and mode is None and spec != RESOURCE_GROUP:
        choice["mode"] = mode = "existing"
    pattern = r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+" if mode == "existing" and spec.existing_field == "cluster ID" else spec.name_pattern
    if name and not re.fullmatch(pattern, name):
        choice.pop("name")
        return choice, f"Please enter a valid {spec.label} {spec.existing_field if mode == 'existing' else 'name'}. {spec.name_hint}", ["Change choice"]
    if mode is None:
        if spec.key in ARM_TYPES:
            return choice, f"Enter an existing {spec.label} name or resource ID, or choose **Create new**.", ["Use existing", "Create new"]
        named = f" **{name}**" if name else ""
        return choice, f"Do you have an existing {spec.label}{named}, or should I create a new one?", ["Use existing", "Create new"]
    if not name:
        if mode == "new":
            return choice, f"What should I name the new {spec.label}? Enter the name you want to use.", ["Change choice"]
        field = "name or resource ID" if spec.key in ARM_TYPES else spec.existing_field
        return choice, f"Enter the {field} of the existing {spec.label}.", ["Change choice"]
    return choice, "", []
