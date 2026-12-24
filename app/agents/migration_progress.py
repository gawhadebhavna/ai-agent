from __future__ import annotations

"""
Derives migration progress from persisted session data.

The session repository is the single source of truth. Phase, the status block
shown to the LLM, the next recommended step and quick-reply suggestions are all
computed from it, so the chat can never drift away from what actually exists.
"""

from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.schemas.chat import MigrationPhase

DEFAULT_RESOURCE_GROUP = "migration-rg"
STORAGE_CONTAINERS = ("landing", "metadata", "bronze", "silver")
STORAGE_CHOICE_PROMPT = "Choose **Create storage** or **Use existing storage** for this migration."
SAP_METADATA_ACTION = "Generate SAP metadata CSV"
SAP_ODATA_CHANGE_ACTION = "Change SAP service"

# ---------------------------------------------------------------------------
# Region catalog
# ---------------------------------------------------------------------------

AZURE_REGIONS: dict[str, str] = {
    "eastus": "East US", "eastus2": "East US 2", "centralus": "Central US",
    "northcentralus": "North Central US", "southcentralus": "South Central US",
    "westcentralus": "West Central US", "westus": "West US", "westus2": "West US 2",
    "westus3": "West US 3", "canadacentral": "Canada Central", "canadaeast": "Canada East",
    "brazilsouth": "Brazil South", "northeurope": "North Europe", "westeurope": "West Europe",
    "uksouth": "UK South", "ukwest": "UK West", "francecentral": "France Central",
    "germanywestcentral": "Germany West Central", "switzerlandnorth": "Switzerland North",
    "norwayeast": "Norway East", "swedencentral": "Sweden Central", "italynorth": "Italy North",
    "polandcentral": "Poland Central", "uaenorth": "UAE North", "qatarcentral": "Qatar Central",
    "southafricanorth": "South Africa North", "centralindia": "Central India",
    "southindia": "South India", "westindia": "West India", "eastasia": "East Asia",
    "southeastasia": "Southeast Asia", "japaneast": "Japan East", "japanwest": "Japan West",
    "koreacentral": "Korea Central", "australiaeast": "Australia East",
    "australiasoutheast": "Australia Southeast",
}

AWS_REGIONS: dict[str, str] = {
    "us-east-1": "US East (N. Virginia)", "us-east-2": "US East (Ohio)",
    "us-west-1": "US West (N. California)", "us-west-2": "US West (Oregon)",
    "ca-central-1": "Canada (Central)", "sa-east-1": "South America (São Paulo)",
    "eu-west-1": "Europe (Ireland)", "eu-west-2": "Europe (London)", "eu-west-3": "Europe (Paris)",
    "eu-central-1": "Europe (Frankfurt)", "eu-north-1": "Europe (Stockholm)",
    "me-central-1": "Middle East (UAE)", "ap-south-1": "Asia Pacific (Mumbai)",
    "ap-southeast-1": "Asia Pacific (Singapore)", "ap-southeast-2": "Asia Pacific (Sydney)",
    "ap-northeast-1": "Asia Pacific (Tokyo)",
}

GCP_REGIONS: dict[str, str] = {
    "us-central1": "Iowa", "us-east1": "South Carolina", "us-west1": "Oregon",
    "europe-west1": "Belgium", "europe-west2": "London", "asia-south1": "Mumbai",
    "asia-southeast1": "Singapore",
}

REGIONS_BY_PROVIDER: dict[str, dict[str, str]] = {
    "azure": AZURE_REGIONS,
    "aws": AWS_REGIONS,
    "gcp": GCP_REGIONS,
}

_POPULAR_REGIONS: dict[str, list[str]] = {
    "azure": ["East US", "Central US", "West Europe", "Southeast Asia"],
    "aws": ["us-east-1", "eu-west-1", "ap-south-1", "us-west-2"],
    "gcp": ["us-central1", "europe-west1", "asia-south1"],
}


def normalize_region(provider: str, region: str) -> str | None:
    """Map user/LLM input like 'Central US' or 'centralus' to a canonical region code."""
    catalog = REGIONS_BY_PROVIDER.get(provider, {})
    raw = region.strip().lower()
    if raw in catalog:
        return raw
    compact = raw.replace(" ", "").replace("_", "").replace("(", "").replace(")", "")
    if provider == "azure" and compact in catalog:
        return compact
    for code, display in catalog.items():
        if display.lower() == raw:
            return code
    return None


# ---------------------------------------------------------------------------
# Snapshot of everything the assistant needs to know
# ---------------------------------------------------------------------------

AZURE_CREDENTIAL_FIELDS = ("tenant_id", "client_id", "client_secret", "subscription_id")


def saved_azure_fields(vault_config: dict[str, Any]) -> list[str]:
    creds = vault_config.get("azure_credentials") or {}
    return [
        key for key in AZURE_CREDENTIAL_FIELDS
        if creds.get(key) or (key == "client_secret" and vault_config.get("azure_client_secret_encrypted")
                              and not vault_config.get("azure_reconnect_required"))
    ]


@dataclass
class MigrationSnapshot:
    source_system: str | None
    source_display: str | None
    source_required_keys: list[str]
    cloud_provider: str | None
    cloud_region: str | None
    resource_group: str
    resource_group_set: bool
    azure_creds_collected: list[str]
    azure_authenticated: bool
    vault_name: str | None
    vault_uri: str | None
    stored_secret_names: list[str]
    pending_secret_names: list[str]
    source_creds_from_settings: bool
    storage: dict[str, Any]
    pipeline_tables: list[dict[str, Any]]
    sap_metadata_csv: dict[str, Any]
    sap_odata_connected: bool
    databricks: dict[str, Any]
    databricks_pat_available: bool
    metadata_loaded: bool
    pipeline_configured: bool
    adf: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    # --- derived flags -----------------------------------------------------

    @property
    def cloud_target_set(self) -> bool:
        return bool(self.cloud_provider and self.cloud_region)

    @property
    def azure_creds_missing(self) -> list[str]:
        return [key for key in AZURE_CREDENTIAL_FIELDS if key not in self.azure_creds_collected]

    @property
    def cloud_creds_ready(self) -> bool:
        return self.cloud_provider == "azure" and not self.azure_creds_missing

    @property
    def vault_ready(self) -> bool:
        return bool(self.vault_uri)

    @property
    def source_creds_missing(self) -> list[str]:
        if self.source_creds_from_settings:
            return []
        return [k for k in self.source_required_keys if f"source-{k}" not in self.stored_secret_names]

    @property
    def storage_ready(self) -> bool:
        return bool(self.storage.get("provisioned"))

    @property
    def storage_reuse(self) -> dict[str, Any] | None:
        return self.storage.get("reuse")

    @property
    def metadata_ready(self) -> bool:
        return bool(self.pipeline_tables)

    @property
    def databricks_ready(self) -> bool:
        return bool(self.databricks.get("workspace_url"))

    @property
    def notebooks_ready(self) -> bool:
        return int(self.databricks.get("notebooks_uploaded_count") or 0) > 0

    @property
    def adf_ready(self) -> bool:
        return bool(self.adf.get("provisioned"))


def build_snapshot(
    session: dict[str, Any],
    settings: Settings,
    source_registry,
    pending_secret_names: list[str] | None = None,
) -> MigrationSnapshot:
    phase_data = session.get("phase_data", {}) or {}
    vault_config = phase_data.get("vault_config", {}) or {}
    azure_fields = saved_azure_fields(vault_config)

    source_system = phase_data.get("source_system") or session.get("source_system")
    plugin = source_registry.get_plugin(source_system) if source_system else None
    stored = list(vault_config.get("stored_secret_names", []) or [])

    return MigrationSnapshot(
        source_system=source_system,
        source_display=plugin.display_name if plugin else None,
        source_required_keys=[f.key for f in plugin.required_cred_fields] if plugin else [],
        cloud_provider=session.get("cloud_provider"),
        cloud_region=phase_data.get("cloud_region"),
        resource_group=vault_config.get("resource_group")
        or settings.azure_resource_group
        or DEFAULT_RESOURCE_GROUP,
        resource_group_set=bool(vault_config.get("resource_group")),
        azure_creds_collected=azure_fields,
        azure_authenticated=bool(vault_config.get("azure_authenticated")) and len(azure_fields) == len(AZURE_CREDENTIAL_FIELDS),
        vault_name=vault_config.get("vault_name") if vault_config.get("vault_uri") else None,
        vault_uri=vault_config.get("vault_uri"),
        stored_secret_names=stored,
        pending_secret_names=list(pending_secret_names or []),
        source_creds_from_settings=bool(source_system == "sap_s4" and settings.has_sap_api_credentials),
        storage=phase_data.get("storage_config", {}) or {},
        pipeline_tables=phase_data.get("pipeline_tables", []) or [],
        sap_metadata_csv=phase_data.get("sap_metadata_csv", {}) or {},
        sap_odata_connected=bool((phase_data.get("sap_odata_request") or {}).get("secret_name")),
        databricks=phase_data.get("databricks_config", {}) or {},
        databricks_pat_available="databricks-pat" in stored
        or bool(settings.databricks_token and "<" not in (settings.databricks_token or "")),
        metadata_loaded=bool(phase_data.get("metadata_loaded")),
        pipeline_configured=bool(phase_data.get("pipeline_configured")),
        adf=phase_data.get("adf_config", {}) or {},
    )


# ---------------------------------------------------------------------------
# Phase / next step / suggestions
# ---------------------------------------------------------------------------

def derive_phase(s: MigrationSnapshot) -> MigrationPhase:
    if s.adf_ready:
        return MigrationPhase.COMPLETED
    if s.pipeline_configured:
        return MigrationPhase.PIPELINE_CONFIGURED
    if s.metadata_loaded:
        return MigrationPhase.METADATA_LOADED
    if s.notebooks_ready:
        return MigrationPhase.NOTEBOOKS_UPLOADED
    if s.databricks_ready:
        return MigrationPhase.DATABRICKS_PROVISIONED
    if s.metadata_ready or s.sap_metadata_csv:
        return MigrationPhase.METADATA_EXTRACTED
    if s.storage_ready:
        return MigrationPhase.STORAGE_PROVISIONED
    if s.vault_ready:
        return MigrationPhase.VAULT_SETUP
    if s.cloud_creds_ready and s.azure_authenticated:
        return MigrationPhase.AZURE_AUTHENTICATED
    if s.cloud_target_set:
        return MigrationPhase.CLOUD_SELECTED
    if s.source_system:
        return MigrationPhase.SOURCE_CONFIGURED
    return MigrationPhase.INIT


def completed_phases_for(session: dict[str, Any]) -> list[MigrationPhase]:
    """Resolve setup milestones from saved facts, even when a chat turn skipped a phase."""
    data = session.get("phase_data") or {}
    source_selected = bool(data.get("source_system") or session.get("source_system"))
    vault_config = data.get("vault_config") or {}
    confirmed = {
        MigrationPhase.INIT: source_selected,
        MigrationPhase.SOURCE_CONFIGURED: source_selected,
        MigrationPhase.CLOUD_SELECTED: bool(session.get("cloud_provider") and data.get("cloud_region")),
        MigrationPhase.AZURE_AUTHENTICATED: bool(vault_config.get("azure_authenticated"))
        and len(saved_azure_fields(vault_config)) == len(AZURE_CREDENTIAL_FIELDS),
    }
    recorded = set(session.get("completed_phases") or [])
    return [
        phase for phase in MigrationPhase
        if phase != session.get("migration_phase") and confirmed.get(phase, phase in recorded)
    ]


def vault_setup_prompt(s: MigrationSnapshot) -> str:
    if s.resource_group_set:
        return f"For resource group **{s.resource_group}**, would you like to create a Key Vault or use an existing one?"
    return f"Which Azure resource group should we use? Choose **Use {s.resource_group}** or **Use a different resource group**."


def azure_credentials_prompt(fields: list[str]) -> str:
    labels = {"tenant_id": "tenant GUID", "client_id": "application GUID", "client_secret": "secret value", "subscription_id": "subscription GUID"}
    template = "\n".join(f"{field}: <{labels[field]}>" for field in fields)
    return f"Enter the Azure service principal details for this migration, one per line.\n\n```text\n{template}\n```"


def azure_sign_in_prompt(s: MigrationSnapshot) -> str | None:
    if s.vault_ready and s.azure_creds_missing == ["client_secret"]:
        return "Reconnect Azure with the client secret for this migration to continue."
    if s.azure_creds_missing:
        return azure_credentials_prompt(s.azure_creds_missing)
    if not s.azure_authenticated:
        return "Choose **Verify Azure credentials** to connect this chat to the selected subscription."
    return None


def next_step(s: MigrationSnapshot) -> str:
    if not s.source_system:
        return "Ask which source system they want to migrate from, then call select_source_system."
    if not s.cloud_provider:
        return "Ask which target cloud they want (Azure, AWS or GCP)."
    if not s.cloud_region:
        return f"Ask which {s.cloud_provider.upper()} region they want, then call set_cloud_target."
    if s.cloud_provider != "azure":
        return (
            f"Explain that automated provisioning is currently available for Azure only; "
            f"{s.cloud_provider.upper()} support is coming. Offer to switch to Azure."
        )
    if prompt := azure_sign_in_prompt(s):
        return prompt
    if not s.vault_ready:
        return vault_setup_prompt(s)
    if not s.storage_ready:
        reuse = s.storage_reuse
        if reuse is None:
            return STORAGE_CHOICE_PROMPT
        if reuse.get("missing_containers"):
            return "Review the missing containers for the existing storage account. Call create_missing_storage_containers only if requested."
        return "Ask for the existing storage account name, then call use_existing_storage with that name."
    if s.source_system == "sap_s4" and not s.metadata_ready:
        return f"Offer **{SAP_METADATA_ACTION}**. Use the SAP OData connection form and ask for the entity name."
    if s.source_creds_missing:
        return (
            f"Collect {s.source_display or 'source'} connection details. Still missing: "
            + ", ".join(s.source_creds_missing)
            + ". The user should paste them as `key: value` pairs."
        )
    if not s.metadata_ready:
        return "Call extract_source_metadata."
    if not s.databricks_ready:
        return "Call provision_databricks."
    if not s.notebooks_ready:
        if not s.databricks_pat_available:
            return "Ask the user for a Databricks personal access token (starts with `dapi`), with steps to create one."
        return "Call upload_notebooks."
    if not s.metadata_loaded:
        return (
            "Ask the user to run /migrations/generic/01_load_metadata in Databricks; "
            "once they confirm, call confirm_manual_step('metadata_loaded')."
        )
    if not s.pipeline_configured:
        return "Ask whether to include all extracted tables or a subset, then call configure_pipeline_tables."
    if not s.adf_ready:
        return "Call provision_adf."
    return "Setup is complete. Summarise what was created and how to trigger a run."


def suggestions_for(s: MigrationSnapshot, source_names: list[str], approval_pending: bool) -> list[str]:
    if approval_pending:
        return []
    if not s.source_system:
        return source_names
    if not s.cloud_provider:
        return ["Azure", "AWS", "GCP"]
    if not s.cloud_region:
        return _POPULAR_REGIONS.get(s.cloud_provider, [])
    if s.cloud_provider != "azure":
        return ["Switch to Azure"]
    if s.azure_creds_missing:
        return ["I have my credentials", "Service principal guide"]
    if not s.azure_authenticated:
        return ["Verify Azure credentials", "Service principal guide"]
    if not s.vault_ready:
        if s.resource_group_set:
            return ["Create a new Key Vault", "Use an existing Key Vault", "List Key Vaults"]
        return [f"Use {s.resource_group}", "Use a different resource group", "List Key Vaults"]
    if not s.storage_ready:
        if s.storage_reuse is not None:
            if s.storage_reuse.get("missing_containers"):
                return ["Create missing containers", "Use existing storage", "Create storage"]
            return []
        return ["Create storage", "Use existing storage", "What will be created?"]
    if s.source_system == "sap_s4" and not s.metadata_ready:
        return [SAP_METADATA_ACTION, SAP_ODATA_CHANGE_ACTION] if s.sap_odata_connected else [SAP_METADATA_ACTION]
    if s.source_creds_missing:
        return ["Which credentials do you need?"]
    if not s.metadata_ready:
        return ["Extract metadata", "Which tables will be scanned?"]
    if not s.databricks_ready:
        return ["Provision Databricks", "What cluster size?"]
    if not s.notebooks_ready:
        return ["Upload notebooks"] if s.databricks_pat_available else ["Show PAT setup steps"]
    if not s.metadata_loaded:
        return ["I've run the metadata notebook", "What does it do?"]
    if not s.pipeline_configured:
        return ["Include all tables", "Let me pick tables"]
    if not s.adf_ready:
        return ["Create Data Factory", "What does ADF do here?"]
    return ["Show summary", "Explain how to trigger a run"]


def render_status(s: MigrationSnapshot) -> str:
    def yes_no(flag: bool, yes: str, no: str = "not yet") -> str:
        return yes if flag else no

    if s.azure_creds_missing:
        azure_line = (
            f"collected: {', '.join(s.azure_creds_collected) or 'none'}; "
            f"missing: {', '.join(s.azure_creds_missing)}"
        )
    else:
        azure_line = "all four values collected"
    if s.azure_authenticated:
        azure_line += " (verified)"

    if s.source_creds_from_settings:
        source_creds_line = "available from server configuration"
    elif not s.source_required_keys:
        source_creds_line = "n/a"
    else:
        source_creds_line = (
            f"stored: {', '.join(n for n in s.stored_secret_names if n.startswith('source-')) or 'none'}; "
            f"missing: {', '.join(s.source_creds_missing) or 'none'}"
        )
    if s.pending_secret_names:
        source_creds_line += f"; held until vault exists: {', '.join(s.pending_secret_names)}"

    region_display = ""
    if s.cloud_provider and s.cloud_region:
        region_display = REGIONS_BY_PROVIDER.get(s.cloud_provider, {}).get(s.cloud_region, "")
        region_display = f" ({region_display})" if region_display else ""

    tables = [str(t.get("table_name")) for t in s.pipeline_tables]
    included = [str(t.get("table_name")) for t in s.pipeline_tables if t.get("load_flag", True)]
    source_line = f"{s.source_display} ({s.source_system})" if s.source_system else "not selected"
    storage_line = "{} with containers {}".format(
        s.storage.get("storage_account"), ", ".join(s.storage.get("containers", []))
    )
    metadata_line = "{} table(s): {}".format(len(tables), ", ".join(tables))
    pipeline_line = "{} included: {}".format(len(included), ", ".join(included))
    pat_line = "available" if s.databricks_pat_available else "missing"

    lines = [
        f"- Source system: {source_line}",
        f"- Target cloud: {s.cloud_provider or 'not selected'}",
        f"- Region: {(s.cloud_region or 'not selected') + region_display}",
        f"- Resource group: {s.resource_group}" + ("" if s.resource_group_set else " (default, awaiting selection)"),
        f"- Azure credentials: {azure_line}" if s.cloud_provider in (None, "azure") else "",
        f"- Secrets vault: {yes_no(s.vault_ready, f'{s.vault_name} ({s.vault_uri})')}",
        f"- Source credentials: {source_creds_line}",
        f"- Storage: {yes_no(s.storage_ready, storage_line)}",
        f"- Metadata: {yes_no(s.metadata_ready, metadata_line)}",
        f"- Databricks: {yes_no(s.databricks_ready, str(s.databricks.get('workspace_url')))}; PAT {pat_line}",
        f"- Notebooks uploaded: {yes_no(s.notebooks_ready, str(s.databricks.get('notebooks_uploaded_count')))}",
        f"- Metadata notebook run: {yes_no(s.metadata_loaded, 'confirmed by user')}",
        f"- Pipeline tables: {yes_no(s.pipeline_configured, pipeline_line)}",
        f"- Data Factory: {yes_no(s.adf_ready, str(s.adf.get('factory_name')))}",
    ]
    return "\n".join(line for line in lines if line)
