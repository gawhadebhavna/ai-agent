from functools import lru_cache

from botocore.session import get_session


# Public Azure regions from https://learn.microsoft.com/azure/reliability/regions-list
# This catalog is independent of subscription and service availability.
_AZURE_REGION_NAMES = (
    "Australia Central", "Australia Central 2", "Australia East", "Australia Southeast",
    "Austria East", "Belgium Central", "Brazil South", "Brazil Southeast",
    "Canada Central", "Canada East", "Central India", "Central US", "Chile Central",
    "Denmark East", "East Asia", "East US", "East US 2", "France Central", "France South",
    "Germany North", "Germany West Central", "India South Central", "Indonesia Central",
    "Israel Central", "Italy North", "Japan East", "Japan West", "Korea Central",
    "Korea South", "Malaysia West", "Mexico Central", "New Zealand North",
    "North Central US", "North Europe", "Norway East", "Norway West", "Poland Central",
    "Qatar Central", "Saudi Arabia East", "South Africa North", "South Africa West",
    "South Central US", "South India", "Southeast Asia", "Southeast Asia 3", "Spain Central",
    "Sweden Central", "Sweden South", "Switzerland North", "Switzerland West",
    "Taiwan North", "UAE Central", "UAE North", "UK South", "UK West", "West Central US",
    "West Europe", "West India", "West US", "West US 2", "West US 3",
)

# Single-region locations from https://docs.cloud.google.com/storage/docs/locations
_GCP_REGIONS = """
africa-south1 asia-east1 asia-east2 asia-northeast1 asia-northeast2 asia-northeast3
asia-south1 asia-south2 asia-southeast1 asia-southeast2 asia-southeast3
australia-southeast1 australia-southeast2 europe-central2 europe-north1 europe-north2
europe-southwest1 europe-west1 europe-west2 europe-west3 europe-west4 europe-west6
europe-west8 europe-west9 europe-west10 europe-west12 me-central1 me-central2 me-west1
northamerica-northeast1 northamerica-northeast2 northamerica-south1
southamerica-east1 southamerica-west1 us-central1 us-east1 us-east4 us-east5
us-south1 us-west1 us-west2 us-west3 us-west4
""".split()


@lru_cache
def get_cloud_regions(provider: str) -> dict[str, str]:
    """Return canonical region codes and display names for the selected cloud."""
    if provider == "azure":
        return {name.lower().replace(" ", ""): name for name in _AZURE_REGION_NAMES}
    if provider == "aws":
        codes = get_session().get_available_regions("s3", partition_name="aws")
        return {code: code for code in codes}
    if provider == "gcp":
        return {code: code for code in _GCP_REGIONS}
    return {}
