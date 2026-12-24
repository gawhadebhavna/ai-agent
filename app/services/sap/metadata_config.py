from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from app.services.sap.odata import SapMetadataError

EDM = {"edm": "http://schemas.microsoft.com/ado/2008/09/edm"}
SAP = "{http://www.sap.com/Protocols/SAPData}"
CSV_CONTAINER = "landing"
CSV_PATH = "config/sap_metadata_config/sap_metadata_config.csv"
COLUMNS = (
    "tabname", "fieldname", "key", "datatype", "fieldtext", "checktable", "bronze_tabname",
    "bronze_fieldname", "bronze_datatype", "bronze_key", "silver_tabname", "silver_fieldname",
    "silver_datatype", "silver_key", "rec_created_on", "rec_changed_on",
)
SILVER_TYPES = {
    "Edm.Boolean": "Boolean", "Edm.Byte": "Short", "Edm.DateTime": "Timestamp",
    "Edm.DateTimeOffset": "Timestamp", "Edm.Double": "Double", "Edm.Int16": "Short",
    "Edm.Int32": "Integer", "Edm.Int64": "Long", "Edm.SByte": "Byte", "Edm.Single": "Float",
}
SILVER_TABLE_NAMES = {"A_SalesOrder": "sales_order_header"}


class _MetadataTreeBuilder(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise SapMetadataError("SAP metadata must be XML without a document type declaration.")


def snake_case(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def silver_datatype(prop: ET.Element) -> str:
    datatype = prop.attrib["Type"]
    if datatype == "Edm.DateTime" and prop.get(SAP + "display-format") == "Date":
        return "Date"
    if datatype == "Edm.Decimal":
        precision, scale = prop.get("Precision", ""), prop.get("Scale", "0")
        if precision.isdecimal() and scale.isdecimal():
            return f"Decimal({precision},{scale})"
    return SILVER_TYPES.get(datatype, "String")


class ODataMetadata:
    def __init__(self, xml: bytes) -> None:
        try:
            root = ET.fromstring(xml, parser=ET.XMLParser(target=_MetadataTreeBuilder()))
            schemas = root.findall(".//edm:Schema", EDM)
            self._types: dict[str, ET.Element] = {}
            self.entities: dict[str, str] = {}
            for schema in schemas:
                for entity_type in schema.findall("edm:EntityType", EDM):
                    name = entity_type.attrib["Name"]
                    self._types[f"{schema.attrib['Namespace']}.{name}"] = entity_type
                    if alias := schema.get("Alias"):
                        self._types[f"{alias}.{name}"] = entity_type
                for entity_set in schema.findall("edm:EntityContainer/edm:EntitySet", EDM):
                    name = entity_set.attrib["Name"]
                    if name in self.entities:
                        raise SapMetadataError("SAP returned the same entity name in multiple containers.")
                    self.entities[name] = entity_set.attrib["EntityType"]
        except (ET.ParseError, KeyError) as exc:
            raise SapMetadataError("SAP returned an invalid OData V2 metadata document.") from exc
        if not self.entities:
            raise SapMetadataError("SAP returned no entity sets. Use the OData V2 service's `$metadata` URL.")

    def _fields(self, type_name: str) -> tuple[list[ET.Element], set[str]]:
        hierarchy, seen = [], set()
        while type_name:
            entity_type = self._types.get(type_name)
            if entity_type is None or type_name in seen:
                raise SapMetadataError("The selected entity has an incomplete or cyclic type definition.")
            seen.add(type_name)
            hierarchy.append(entity_type)
            type_name = entity_type.get("BaseType", "")
        fields, keys = [], set()
        for entity_type in reversed(hierarchy):
            fields.extend(entity_type.findall("edm:Property", EDM))
            keys.update(ref.get("Name") for ref in entity_type.findall("edm:Key/edm:PropertyRef", EDM))
        return fields, keys

    def rows(self, entity: str | None = None) -> list[dict[str, str]]:
        if entity and entity not in self.entities:
            raise SapMetadataError(f"Entity `{entity}` was not found in this SAP service's metadata.")
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f UTC")
        rows = []
        for name in [entity] if entity else self.entities:
            fields, keys = self._fields(self.entities[name])
            names = {prop.get("Name") for prop in fields}
            if (not names or None in names or len(names) != len(fields) or not keys.issubset(names)
                    or any(not prop.get("Type") for prop in fields)):
                raise SapMetadataError("The selected entity has missing or duplicate field definitions.")
            silver_table = SILVER_TABLE_NAMES.get(name) or snake_case(name)
            for prop in fields:
                field = prop.attrib["Name"]
                key = "X" if field in keys else ""
                rows.append({
                    "tabname": name, "fieldname": field, "key": key, "datatype": prop.attrib["Type"],
                    "fieldtext": prop.get(SAP + "label") or prop.get(SAP + "quickinfo") or field,
                    "checktable": "", "bronze_tabname": name, "bronze_fieldname": field,
                    "bronze_datatype": "String", "bronze_key": key, "silver_tabname": silver_table,
                    "silver_fieldname": snake_case(field), "silver_datatype": silver_datatype(prop),
                    "silver_key": key, "rec_created_on": timestamp, "rec_changed_on": timestamp,
                })
        return rows


def csv_bytes(rows: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def merge_entity(existing: bytes | None, rows: list[dict[str, str]]) -> bytes:
    if existing is None:
        return csv_bytes(rows)
    try:
        reader = csv.DictReader(io.StringIO(existing.decode("utf-8-sig"), newline=""), strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise SapMetadataError("The existing landing CSV has a different header. Preserve or migrate it before publishing this format.")
        previous = list(reader)
    except (UnicodeError, csv.Error) as exc:
        raise SapMetadataError("The existing landing CSV could not be read and was preserved.") from exc
    if any(None in row or None in row.values() or not row["tabname"] or not row["fieldname"] for row in previous):
        raise SapMetadataError("The existing landing CSV contains incomplete rows and was preserved.")
    if len({(row["tabname"], row["fieldname"]) for row in previous}) != len(previous):
        raise SapMetadataError("The existing landing CSV contains duplicate fields and was preserved.")

    entity = rows[0]["tabname"]
    old_fields = {row["fieldname"]: row for row in previous if row["tabname"] == entity}
    insertion = next((index for index, row in enumerate(previous) if row["tabname"] == entity), len(previous))
    updated = [row for row in previous if row["tabname"] != entity]
    current = []
    for row in rows:
        row = dict(row)
        if old := old_fields.get(row["fieldname"]):
            for key in ("checktable", "bronze_tabname", "bronze_fieldname", "silver_tabname", "silver_fieldname", "rec_created_on"):
                row[key] = old[key]
            if all(row[key] == old[key] for key in COLUMNS if key != "rec_changed_on"):
                row["rec_changed_on"] = old["rec_changed_on"]
        current.append(row)
    updated[insertion:insertion] = current
    return csv_bytes(updated)
