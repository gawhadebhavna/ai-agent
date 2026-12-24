# Databricks notebook source
import json
import re

from pyspark.sql import functions as F

for widget in ("catalog", "schema", "source_system", "selected_tables"):
    dbutils.widgets.text(widget, "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
source_system = dbutils.widgets.get("source_system")
selected_tables = json.loads(dbutils.widgets.get("selected_tables"))
assert all(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", value) for value in (catalog, schema))
assert selected_tables, "Select at least one discovered table"

namespace = f"`{catalog}`.`{schema}`"
tables = (
    spark.table(f"{namespace}.tables")
    .where((F.col("source_system") == source_system) & F.col("table_name").isin(selected_tables))
    .select("source_system", "table_name")
)
assert tables.select("table_name").distinct().count() == len(set(selected_tables))
columns = (
    spark.table(f"{namespace}.columns").where(F.col("source_system") == source_system)
    .groupBy("table_name").agg(F.sort_array(F.collect_set("column_name")).alias("columns"))
)
(
    tables.join(columns, "table_name")
    .withColumn("include", F.lit(True))
    .withColumn("source_endpoint", F.concat(F.lit("tables/"), F.col("table_name"), F.lit("/data")))
    .write.format("delta").mode("overwrite").saveAsTable(f"{namespace}.pipeline_config")
)
