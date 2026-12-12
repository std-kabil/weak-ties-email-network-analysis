"""Load and validate raw SNAP files."""
from __future__ import annotations

import pandas as pd

from .utils import RAW, save_csv


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    static = pd.read_csv(RAW / "email-Eu-core.txt", sep=r"\s+", names=["source", "target"], dtype="int64")
    temporal = pd.read_csv(
        RAW / "email-Eu-core-temporal.txt", sep=r"\s+", names=["source", "target", "timestamp"], dtype="int64"
    )
    labels = pd.read_csv(
        RAW / "email-Eu-core-department-labels.txt", sep=r"\s+", names=["node", "department"], dtype="int64"
    )
    return static, temporal, labels


def validate(logger) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    static, temporal, labels = load_raw()
    # SNAP documents these timestamps as elapsed seconds starting at zero, not
    # calendar Unix times. The synthetic epoch is only a convenient plotting axis.
    temporal["elapsed_datetime"] = pd.to_datetime(temporal["timestamp"], unit="s", utc=True)
    temporal["day_index"] = temporal["timestamp"] / 86_400
    nodes_static = set(static.source) | set(static.target)
    nodes_temporal = set(temporal.source) | set(temporal.target)
    nodes_labels = set(labels.node)
    duplicate_events = int(temporal.duplicated(["source", "target", "timestamp"]).sum())
    summary = pd.DataFrame([
        ("static_edges_rows", len(static), "rows"),
        ("temporal_email_events", len(temporal), "rows"),
        ("department_label_rows", len(labels), "rows"),
        ("unique_static_nodes", len(nodes_static), "nodes"),
        ("unique_temporal_nodes", len(nodes_temporal), "nodes"),
        ("unique_labeled_nodes", len(nodes_labels), "nodes"),
        ("departments", labels.department.nunique(), "groups"),
        ("duplicate_temporal_events", duplicate_events, "rows"),
        ("temporal_missing_values", int(temporal.isna().sum().sum()), "cells"),
        ("static_missing_values", int(static.isna().sum().sum()), "cells"),
        ("label_missing_values", int(labels.isna().sum().sum()), "cells"),
        ("temporal_self_loops", int((temporal.source == temporal.target).sum()), "events"),
        ("static_self_loops", int((static.source == static.target).sum()), "edges"),
        ("numeric_id_values_shared_all_files", len(nodes_static & nodes_temporal & nodes_labels), "numeric_values"),
        ("temporal_numeric_ids_within_label_id_set", int(nodes_temporal <= nodes_labels), "boolean_not_identity"),
        ("timestamp_min_elapsed_seconds", int(temporal.timestamp.min()), "seconds"),
        ("timestamp_max_elapsed_seconds", int(temporal.timestamp.max()), "seconds"),
        ("temporal_span_days", (temporal.timestamp.max() - temporal.timestamp.min()) / 86_400, "days"),
        ("static_file_bytes", (RAW / "email-Eu-core.txt").stat().st_size, "bytes"),
        ("temporal_file_bytes", (RAW / "email-Eu-core-temporal.txt").stat().st_size, "bytes"),
        ("labels_file_bytes", (RAW / "email-Eu-core-department-labels.txt").stat().st_size, "bytes"),
    ], columns=["metric", "value", "unit"])
    save_csv(summary, "dataset_summary.csv")
    logger.info("Timestamps are elapsed seconds from an arbitrary zero (SNAP); no calendar dates are inferred.")
    logger.info("%d exact duplicate (source, target, timestamp) records retained as distinct events.", duplicate_events)
    logger.info("Validation complete: %d events, %d static edges", len(temporal), len(static))
    return static, temporal, labels, summary
