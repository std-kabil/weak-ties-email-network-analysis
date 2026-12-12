"""Group and department summaries for weak-tie analyses."""
from __future__ import annotations

import pandas as pd

from .utils import save_csv


def summarize(edge_metrics: pd.DataFrame, metadata: pd.DataFrame):
    group = edge_metrics.groupby("tie_strength_group", observed=True).agg(
        ties=("weight", "size"), email_volume=("weight", "sum"), median_weight=("weight", "median"),
        cross_department_rate=("cross_department", "mean"), cross_community_rate=("cross_community", "mean"),
        local_bridge_rate=("local_bridge", "mean"), median_common_neighbors=("common_neighbors", "median"),
        median_jaccard=("jaccard_overlap", "median"), median_edge_betweenness=("edge_betweenness", "median"),
    ).reset_index()
    dept_sizes = metadata.groupby("department").size().rename("nodes")
    incident = pd.concat([
        edge_metrics[["source_department", "tie_strength_group", "cross_department"]].rename(columns={"source_department": "department"}),
        edge_metrics[["target_department", "tie_strength_group", "cross_department"]].rename(columns={"target_department": "department"}),
    ])
    dept = incident.groupby("department").agg(
        incident_tie_ends=("cross_department", "size"), cross_department_tie_ends=("cross_department", "sum")
    )
    weak_cross = incident.loc[(incident.tie_strength_group == "weak") & incident.cross_department].groupby("department").size()
    strong_cross = incident.loc[(incident.tie_strength_group == "strong") & incident.cross_department].groupby("department").size()
    dept = dept.join(dept_sizes).join(weak_cross.rename("weak_cross_tie_ends")).join(strong_cross.rename("strong_cross_tie_ends")).fillna(0).reset_index()
    dept["cross_tie_rate"] = dept.cross_department_tie_ends / dept.incident_tie_ends
    save_csv(dept, "department_summary.csv")
    return group, dept

