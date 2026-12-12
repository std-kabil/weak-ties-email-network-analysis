"""Community detection, agreement, and group-level meta-network tables."""
from __future__ import annotations

from collections import Counter

import networkx as nx
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

from .utils import OUT_PROCESSED, SEED, save_csv


def detect_communities(graph: nx.Graph, metadata: pd.DataFrame, logger):
    algorithm = "networkx_louvain_weighted"
    try:
        communities = nx.community.louvain_communities(graph, weight="weight", resolution=1, seed=SEED)
    except Exception as exc:
        logger.warning("Louvain unavailable (%s); using greedy modularity", exc)
        algorithm = "greedy_modularity_weighted"
        communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    communities = sorted(communities, key=lambda x: (-len(x), min(x)))
    membership = {node: cid for cid, members in enumerate(communities) for node in members}
    nx.set_node_attributes(graph, membership, "community")
    modularity = nx.community.modularity(graph, communities, weight="weight")
    meta = metadata.copy()
    meta["community"] = meta.node_id.map(membership)
    ami = adjusted_mutual_info_score(meta.department, meta.community)
    nmi = normalized_mutual_info_score(meta.department, meta.community)
    rows = []
    for cid, members in enumerate(communities):
        depts = Counter(meta.loc[meta.node_id.isin(members), "department"])
        dominant, dominant_n = depts.most_common(1)[0]
        rows.append({"community": cid, "size": len(members), "dominant_department": dominant,
                     "dominant_department_share": dominant_n / len(members)})
    community_summary = pd.DataFrame(rows)
    community_summary["algorithm"] = algorithm
    community_summary["weighted_modularity"] = modularity
    community_summary["department_ami"] = ami
    community_summary["department_nmi"] = nmi
    save_csv(community_summary, "community_summary.csv")
    meta.to_csv(OUT_PROCESSED / "node_metadata.csv", index=False)
    logger.info("Detected %d communities; modularity %.3f; department AMI %.3f", len(communities), modularity, ami)
    return communities, membership, meta, {"algorithm": algorithm, "modularity": modularity, "ami": ami, "nmi": nmi}


def build_meta_edges(edges: pd.DataFrame, metadata: pd.DataFrame, membership: dict[int, int]):
    dept = metadata.set_index("node_id").department.to_dict()
    frame = edges.copy()
    frame["source_department"] = frame.source.map(dept)
    frame["target_department"] = frame.target.map(dept)
    frame["source_community"] = frame.source.map(membership)
    frame["target_community"] = frame.target.map(membership)

    def aggregate(a: str, b: str, filename: str) -> pd.DataFrame:
        pairs = frame.loc[frame[a] != frame[b], [a, b, "weight"]].copy()
        ordered = pd.DataFrame(
            pairs[[a, b]].apply(lambda row: sorted((int(row.iloc[0]), int(row.iloc[1]))), axis=1).tolist(),
            columns=["source_group", "target_group"], index=pairs.index,
        )
        ordered["weight"] = pairs.weight
        result = ordered.groupby(["source_group", "target_group"]).agg(
            communication_volume=("weight", "sum"), unique_person_ties=("weight", "size")
        ).reset_index()
        result.to_csv(OUT_PROCESSED / filename, index=False)
        return result

    dept_edges = aggregate("source_department", "target_department", "department_meta_edges.csv")
    comm_edges = aggregate("source_community", "target_community", "community_meta_edges.csv")
    return dept_edges, comm_edges

