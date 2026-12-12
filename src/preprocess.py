"""Create analysis-ready event and weighted-edge tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.spatial.distance import cdist

from .utils import OUT_PROCESSED, SEED


def _node_features(graph: nx.DiGraph, nodes: list[int]) -> np.ndarray:
    undirected = graph.to_undirected()
    pagerank = nx.pagerank(graph)
    clustering = nx.clustering(undirected)
    triangles = nx.triangles(undirected)
    return np.array([[graph.in_degree(n), graph.out_degree(n), undirected.degree(n), pagerank[n] * 1000,
                      clustering[n] * 10, np.log1p(triangles[n])] for n in nodes], dtype=float)


def recover_temporal_static_mapping(static: pd.DataFrame, temporal: pd.DataFrame, logger) -> dict[int, int]:
    """Align relabeled temporal nodes to labeled static nodes.

    SNAP states that the temporal aggregate is the static graph's largest weak
    component but uses different IDs. We initialize a graph assignment with
    structural features and optimize directed edge agreement. The accepted map
    must place every temporal aggregate edge in the static graph.
    """
    temporal_topology = temporal.loc[temporal.source != temporal.target, ["source", "target"]].drop_duplicates()
    sg_all = nx.from_pandas_edgelist(static, "source", "target", create_using=nx.DiGraph)
    static_nodes = sorted(max(nx.weakly_connected_components(sg_all), key=len))
    sg = sg_all.subgraph(static_nodes).copy()
    tg = nx.from_pandas_edgelist(temporal_topology, "source", "target", create_using=nx.DiGraph)
    temporal_nodes = sorted(tg)
    if len(temporal_nodes) != len(static_nodes):
        raise ValueError("Temporal and static largest-component node counts differ; safe ID alignment is impossible")
    x, y = _node_features(tg, temporal_nodes), _node_features(sg, static_nodes)
    scale = np.std(np.vstack([x, y]), axis=0)
    scale[scale == 0] = 1
    cost = cdist(x / scale, y / scale, metric="sqeuclidean")
    row, col = linear_sum_assignment(cost)
    hard = np.zeros_like(cost)
    hard[row, col] = 1
    p0 = .9 * hard + .1 / len(hard)
    a = nx.to_numpy_array(tg, nodelist=temporal_nodes, dtype=float)
    b = nx.to_numpy_array(sg, nodelist=static_nodes, dtype=float)
    solution = quadratic_assignment(a, b, method="faq", options={
        "maximize": True, "P0": p0, "rng": np.random.default_rng(SEED), "maxiter": 100, "tol": 1e-6,
    })
    mapping = {temporal_nodes[i]: static_nodes[solution.col_ind[i]] for i in range(len(temporal_nodes))}
    static_edges = set(map(tuple, static[["source", "target"]].to_numpy()))
    matched = sum((mapping[u], mapping[v]) in static_edges for u, v in temporal_topology.itertuples(index=False))
    if matched != len(temporal_topology):
        raise ValueError(f"Node alignment failed strict edge validation: {matched}/{len(temporal_topology)} edges")
    pd.DataFrame({"temporal_node_id": list(mapping), "static_node_id": list(mapping.values())}).sort_values(
        "temporal_node_id").to_csv(OUT_PROCESSED / "temporal_to_static_node_mapping.csv", index=False)
    summary_path = OUT_PROCESSED.parent / "tables" / "dataset_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        alignment = pd.DataFrame([
            ("temporal_static_mapping_nodes", len(mapping), "nodes"),
            ("mapped_temporal_distinct_ties", matched, "directed_ties"),
            ("mapping_edge_match_rate", matched / len(temporal_topology), "fraction"),
            ("static_lcc_edges_not_in_temporal_aggregate", sg.number_of_edges() - matched, "directed_ties"),
        ], columns=["metric", "value", "unit"])
        pd.concat([summary.loc[~summary.metric.isin(alignment.metric)], alignment], ignore_index=True).to_csv(summary_path, index=False)
    logger.info("Recovered exact temporal-to-static node alignment: %d/%d directed ties validated", matched, len(temporal_topology))
    return mapping


def preprocess(static: pd.DataFrame, temporal: pd.DataFrame, labels: pd.DataFrame, logger):
    mapping = recover_temporal_static_mapping(static, temporal, logger)
    events = temporal.rename(columns={"source": "temporal_source", "target": "temporal_target"}).copy()
    events["source"] = events.temporal_source.map(mapping)
    events["target"] = events.temporal_target.map(mapping)
    events.to_csv(OUT_PROCESSED / "temporal_edges.csv", index=False)
    structural = events.loc[events.source != events.target, ["source", "target"]]
    directed = structural.value_counts().rename("weight").reset_index().sort_values(["source", "target"])
    directed.to_csv(OUT_PROCESSED / "directed_weighted_edges.csv", index=False)
    ends = np.sort(structural[["source", "target"]].to_numpy(), axis=1)
    undirected = pd.DataFrame(ends, columns=["source", "target"]).value_counts().rename("weight").reset_index()
    undirected = undirected.sort_values(["source", "target"]).reset_index(drop=True)
    undirected["log_weight"] = np.log1p(undirected.weight)
    undirected.to_csv(OUT_PROCESSED / "undirected_weighted_edges.csv", index=False)
    metadata = labels.rename(columns={"node": "node_id"}).sort_values("node_id")
    metadata.to_csv(OUT_PROCESSED / "node_metadata.csv", index=False)
    logger.info("Preprocessed %d directed and %d undirected weighted ties", len(directed), len(undirected))
    return events, directed, undirected, metadata
