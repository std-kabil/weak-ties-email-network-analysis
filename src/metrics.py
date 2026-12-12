"""Node, graph, and edge structural metrics."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .utils import SEED, save_csv


def graph_and_node_metrics(dg: nx.DiGraph, ug: nx.Graph, metadata: pd.DataFrame, logger):
    node_bet = nx.betweenness_centrality(ug, k=min(300, len(ug)), seed=SEED)
    pagerank = nx.pagerank(dg, weight="weight")
    rows = []
    dept = metadata.set_index("node_id").department.to_dict()
    for n in sorted(ug):
        cross = sum(dept.get(v) != dept.get(n) for v in ug.neighbors(n))
        comm = ug.nodes[n].get("community")
        deg = ug.degree(n)
        comm_counts: dict[int, int] = {}
        for v in ug.neighbors(n):
            cid = ug.nodes[v].get("community")
            comm_counts[cid] = comm_counts.get(cid, 0) + 1
        participation = 1 - sum((count / deg) ** 2 for count in comm_counts.values()) if deg else 0
        rows.append({
            "node_id": n, "department": dept.get(n), "community": comm,
            "degree": deg, "weighted_degree": ug.degree(n, weight="weight"),
            "in_degree": dg.in_degree(n), "out_degree": dg.out_degree(n),
            "sent_volume": dg.out_degree(n, weight="weight"), "received_volume": dg.in_degree(n, weight="weight"),
            "betweenness": node_bet[n], "pagerank": pagerank[n],
            "cross_department_ties": cross, "participation_coefficient": participation,
        })
    nodes = pd.DataFrame(rows)
    top = nodes.sort_values(["betweenness", "cross_department_ties"], ascending=False).head(30)
    save_csv(top, "top_bridge_nodes.csv")
    lcc = max(nx.connected_components(ug), key=len)
    graph_summary = pd.DataFrame([
        ("nodes", ug.number_of_nodes()), ("undirected_weighted_edges", ug.number_of_edges()),
        ("directed_weighted_edges", dg.number_of_edges()), ("density_undirected", nx.density(ug)),
        ("connected_components", nx.number_connected_components(ug)), ("largest_component_nodes", len(lcc)),
        ("largest_component_fraction", len(lcc) / len(ug)), ("average_clustering_unweighted", nx.average_clustering(ug)),
        ("transitivity", nx.transitivity(ug)), ("total_email_volume_nonself", sum(d["weight"] for _, _, d in ug.edges(data=True))),
    ], columns=["metric", "value"])
    save_csv(graph_summary, "graph_summary_metrics.csv")
    logger.info("Computed node metrics with approximate betweenness (%d sources)", min(300, len(ug)))
    return nodes, graph_summary


def edge_metrics(graph: nx.Graph, edges: pd.DataFrame, metadata: pd.DataFrame, membership: dict, logger):
    dept = metadata.set_index("node_id").department.to_dict()
    logger.info("Computing approximate edge betweenness with 300 source nodes")
    ebc = nx.edge_betweenness_centrality(graph, k=min(300, len(graph)), normalized=True, weight=None, seed=SEED)
    degree = dict(graph.degree())
    strength = dict(graph.degree(weight="weight"))
    comm_sizes = pd.Series(membership).value_counts().to_dict()
    q25, q75 = edges.weight.quantile([0.25, 0.75])
    rows = []
    for row in edges.itertuples(index=False):
        u, v, weight = int(row.source), int(row.target), int(row.weight)
        nu, nv = set(graph[u]), set(graph[v])
        common = len(nu & nv)
        union = len(nu | nv)
        jaccard = common / union if union else 0.0
        denom = min(degree[u] - 1, degree[v] - 1)
        overlap = common / denom if denom > 0 else 0.0
        adamic = sum(1 / np.log(degree[w]) for w in nu & nv if degree[w] > 1)
        resource = sum(1 / degree[w] for w in nu & nv if degree[w] > 0)
        if weight <= q25:
            group = "weak"
        elif weight >= q75:
            group = "strong"
        else:
            group = "middle"
        key = (u, v) if (u, v) in ebc else (v, u)
        cu, cv = membership[u], membership[v]
        rows.append({
            "source": u, "target": v, "weight": weight, "log_weight": np.log1p(weight),
            "tie_strength_group": group, "source_department": dept[u], "target_department": dept[v],
            "same_department": dept[u] == dept[v], "cross_department": dept[u] != dept[v],
            "source_detected_community": cu, "target_detected_community": cv,
            "same_community": cu == cv, "cross_community": cu != cv,
            "edge_betweenness": ebc[key], "common_neighbors": common, "jaccard_overlap": jaccard,
            "neighborhood_overlap": overlap, "adamic_adar": adamic, "resource_allocation": resource,
            "local_bridge": common == 0, "source_degree": degree[u], "target_degree": degree[v],
            "source_weighted_degree": strength[u], "target_weighted_degree": strength[v],
            "source_community_size": comm_sizes[cu], "target_community_size": comm_sizes[cv],
        })
    result = pd.DataFrame(rows)
    save_csv(result, "edge_metrics.csv")
    top = result.sort_values("edge_betweenness", ascending=False).head(30)
    save_csv(top, "top_bridge_edges.csv")
    logger.info("Computed %d edge-metric rows; main cut points <=%.1f and >=%.1f", len(result), q25, q75)
    return result, {"q25": float(q25), "q75": float(q75), "betweenness_sources": min(300, len(graph))}

