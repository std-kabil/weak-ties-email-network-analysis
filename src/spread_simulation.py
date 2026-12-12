"""Simple idealized BFS diffusion comparisons after equal-sized edge removal."""
from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pandas as pd

from .utils import SEED, save_csv


def run_spread(graph: nx.Graph, edges: pd.DataFrame, nodes: pd.DataFrame, logger):
    remove_n = int(.25 * len(edges))
    rng = random.Random(SEED)
    random_order = list(zip(edges.source, edges.target))
    rng.shuffle(random_order)
    ordered = edges[["source", "target", "weight"]].copy()
    ordered["tie_break"] = [rng.random() for _ in range(len(ordered))]
    weakest = ordered.sort_values(["weight", "tie_break"]).head(remove_n)
    strongest = ordered.sort_values(["weight", "tie_break"], ascending=[False, True]).head(remove_n)
    conditions = {
        "full_graph": [],
        "without_weakest_25pct": list(zip(weakest.source, weakest.target)),
        "without_strongest_25pct": list(zip(strongest.source, strongest.target)),
        "without_random_25pct": random_order[:remove_n],
    }
    seeds = {
        "random_nodes": rng.sample(list(graph), 10),
        "high_degree": nodes.nlargest(10, "degree").node_id.tolist(),
        "high_betweenness": nodes.nlargest(10, "betweenness").node_id.tolist(),
    }
    rows = []
    for condition, removed in conditions.items():
        altered = graph.copy()
        altered.remove_edges_from(removed)
        for strategy, selected in seeds.items():
            for seed in selected:
                lengths = nx.single_source_shortest_path_length(altered, seed)
                distances = np.array(list(lengths.values()))
                max_step = int(distances.max()) if len(distances) else 0
                for step in range(max_step + 1):
                    rows.append({"condition": condition, "seed_strategy": strategy, "seed": seed, "step": step,
                                 "nodes_reached": int((distances <= step).sum()), "fraction_reached": (distances <= step).sum() / len(graph),
                                 "final_reach": len(distances) / len(graph), "edges_removed": len(removed)})
    result = pd.DataFrame(rows)
    save_csv(result, "information_spread_results.csv")
    logger.info("Completed idealized BFS spread comparison (%d observations)", len(result))
    return result
