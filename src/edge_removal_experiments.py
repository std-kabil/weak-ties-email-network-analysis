"""Seeded edge-removal experiments with scalable path approximations."""
from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pandas as pd

from .utils import SEED, save_csv


def _path_metrics(graph: nx.Graph, rng: random.Random) -> dict:
    if not graph.number_of_edges():
        return {"components": graph.number_of_nodes(), "lcc_nodes": 1, "lcc_fraction": 1 / len(graph),
                "average_path_length_approx": np.nan, "global_efficiency_approx": 0, "diameter_approx": 0}
    components = list(nx.connected_components(graph))
    largest = max(components, key=len)
    lcc = graph.subgraph(largest)
    sources = rng.sample(list(lcc), min(60, len(lcc)))
    path_values, inverse_values = [], []
    for source in sources:
        lengths = nx.single_source_shortest_path_length(lcc, source)
        sampled_targets = rng.sample(list(lengths), min(80, len(lengths)))
        for target in sampled_targets:
            if target != source:
                distance = lengths[target]
                path_values.append(distance)
                inverse_values.append(1 / distance)
    diameter = nx.approximation.diameter(lcc, seed=SEED) if len(lcc) > 1 else 0
    return {"components": len(components), "lcc_nodes": len(largest), "lcc_fraction": len(largest) / len(graph),
            "average_path_length_approx": np.mean(path_values), "global_efficiency_approx": np.mean(inverse_values),
            "diameter_approx": diameter}


def run_removals(graph: nx.Graph, edge_metrics: pd.DataFrame, logger):
    all_edges = [tuple(x) for x in edge_metrics[["source", "target"]].to_numpy()]
    betweenness = [tuple(x) for x in edge_metrics.sort_values("edge_betweenness", ascending=False)[["source", "target"]].to_numpy()]
    proportions = np.linspace(0, .50, 11)
    rows = []
    for strategy, repeats in (("weakest_first", 5), ("strongest_first", 5),
                              ("highest_betweenness_first", 1), ("random", 8)):
        for rep in range(repeats):
            rng = random.Random(SEED + rep)
            if strategy in {"weakest_first", "strongest_first"}:
                ordered_frame = edge_metrics[["source", "target", "weight"]].copy()
                ordered_frame["tie_break"] = [rng.random() for _ in range(len(ordered_frame))]
                ordered_frame = ordered_frame.sort_values(
                    ["weight", "tie_break"], ascending=[strategy == "weakest_first", True])
                order = [tuple(x) for x in ordered_frame[["source", "target"]].to_numpy()]
            elif strategy == "highest_betweenness_first":
                order = betweenness.copy()
            else:
                order = all_edges.copy()
                rng.shuffle(order)
            for proportion in proportions:
                count = int(round(proportion * len(order)))
                altered = graph.copy()
                altered.remove_edges_from(order[:count])
                metrics = _path_metrics(altered, rng)
                rows.append({"strategy": strategy, "replicate": rep, "proportion_removed": proportion,
                             "edges_removed": count, **metrics})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["strategy", "proportion_removed", "edges_removed"], as_index=False).agg(
        components=("components", "mean"), components_sd=("components", "std"),
        lcc_nodes=("lcc_nodes", "mean"), lcc_fraction=("lcc_fraction", "mean"), lcc_fraction_sd=("lcc_fraction", "std"),
        average_path_length_approx=("average_path_length_approx", "mean"),
        average_path_length_approx_sd=("average_path_length_approx", "std"),
        global_efficiency_approx=("global_efficiency_approx", "mean"), diameter_approx=("diameter_approx", "mean"),
    ).fillna(0)
    save_csv(summary, "edge_removal_results.csv")
    logger.info("Completed edge-removal experiments (%d graph states)", len(raw))
    return summary
