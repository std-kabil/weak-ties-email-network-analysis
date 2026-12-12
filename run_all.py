#!/usr/bin/env python
"""Run the weak-ties analysis on the public SNAP Email-Eu-core data.

Usage (from the repository root): ``python run_all.py``

The pipeline downloads the SNAP files, validates and aligns them, builds the
weighted graphs, computes tie-strength / boundary / embeddedness metrics and
statistical tests, runs edge-removal and spread experiments, and writes
aggregate tables to ``outputs/tables`` and figures to ``outputs/figures``.
"""
from __future__ import annotations

import sys
import time

from src.build_graphs import build_graphs
from src.community_analysis import build_meta_edges, detect_communities
from src.download_data import download_all
from src.edge_removal_experiments import run_removals
from src.metrics import edge_metrics, graph_and_node_metrics
from src.preprocess import preprocess
from src.spread_simulation import run_spread
from src.statistical_tests import run_statistics
from src.utils import FIGURES, TABLES, ensure_dirs, set_seed, setup_logging
from src.validate_data import validate
from src.visualization import generate_figures
from src.weak_tie_analysis import summarize


def main() -> int:
    started = time.time()
    ensure_dirs()
    set_seed()
    logger = setup_logging()
    logger.info("Starting weak-ties pipeline with Python %s", sys.version.split()[0])

    download_all(logger)
    static, temporal, labels, dataset_summary = validate(logger)
    events, directed, undirected, metadata = preprocess(static, temporal, labels, logger)
    dg, ug = build_graphs(directed, undirected, metadata, logger)
    communities, membership, metadata, community_info = detect_communities(ug, metadata, logger)
    dept_meta, comm_meta = build_meta_edges(undirected, metadata, membership)
    nodes, graph_summary = graph_and_node_metrics(dg, ug, metadata, logger)
    edges, config = edge_metrics(ug, undirected, metadata, membership, logger)
    group_summary, department_summary = summarize(edges, metadata)
    statistical, sensitivity, main_summary = run_statistics(edges, logger)
    removal = run_removals(ug, edges, logger)
    spread = run_spread(ug, edges, nodes, logger)
    inventory = generate_figures(events, dg, ug, edges, nodes, metadata, dept_meta, comm_meta,
                                 sensitivity, removal, spread, community_info, logger)

    weak_n = int((edges.tie_strength_group == "weak").sum())
    strong_n = int((edges.tie_strength_group == "strong").sum())
    print(f"""
Pipeline complete in {time.time() - started:.1f} s

Dataset: {ug.number_of_nodes():,} nodes, {ug.number_of_edges():,} weighted undirected ties,
         {len(events):,} temporal email events, {metadata.department.nunique():,} departments
Main tie definition: weak (weight <= {config['q25']:.0f}) n={weak_n:,}; strong (weight >= {config['q75']:.0f}) n={strong_n:,}

Outputs:
- Tables ({len(list(TABLES.glob('*.csv')))}): {TABLES}
- Figures ({len(inventory)}): {FIGURES}

Key results: department_bridge_summary.csv, community_bridge_summary.csv,
statistical_tests.csv, threshold_sensitivity_summary.csv, edge_removal_results.csv.
Results are associative and specific to this dataset; they are not causal evidence.
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
