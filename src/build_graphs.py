"""Construct person-level directed and undirected graphs."""
from __future__ import annotations

import networkx as nx
import pandas as pd


def build_graphs(directed: pd.DataFrame, undirected: pd.DataFrame, metadata: pd.DataFrame, logger):
    attrs = metadata.set_index("node_id").to_dict("index")
    dg = nx.from_pandas_edgelist(directed, "source", "target", ["weight"], create_using=nx.DiGraph)
    ug = nx.from_pandas_edgelist(undirected, "source", "target", ["weight"], create_using=nx.Graph)
    dg.add_nodes_from(attrs)
    ug.add_nodes_from(attrs)
    nx.set_node_attributes(dg, attrs)
    nx.set_node_attributes(ug, attrs)
    logger.info("Graphs built: directed %s; undirected %s", dg, ug)
    return dg, ug

