"""Generate a broad, reproducible figure set with publication-oriented defaults."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import networkx as nx
import numpy as np
import pandas as pd

from .utils import FIGURES, SEED

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 220, "font.size": 10, "axes.titlesize": 12,
                     "axes.labelsize": 10, "legend.fontsize": 8, "figure.constrained_layout.use": True})


class FigureFactory:
    def __init__(self):
        self.records: list[dict] = []

    def save(self, fig, name: str, description: str, relevance: str, recommended: bool = False):
        png = FIGURES / f"{name}.png"
        fig.savefig(png, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.records.append({"figure": png.name, "description": description, "theory_relevance": relevance,
                             "featured": recommended})


def _fig(title, xlabel="", ylabel="", size=(7.2, 4.8)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.2)
    return fig, ax


def _line_removal(factory, removal, metric, name, title, ylabel, recommended=False):
    fig, ax = _fig(title, "Edges removed (%)", ylabel)
    for strategy, group in removal.groupby("strategy"):
        ax.plot(group.proportion_removed * 100, group[metric], marker="o", label=strategy.replace("_", " "))
        if f"{metric}_sd" in group and group[f"{metric}_sd"].max() > 0:
            ax.fill_between(group.proportion_removed * 100, group[metric] - group[f"{metric}_sd"],
                            group[metric] + group[f"{metric}_sd"], alpha=.15)
    ax.legend()
    factory.save(fig, name, f"Equal-proportion removal trajectories for {metric}.",
                 "Tests whether weak ties contribute disproportionately to global connectivity.", recommended)


def _draw_network(factory, graph, pos, colors, name, title, description, recommended=False, edges=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title(title)
    nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=edges, width=.25, alpha=.08, edge_color="#455a64")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=8, node_color=colors, cmap="turbo", alpha=.85)
    ax.set_axis_off()
    factory.save(fig, name, description, "Descriptive structural context; dense drawings are interpreted cautiously.", recommended)


def generate_figures(events, dg, ug, edge, nodes, metadata, dept_meta, comm_meta, sensitivity, removal, spread, community_info, logger):
    f = FigureFactory()
    # Dataset overview (1-10)
    for col, name, title in (("degree", "01_degree_distribution", "Node degree distribution"),
                             ("weighted_degree", "02_weighted_degree_distribution", "Node weighted-degree distribution")):
        counts = nodes[col].value_counts().sort_index()
        fig, ax = _fig(title, col.replace("_", " "), "Number of nodes")
        ax.scatter(counts.index, counts.values, s=18, alpha=.75)
        ax.set_xscale("log"); ax.set_yscale("log")
        f.save(fig, name, f"Log-log empirical distribution of {col}.", "Shows heterogeneity in contact and communication activity.")
    fig, ax = _fig("Edge weight distribution", "Emails exchanged per tie", "Number of ties")
    ax.hist(edge.weight, bins=np.logspace(0, np.log10(edge.weight.max()+1), 35), color="#4472c4")
    ax.set_xscale("log"); ax.set_yscale("log")
    f.save(fig, "03_edge_weight_distribution", "Heavy-tailed email frequency across undirected ties.", "Establishes the empirical tie-strength proxy.", True)
    fig, ax = _fig("Log-transformed edge weight", "log(1 + emails)", "Number of ties")
    ax.hist(edge.log_weight, bins=35, color="#4472c4")
    f.save(fig, "04_log_edge_weight_distribution", "Distribution after log transformation.", "Shows usable continuous variation in tie strength.")
    dept_sizes = metadata.department.value_counts().sort_values(ascending=False)
    fig, ax = _fig("Department size distribution", "Department (ranked)", "Nodes", (9,4.8))
    ax.bar(range(len(dept_sizes)), dept_sizes.values, color="#70ad47")
    f.save(fig, "05_department_size_distribution", "Number of labeled nodes by department.", "Documents imbalance in observed group sizes.")
    daily = events.set_index("elapsed_datetime").resample("D").size()
    fig, ax = _fig("Daily email activity", "Relative date (arbitrary epoch)", "Email events", (9,4.5)); ax.plot(daily.index, daily.values, lw=.7)
    f.save(fig, "06_email_activity_daily", "Daily temporal volume, including all recorded events.", "Checks temporal concentration and data coverage.")
    monthly = events.set_index("elapsed_datetime").resample("MS").size()
    fig, ax = _fig("Monthly email volume", "Relative month (arbitrary epoch)", "Email events", (9,4.5)); ax.plot(monthly.index, monthly.values, marker="o")
    f.save(fig, "07_email_activity_monthly", "Monthly event volume.", "Shows medium-run temporal variation.")
    fig, ax = _fig("In-degree versus out-degree", "Out-degree", "In-degree"); ax.scatter(nodes.out_degree, nodes.in_degree, s=12, alpha=.45); ax.set_xscale("symlog"); ax.set_yscale("symlog")
    f.save(fig, "08_indegree_vs_outdegree", "Node contact diversity in sending and receiving directions.", "Describes directional role asymmetry.")
    fig, ax = _fig("Sent versus received email volume", "Sent emails", "Received emails"); ax.scatter(nodes.sent_volume, nodes.received_volume, s=12, alpha=.45); ax.set_xscale("symlog"); ax.set_yscale("symlog")
    f.save(fig, "09_sent_vs_received_volume", "Directional communication volume per node.", "Describes activity asymmetry.")
    dept_map = metadata.set_index("node_id").department
    temp = edge.assign(sd=edge.source.map(dept_map), td=edge.target.map(dept_map))
    mat = temp.pivot_table(index="sd", columns="td", values="weight", aggfunc="sum", fill_value=0)
    mat = mat.reindex(index=sorted(dept_map.unique()), columns=sorted(dept_map.unique()), fill_value=0)
    fig, ax = plt.subplots(figsize=(9,8)); im=ax.imshow(mat+1, norm=LogNorm(), cmap="magma"); ax.set_title("Department communication volume (log color scale)"); ax.set_xlabel("Target department"); ax.set_ylabel("Source department"); fig.colorbar(im, ax=ax, label="Emails + 1")
    f.save(fig, "10_department_communication_heatmap", "Aggregated undirected communication volume between departments.", "Reveals organizational concentration and cross-boundary channels.", True)

    # Network structure (11-20)
    pos = nx.spring_layout(ug, seed=SEED, k=.11, iterations=45, weight=None)
    _draw_network(f, ug, pos, [dept_map[n] for n in ug], "11_full_graph_by_department", "Email network colored by department", "Full topology with official department labels.")
    _draw_network(f, ug, pos, [ug.nodes[n]["community"] for n in ug], "12_full_graph_by_community", "Email network colored by detected community", "Full topology with weighted-Louvain memberships.")
    strongest_edges = [(r.source, r.target) for r in edge.nlargest(max(100, len(edge)//10), "weight").itertuples()]
    _draw_network(f, ug, pos, [dept_map[n] for n in ug], "13_strong_edge_backbone", "Strongest 10% tie backbone", "Backbone retaining only the highest-frequency decile.", edges=strongest_edges)
    bridge_edges = [(r.source, r.target) for r in edge.nlargest(max(100, len(edge)//50), "edge_betweenness").itertuples()]
    _draw_network(f, ug, pos, [dept_map[n] for n in ug], "14_bridge_edge_backbone", "Highest-betweenness 2% edge backbone", "Backbone emphasizing shortest-path bridge edges.", True, bridge_edges)
    strong_row = edge.sort_values(["weight", "common_neighbors"], ascending=False).iloc[0]
    strong_nodes = set([strong_row.source, strong_row.target]) | set(ug[strong_row.source]) | set(ug[strong_row.target])
    strong_ego = ug.subgraph(strong_nodes)
    _draw_network(f, strong_ego, nx.spring_layout(strong_ego, seed=SEED), [dept_map[n] for n in strong_ego], "15_strong_tie_local_cluster", "Case study: strong-tie local neighborhood", "Neighborhood around a high-frequency, highly embedded tie.")
    broker = int(nodes.nlargest(1, "betweenness").node_id.iloc[0]); broker_ego = nx.ego_graph(ug, broker, radius=1)
    _draw_network(f, broker_ego, nx.spring_layout(broker_ego, seed=SEED), [dept_map[n] for n in broker_ego], "16_weak_tie_broker_ego", "Case study: top-betweenness broker ego-network", "Immediate neighborhood of the highest-betweenness anonymized node.")
    for data, name, title in ((dept_meta, "17_department_meta_network", "Department meta-network"), (comm_meta, "18_community_meta_network", "Detected-community meta-network")):
        full_meta = nx.from_pandas_edgelist(data, "source_group", "target_group", ["communication_volume", "unique_person_ties"])
        mg = nx.maximum_spanning_tree(full_meta, weight="communication_volume")
        extra_n = 20 if name.startswith("17") else 12
        extras = sorted((e for e in full_meta.edges(data=True) if not mg.has_edge(e[0], e[1])),
                        key=lambda item: item[2]["communication_volume"], reverse=True)[:extra_n]
        mg.add_edges_from(extras)
        mpos = nx.kamada_kawai_layout(mg, weight=None)
        fig, ax=plt.subplots(figsize=(9,8))
        weights=np.array([d["communication_volume"] for *_,d in mg.edges(data=True)])
        widths=.4+3*np.log1p(weights)/np.log1p(weights.max())
        nx.draw_networkx(mg,mpos,ax=ax,node_size=[120+12*full_meta.degree(n) for n in mg],width=widths,
                         with_labels=True,font_size=7,node_color="#8dd3c7",edge_color="#6b7280",alpha=.8)
        ax.set_title(f"{title}\nmaximum-volume spanning backbone + {extra_n} strongest extra channels")
        ax.set_axis_off()
        f.save(fig,name,f"Maximum-volume spanning backbone plus {extra_n} strongest extra channels; log-scaled width represents communication volume.","Summarizes major inter-group channels while keeping every group connected and labels readable.", name.startswith("17"))
    lcc = ug.subgraph(max(nx.connected_components(ug), key=len)).copy()
    _draw_network(f, lcc, {n:pos[n] for n in lcc}, [dept_map[n] for n in lcc], "19_largest_connected_component", "Largest connected component", "Largest mutually reachable component of the undirected network.")
    cores = nx.core_number(ug)
    fig, ax = _fig("k-core distribution", "Core number", "Nodes"); ax.bar(*zip(*sorted(pd.Series(cores).value_counts().items())), color="#8064a2")
    f.save(fig, "20_kcore_distribution", "Node counts by coreness.", "Describes dense nested structural cohesion.")

    # Direct tests (21-37)
    main=edge[edge.tie_strength_group.isin(["weak","strong"])]
    for outcome,name,title in (("cross_department","21_cross_department_by_tie_group","Cross-department ties by strength group"),("cross_community","22_cross_community_by_tie_group","Cross-community ties by strength group")):
        rates=main.groupby("tie_strength_group")[outcome].mean().reindex(["weak","strong"])
        fig,ax=_fig(title,"Tie-strength group","Cross-boundary ties (%)"); ax.bar(rates.index,rates*100,color=["#ed7d31","#4472c4"]); ax.set_ylim(0,max(rates*100)*1.25); [ax.text(i,v+1,f"{v:.1f}%",ha="center") for i,v in enumerate(rates*100)]
        f.save(fig,name,f"Observed boundary-crossing percentage under the main quartile definition.","Direct test of the weak-tie bridge prediction.",True)
    bins=pd.qcut(edge.log_weight, q=min(10,edge.log_weight.nunique()), duplicates="drop")
    binned=edge.assign(bin=bins).groupby("bin",observed=True).agg(weight=("weight","median"),cross_department=("cross_department","mean"),cross_community=("cross_community","mean"))
    for outcome,name,title in (("cross_department","23_weight_vs_cross_department_probability","Tie strength and cross-department probability"),("cross_community","24_weight_vs_cross_community_probability","Tie strength and cross-community probability")):
        fig,ax=_fig(title,"Median emails per weight bin",f"{outcome.replace('_',' ')} (%)"); ax.plot(binned.weight,binned[outcome]*100,marker="o"); ax.set_xscale("log")
        f.save(fig,name,"Binned boundary-crossing rate across the full weight distribution.","Checks whether the main comparison reflects a broader gradient.",True)
    for y,name,title in (("edge_betweenness","25_weight_vs_edge_betweenness","Weight versus edge betweenness"),("common_neighbors","26_weight_vs_common_neighbors","Weight versus common neighbors"),("jaccard_overlap","27_weight_vs_jaccard","Weight versus Jaccard overlap")):
        fig,ax=_fig(title,"Emails exchanged",y.replace("_"," ")); hb=ax.hexbin(edge.weight,edge[y],gridsize=35,xscale="log",bins="log",mincnt=1,cmap="viridis"); fig.colorbar(hb,ax=ax,label="log10(edge count)")
        f.save(fig,name,f"Density-aware relationship between edge weight and {y}.","Tests the association between tie strength and structural position.",name in {"25_weight_vs_edge_betweenness","27_weight_vs_jaccard"})
    for y,name,title in (("common_neighbors","28_common_neighbors_by_tie_group","Common neighbors by tie group"),("jaccard_overlap","29_jaccard_by_tie_group","Jaccard overlap by tie group"),("edge_betweenness","30_edge_betweenness_by_tie_group","Edge betweenness by tie group")):
        fig,ax=_fig(title,"Tie-strength group",y.replace("_"," ")); vals=[main.loc[main.tie_strength_group==g,y].to_numpy() for g in ("weak","strong")]; ax.boxplot(vals,tick_labels=["weak","strong"],showfliers=False); 
        if y=="edge_betweenness": ax.set_yscale("symlog",linthresh=1e-6)
        f.save(fig,name,f"Robust distribution summary for {y}; outliers hidden for readability.","Compares bridge importance or embeddedness under the main definition.",name!="28_common_neighbors_by_tie_group")
    top_bridge_count=max(100,len(edge)//50)
    top_bridges=edge.nlargest(top_bridge_count,"edge_betweenness")
    bridge_mix=top_bridges.tie_strength_group.value_counts().reindex(["weak","middle","strong"],fill_value=0)
    bridge_share=bridge_mix/bridge_mix.sum()*100
    fig,ax=_fig("Tie-strength mix among high-betweenness ties","Tie-strength group","Share of top bridge ties (%)")
    ax.bar(bridge_share.index,bridge_share.values,color=["#ed7d31","#a5a5a5","#4472c4"])
    for i,v in enumerate(bridge_share.values): ax.text(i,v+1,f"{v:.1f}%",ha="center")
    ax.set_ylim(0,max(bridge_share.values)*1.2)
    f.save(fig,"31_bridge_tie_strength_mix","Aggregate tie-strength shares among the highest approximate edge-betweenness ties; endpoints are omitted.","Compares bridge importance without exposing node or edge identifiers.",True)
    cs=metadata.community.value_counts().sort_values(ascending=False)
    fig,ax=_fig("Detected community sizes","Community rank","Nodes"); ax.bar(range(len(cs)),cs.values,color="#8064a2")
    f.save(fig,"33_community_size_distribution","Sizes of weighted-Louvain communities.","Documents detected group heterogeneity.")
    contingency=pd.crosstab(metadata.department,metadata.community)
    fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(contingency,aspect="auto",cmap="Blues"); ax.set_title(f"Department vs detected community (AMI={community_info['ami']:.2f})"); ax.set_xlabel("Detected community"); ax.set_ylabel("Department"); fig.colorbar(im,ax=ax,label="Nodes")
    f.save(fig,"34_department_community_heatmap","Cross-tabulation of official and algorithmic group labels.","Tests whether detected structural groups align with departments.",True)
    greedy=list(nx.community.greedy_modularity_communities(ug,weight="weight")); mod2=nx.community.modularity(ug,greedy,weight="weight")
    fig,ax=_fig("Community algorithm modularity comparison","Algorithm","Weighted modularity"); ax.bar(["Louvain","Greedy modularity"],[community_info["modularity"],mod2],color=["#4472c4","#a5a5a5"])
    f.save(fig,"35_modularity_algorithm_comparison","Weighted modularity for two community heuristics.","Shows algorithm sensitivity in a compact check.")
    for flag,name,title in (("cross_community","36_cross_community_weight_distribution","Cross-community edge weights"),("cross_department","37_cross_department_weight_distribution","Cross-department edge weights")):
        fig,ax=_fig(title,"Emails exchanged","Density"); data=edge.loc[edge[flag],"weight"]; ax.hist(data,bins=np.logspace(0,np.log10(data.max()+1),30),density=True,color="#ed7d31"); ax.set_xscale("log"); ax.set_yscale("log")
        f.save(fig,name,f"Weight distribution restricted to {flag.replace('_',' ')} ties.","Describes the strength composition of observed bridges.")

    # Removal, sensitivity, spread (38-50)
    _line_removal(f,removal,"lcc_fraction","38_removal_lcc_fraction","Largest component under edge removal","Largest-component fraction",True)
    _line_removal(f,removal,"components","39_removal_components","Connected components under edge removal","Components")
    _line_removal(f,removal,"average_path_length_approx","40_removal_path_length","Path length under edge removal","Approx. average path length")
    _line_removal(f,removal,"global_efficiency_approx","41_removal_efficiency","Global efficiency under edge removal","Approx. global efficiency",True)
    _line_removal(f,removal,"diameter_approx","42_removal_diameter","Diameter under edge removal","Approx. diameter")
    sens=sensitivity[sensitivity.outcome.isin(["cross_department","cross_community"])]
    for outcome,name,title in (("cross_department","43_sensitivity_cross_department","Cross-department result across definitions"),("cross_community","44_sensitivity_cross_community","Cross-community result across definitions")):
        ss=sens[sens.outcome==outcome]
        fig,ax=_fig(title,"Operational definition", "Cross-boundary ties (%)",(10,5)); x=np.arange(len(ss)); ax.plot(x,ss.weak_rate*100,"o-",label="weak"); ax.plot(x,ss.strong_rate*100,"o-",label="strong"); ax.set_xticks(x,ss.definition,rotation=70,ha="right"); ax.legend()
        f.save(fig,name,"Weak and strong boundary rates for quartile, median, tertile, and fixed thresholds.","Direct robustness check for threshold dependence.",True)
    ss=sens[sens.outcome=="cross_department"]
    fig,ax=_fig("Cross-department odds ratios across definitions","Operational definition","Weak/strong odds ratio",(10,5)); x=np.arange(len(ss)); ax.errorbar(x,ss.odds_ratio,yerr=[ss.odds_ratio-ss.or_ci_low,ss.or_ci_high-ss.odds_ratio],fmt="o"); ax.axhline(1,color="black",ls="--"); ax.set_xticks(x,ss.definition,rotation=70,ha="right")
    f.save(fig,"45_threshold_odds_ratios","Odds ratios and Wald 95% confidence intervals across definitions.","Tests effect-direction and uncertainty robustness.",True)
    fig,ax=_fig("Sensitivity-test p-values","Operational definition","Fisher exact p-value",(10,5)); ax.scatter(np.arange(len(ss)),ss.fisher_p); ax.axhline(.05,color="red",ls="--"); ax.set_yscale("log"); ax.set_xticks(np.arange(len(ss)),ss.definition,rotation=70,ha="right")
    f.save(fig,"46_threshold_pvalues","Fisher exact p-values with 0.05 reference line.","Displays inferential sensitivity but is not treated as evidence magnitude.")
    curves=spread.groupby(["condition","step"],as_index=False).fraction_reached.mean()
    fig,ax=_fig("Idealized spread curves by graph condition","BFS step","Mean fraction reached");
    for condition,g in curves.groupby("condition"): ax.plot(g.step,g.fraction_reached,label=condition.replace("_"," "))
    ax.legend()
    f.save(fig,"47_spread_curves","Deterministic shortest-hop reach averaged across seed strategies and seeds.","Exploratory structural diffusion comparison; not a behavioral contagion model.",True)
    finals=spread.groupby(["condition","seed_strategy"],as_index=False).final_reach.mean()
    pivot=finals.pivot(index="condition",columns="seed_strategy",values="final_reach")
    fig,ax=_fig("Final structural reach","Graph condition","Reachable node fraction",(9,5)); pivot.plot.bar(ax=ax); ax.legend(title="Seed strategy"); ax.tick_params(axis="x",rotation=20)
    f.save(fig,"48_final_spread_reach","Reachable fraction after convergence by condition and seed strategy.","Explores whether removed ties isolate portions of the graph.")
    seedavg=spread.groupby(["seed_strategy","step"],as_index=False).fraction_reached.mean()
    fig,ax=_fig("Spread by seed strategy","BFS step","Mean fraction reached");
    for strategy,g in seedavg.groupby("seed_strategy"): ax.plot(g.step,g.fraction_reached,label=strategy.replace("_"," "))
    ax.legend(); f.save(fig,"49_seed_strategy_comparison","Average idealized reach curves by seed selection.","Shows the role of brokers and hubs in rapid structural reach.")
    delay=spread.loc[spread.fraction_reached>=.5].groupby(["condition","seed_strategy","seed"],as_index=False).step.min().groupby("condition").step.mean()
    fig,ax=_fig("Mean steps to reach 50% of nodes","Graph condition","BFS steps",(9,4.5)); ax.bar(delay.index,delay.values,color="#70ad47"); ax.tick_params(axis="x",rotation=20)
    f.save(fig,"50_spread_delay_to_half","Mean first step reaching half the network when attainable.","Exploratory test of reach delay after tie removal.")

    inventory=pd.DataFrame(f.records)
    logger.info("Generated %d figures in %s",len(inventory),FIGURES)
    return inventory
