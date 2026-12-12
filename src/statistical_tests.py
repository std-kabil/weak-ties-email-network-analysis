"""Hypothesis tests and threshold robustness analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, spearmanr

from .utils import odds_ratio_ci, save_csv


def _binary_test(frame: pd.DataFrame, outcome: str, definition: str) -> dict:
    weak = frame.loc[frame.analysis_group == "weak", outcome].astype(bool)
    strong = frame.loc[frame.analysis_group == "strong", outcome].astype(bool)
    a, b = int(weak.sum()), int((~weak).sum())
    c, d = int(strong.sum()), int((~strong).sum())
    table = np.array([[a, b], [c, d]])
    _, p_chi, _, expected = chi2_contingency(table, correction=False)
    _, p_fisher = fisher_exact(table)
    ratio, low, high = odds_ratio_ci(a, b, c, d)
    return {
        "definition": definition, "outcome": outcome, "weak_n": len(weak), "strong_n": len(strong),
        "weak_rate": weak.mean(), "strong_rate": strong.mean(), "rate_difference": weak.mean() - strong.mean(),
        "odds_ratio": ratio, "or_ci_low": low, "or_ci_high": high,
        "chi_square_p": p_chi, "fisher_p": p_fisher, "minimum_expected_count": expected.min(),
    }


def definitions(edges: pd.DataFrame):
    w = edges.weight
    q25, q75 = w.quantile([.25, .75])
    median = w.median()
    q33, q67 = w.quantile([1/3, 2/3])
    yield "quartile", np.where(w <= q25, "weak", np.where(w >= q75, "strong", "exclude"))
    yield "median", np.where(w <= median, "weak", "strong")
    yield "tertile_extremes", np.where(w <= q33, "weak", np.where(w >= q67, "strong", "exclude"))
    for low in (1, 2, 3):
        for high in (5, 10, 20):
            yield f"weak_le_{low}__strong_ge_{high}", np.where(w <= low, "weak", np.where(w >= high, "strong", "exclude"))


def run_statistics(edges: pd.DataFrame, logger):
    sensitivity_rows = []
    for name, groups in definitions(edges):
        temp = edges.copy()
        temp["analysis_group"] = groups
        temp = temp.loc[temp.analysis_group != "exclude"]
        for outcome in ("cross_department", "cross_community", "local_bridge"):
            sensitivity_rows.append(_binary_test(temp, outcome, name))
    sensitivity = pd.DataFrame(sensitivity_rows)
    save_csv(sensitivity, "threshold_sensitivity_summary.csv")
    main = sensitivity.loc[sensitivity.definition == "quartile"].copy()
    main.to_csv(save_csv(main, "weak_vs_strong_summary.csv"), index=False)
    save_csv(main.loc[main.outcome == "cross_department"], "department_bridge_summary.csv")
    save_csv(main.loc[main.outcome == "cross_community"], "community_bridge_summary.csv")

    weak = edges.loc[edges.tie_strength_group == "weak"]
    strong = edges.loc[edges.tie_strength_group == "strong"]
    tests = []
    for metric in ("common_neighbors", "jaccard_overlap", "neighborhood_overlap", "edge_betweenness"):
        stat, p = mannwhitneyu(weak[metric], strong[metric], alternative="two-sided")
        tests.append({"test": "Mann-Whitney U", "variables": f"{metric}: weak vs strong", "statistic": stat,
                      "p_value": p, "n_1": len(weak), "n_2": len(strong),
                      "effect_description": f"weak median={weak[metric].median():.6g}; strong median={strong[metric].median():.6g}"})
    for metric in ("common_neighbors", "jaccard_overlap", "neighborhood_overlap", "edge_betweenness"):
        rho, p = spearmanr(edges.weight, edges[metric])
        tests.append({"test": "Spearman correlation", "variables": f"weight vs {metric}", "statistic": rho,
                      "p_value": p, "n_1": len(edges), "n_2": np.nan,
                      "effect_description": "rank correlation; edge observations are not independent"})
    for row in main.itertuples():
        tests.append({"test": "Chi-square/Fisher boundary test", "variables": f"tie group vs {row.outcome}",
                      "statistic": row.odds_ratio, "p_value": row.fisher_p, "n_1": row.weak_n, "n_2": row.strong_n,
                      "effect_description": f"OR={row.odds_ratio:.3f} [{row.or_ci_low:.3f}, {row.or_ci_high:.3f}]; weak rate={row.weak_rate:.3f}; strong rate={row.strong_rate:.3f}"})
    statistical = pd.DataFrame(tests)
    save_csv(statistical, "statistical_tests.csv")
    logger.info("Statistical tests complete across %d operational definitions", sensitivity.definition.nunique())
    return statistical, sensitivity, main

