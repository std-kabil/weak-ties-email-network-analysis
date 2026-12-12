# Weak Ties in a University Email Network

This project examines whether less frequent email ties are more likely to cross
organizational boundaries. It uses the public [SNAP Email-Eu-core dataset](https://snap.stanford.edu/data/email-Eu-core.html),
with department labels from the same source, and treats email frequency as a
network measure rather than a measure of relationship strength.

![Under the quartile definition, weak ties crossed departments 75.4% of the time and detected communities 64.6% of the time. The corresponding strong-tie rates were 50.2% and 33.7%.](docs/images/weak-tie-boundaries.png)

## Main result

| Boundary | Weak ties | Strong ties | Difference |
| --- | ---: | ---: | ---: |
| Across departments | 75.4% | 50.2% | +25.2 percentage points |
| Across detected communities | 64.6% | 33.7% | +30.9 percentage points |

Weak ties are edges at or below the first quartile of email frequency; strong
ties are edges at or above the third quartile. Ties between those cutoffs are excluded from
these direct comparisons. The dataset-specific associations do not establish
causation or say whether any pair of people had a strong personal relationship.

The aggregate result tables are [`department_bridge_summary.csv`](outputs/tables/department_bridge_summary.csv),
[`community_bridge_summary.csv`](outputs/tables/community_bridge_summary.csv),
and [`threshold_sensitivity_summary.csv`](outputs/tables/threshold_sensitivity_summary.csv).
Other aggregate outputs include statistical tests, edge-removal summaries, and
graph-level metrics under `outputs/tables/`.

## Reproduce

Create the supplied Conda environment:

```bash
conda env create -f environment.yml
conda activate sna-weak-ties
python run_all.py
```

Or install `requirements.txt` into a compatible Python environment and run
`python run_all.py`. The pipeline downloads the SNAP files when needed, validates
and aligns the temporal and labeled graph inputs, and computes the aggregate
tables and figures. Stochastic routines use seed 42. Edge betweenness uses 300
sampled sources; path-based removal experiments use seeded samples. Weighted
Louvain uses resolution 1, with greedy modularity as a comparison.

The temporal and static SNAP files use different node numbers. Before joining
email events to department labels, the pipeline estimates a one-to-one graph
alignment and accepts it only if every distinct temporal edge maps to a static
edge. Node-level inputs, mappings, and intermediate calculations are local
reproduction data; downloaded data and row-level intermediates are excluded by
`.gitignore`. The curated figures in `docs/images/` and tables linked above are
aggregate results.

## Project files

- `run_all.py`: complete analysis entry point.
- `src/`: data validation, graph construction, metrics, statistical analysis,
  and figure generation.
- `outputs/tables/`: aggregate results produced by the pipeline.
- `docs/images/`: selected aggregate figures for this overview.
- `docs/references.bib`: source citations.

SNAP provides the dataset and its terms on the [Email-Eu-core dataset page](https://snap.stanford.edu/data/email-Eu-core.html).
