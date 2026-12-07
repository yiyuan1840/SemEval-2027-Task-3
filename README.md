# SemEval2027: Task 3, Subtask 2

## Semantic Change Across Multiple Time Periods

*Group 25*

## Research questions

This project studies whether information about when a sentence was written
helps identify the intended sense of a word. It compares text-based models
with versions that also use year and period features.

1. **Does temporal information improve word-sense classification?** We compare
   paired text-only and temporal models using macro-F1 across the training
   lemmas.

The `kvinna` analysis is a focused case study; it does not estimate
generalization across unseen lemmas.

### Data

A Synthetic Dataset for Lexical Semantic Change Detection over Multiple Time Points

Saponara, D., Cassotti, P., & Tahmasebi, N. (2026). A Synthetic Dataset for Lexical Semantic Change Detection over Multiple Time Points [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21703081

Accompanying paper

Saponara, D., Tahmasebi, N., & Cassotti, P. Generating Synthetic Data for Lexical Semantic Change Detection Over Multiple Time Periods. Twelfth Italian Conference on Computational Linguistics (CLiC-it 2026).

## Reproducing the results

Run the commands below from the repository root. The project uses Python and
the package versions listed in `requirements.txt`. To create an isolated
environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The supplied data files under `data/` are the analysis inputs. The master
table and model outputs are also included; the commands below regenerate them
from the preceding inputs.

### Rebuild the master data and cross-validation results

```bash
python src/build_master_table.py
python pipeline.py
```

`pipeline.py` evaluates the text-only and temporal models with shared
within-lemma five-fold cross-validation splits (`SEED = 67`). It writes
`results/models/cv_scores_by_fold_and_lemma.csv` and held-out `kvinna`
predictions to `results/models/`. These files are inputs to the descriptive
error analysis; the standalone statistical analysis below rebuilds its
features directly from the master table.

### Reproduce statistical analyses

Run the main statistical analysis after generating `data/interim/sv_master.csv`:

```bash
python statistical_analysis.py
```

The script holds out `kvinna` and uses the same shared five-fold splits
(`k = 5`, `SEED = 67`) across each text/temporal model pair. The reported
performance difference is the unweighted mean of per-lemma macro-F1 scores.
The inferential procedures are:

* **Paired lemma-level permutation tests:** swap the systems' out-of-fold
  predictions together for each lemma and enumerate all assignments. Each
  test is exact and two-sided. Holm's method adjusts the five p-values
  together at `alpha = 0.05`.
* **Paired lemma-level bootstrap:** resample lemmas with replacement, retaining
  all out-of-fold examples for each sampled lemma. The script uses 10,000
  draws with `random_state = 67` and reports the percentile 95% interval for
  temporal minus text mean per-lemma macro-F1.
* **Interpretable logistic regressions:** fit binary logistic models for the
  gold label using definition similarity and categorical period or era. The
  analysis excludes `kvinna`; standard errors are clustered by lemma. Outputs
  include coefficients, confidence intervals, and p-values. These associations
  are descriptive and are not causal estimates.

Outputs are written to `results/statistical_analysis/`:

* `permutation_results_holm.csv` — observed differences, exact two-sided
  p-values, Holm-adjusted p-values, and rejection decisions.
* `bootstrap_results.csv` — observed differences and percentile intervals.
* `period_model_summary.txt` and `era_model_summary.txt` — full regression
  summaries.
* `coefficient_results.csv` — regression coefficients, standard errors,
  p-values, and 95% confidence intervals in a compact table.

To redraw the bootstrap figure from its saved results, run
`python src/bootstrap_fig_thing.py`.

### Error analysis and other saved figures

```bash
python src/error_analysis.py
python src/plot_kvinna_confusion_matrices.py
```

The error analysis reads the CV and held-out prediction files produced by
`pipeline.py`. It writes era and period summaries, paired error counts,
disagreement examples, and black-and-white PDF figures under
`results/models/error_analysis/`. These era and period results describe the
single held-out lemma `kvinna`; they are not estimates across unseen lemmas.
The confusion-matrix script also uses the held-out predictions.

### Reproducibility notes

The bootstrap's fixed seed makes its resampling reproducible. The models use
fixed CV splits, but results can still vary across Python or dependency
versions, hardware, and numerical-library implementations. For strict
reproduction, use the same Python version and pinned dependencies from
`requirements.txt`.
