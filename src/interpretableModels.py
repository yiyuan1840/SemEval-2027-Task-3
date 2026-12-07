"""Simple logistic regression for testing similarity and period coefficients."""

import pandas as pd
import statsmodels.formula.api as smf
import numpy as np


def fit_similarity_period_logistic(train_rows: pd.DataFrame):
    """Fit an interpretable logistic regression with lemma-clustered errors.

    Inputs:
        train_rows: DataFrame with binary `label`, numeric
            `definition_similarity`, categorical `period_label`, and `word`
            columns. Each row is one labeled example; `word` identifies its
            lemma for clustered standard errors.

    Output:
        A fitted statsmodels result. Its `summary()` shows coefficient
        estimates, standard errors, confidence intervals, and p-values. The
        model uses only definition similarity and period as predictors.
    """
    required_columns = {
        "label",
        "definition_similarity",
        "period_label",
        "word",
    }
    missing_columns = required_columns.difference(train_rows.columns)
    if missing_columns:
        raise ValueError(
            "train_rows is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    model = smf.logit(
        "label ~ definition_similarity + C(period_label)",
        data=train_rows,
    )
    return model.fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": train_rows["word"]},
    )


def fit_similarity_era_logistic(train_rows: pd.DataFrame):
    """Fit logistic regression with similarity and categorical era.

    Inputs:
        train_rows: DataFrame with binary `label`, numeric
            `definition_similarity`, categorical `era`, and `word` columns.
            Each row is one labeled example; `word` identifies its lemma for
            clustered standard errors.

    Output:
        A fitted statsmodels result. Its `summary()` reports coefficient
        estimates, lemma-clustered standard errors, confidence intervals,
        and p-values. Predictors are definition similarity and era.
    """
    required_columns = {
        "label",
        "definition_similarity",
        "era",
        "word",
    }
    missing_columns = required_columns.difference(train_rows.columns)
    if missing_columns:
        raise ValueError(
            "train_rows is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    model = smf.logit(
        "label ~ definition_similarity + C(era)",
        data=train_rows,
    )
    return model.fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": train_rows["word"]},
    )


def logistic_coefficient_table(fitted_model) -> pd.DataFrame:
    """Return coefficient estimates and tests from a fitted logistic model.

    Inputs:
        fitted_model: A fitted statsmodels logistic regression result, such as
            the output of fit_similarity_period_logistic or
            fit_similarity_era_logistic.

    Output:
        A DataFrame with one row per model term, including its log-odds
        coefficient, odds ratio, clustered standard error, 95% confidence
        interval, and p-value.
    """
    confidence_intervals = fitted_model.conf_int()

    return pd.DataFrame({
        "term": fitted_model.params.index,
        "coefficient_log_odds": fitted_model.params.to_numpy(),
        "odds_ratio": np.exp(fitted_model.params.to_numpy()),
        "clustered_standard_error": fitted_model.bse.to_numpy(),
        "ci_95_lower_log_odds": confidence_intervals.iloc[:, 0].to_numpy(),
        "ci_95_upper_log_odds": confidence_intervals.iloc[:, 1].to_numpy(),
        "p_value": fitted_model.pvalues.to_numpy(),
    })
