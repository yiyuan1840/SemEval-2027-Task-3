import pandas as pd

def add_period_features(df: pd.DataFrame) -> pd.DataFrame:

    period_columns = pd.get_dummies(
        df["period_label"],
        prefix="period",
        dtype=int
    )

    return pd.concat([df.copy(), period_columns], axis=1)


def scale_year_within_fold(
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Center and scale year using training-fold statistics.

    Inputs:
        train_rows: Training fold with a numeric "year" column.
        validation_rows: Validation fold with a numeric "year" column.

    Output:
        (scaled_train_rows, scaled_validation_rows), each with a
        "year_scaled" column. Validation years use the training mean
        and standard deviation.
    """
    mean_year = train_rows["year"].mean()
    std_year = train_rows["year"].std()

    # Avoid division by zero if all training rows have the same year.
    if std_year == 0:
        std_year = 1

    scaled_train = train_rows.copy()
    scaled_validation = validation_rows.copy()

    scaled_train["year_scaled"] = (scaled_train["year"] - mean_year) / std_year
    scaled_validation["year_scaled"] = (
        scaled_validation["year"] - mean_year
    ) / std_year

    return scaled_train, scaled_validation
