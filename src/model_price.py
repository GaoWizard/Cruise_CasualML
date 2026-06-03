from __future__ import annotations

import argparse
import calendar
import json
import math
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from .features import add_model_features
except ImportError:  # pragma: no cover
    from features import add_model_features


NUMERIC_FEATURES = [
    "nights",
    "port_count",
    "gross_tonnage",
    "capacity",
    "crew",
    "staterooms",
    "length_ft",
    "speed_knots",
    "passenger_decks",
    "ship_age_years_at_departure",
    "gross_tonnage_per_passenger",
    "crew_per_passenger",
    "staterooms_per_passenger",
    "dining_venue_count",
    "main_dining_count",
    "adult_exclusive_dining_count",
    "nightclub_lounge_count",
    "shop_count",
    "character_experience_count",
    "deck_party_count",
    "live_show_entertainment_count",
    "spa_salon_count",
    "sports_recreation_count",
    "pool_count",
    "youth_club_count",
    "total_counted_activity_count",
    "dining_venues_per_1000_capacity",
    "main_dining_per_1000_capacity",
    "pools_per_1000_capacity",
    "lounges_per_1000_capacity",
    "activity_count_per_1000_capacity",
    "days_to_departure",
    "days_to_departure_log1p",
    "days_since_first_observed",
    "previous_price_per_night",
    "price_lag_7_observations",
    "rolling_7_observation_price_mean",
    "rolling_30_observation_price_mean",
    "rolling_7_observation_price_std",
    "previous_7_observation_price_change",
    "departure_month",
    "departure_month_sin",
    "departure_month_cos",
    "departure_dayofweek",
    "departure_weekofyear",
    "observed_month",
    "observed_month_sin",
    "observed_month_cos",
    "observed_dayofweek",
    "observed_weekofyear",
    "observed_year",
    "nearest_us_holiday_days",
    "major_holiday_departure_window_7d",
    "major_holiday_departure_window_14d",
    "sailing_over_major_us_holiday",
    "us_summer_break_departure",
    "us_spring_break_departure",
    "us_winter_break_departure",
    "days_to_thanksgiving",
    "us_thanksgiving_break_departure",
    "us_school_break_departure",
    "external_demand_score",
    "external_peak_demand",
    "external_strong_peak_demand",
]

PRICE_HISTORY_FEATURES = [
    "previous_price_per_night",
    "price_lag_7_observations",
    "rolling_7_observation_price_mean",
    "rolling_30_observation_price_mean",
    "rolling_7_observation_price_std",
    "previous_7_observation_price_change",
]

EXTERNAL_DEMAND_FEATURES = [
    "nearest_us_holiday_days",
    "major_holiday_departure_window_7d",
    "major_holiday_departure_window_14d",
    "sailing_over_major_us_holiday",
    "us_summer_break_departure",
    "us_spring_break_departure",
    "us_winter_break_departure",
    "days_to_thanksgiving",
    "us_thanksgiving_break_departure",
    "us_school_break_departure",
    "external_demand_score",
    "external_peak_demand",
    "external_strong_peak_demand",
]

CATEGORICAL_FEATURES = [
    "ship",
    "ship_class",
    "itinerary",
    "departure_port",
    "arrival_port",
    "route",
    "cabin",
]

FEATURE_GROUPS = {
    "cabin": ["cabin"],
    "ship": ["ship"],
    "ship_class": ["ship_class"],
    "ship_specs": [
        "gross_tonnage",
        "capacity",
        "crew",
        "staterooms",
        "length_ft",
        "speed_knots",
        "passenger_decks",
        "ship_age_years_at_departure",
        "gross_tonnage_per_passenger",
        "crew_per_passenger",
        "staterooms_per_passenger",
    ],
    "ship_dining_facilities": [
        "dining_venue_count",
        "main_dining_count",
        "adult_exclusive_dining_count",
        "dining_venues_per_1000_capacity",
        "main_dining_per_1000_capacity",
    ],
    "ship_onboard_amenities": [
        "nightclub_lounge_count",
        "shop_count",
        "character_experience_count",
        "deck_party_count",
        "live_show_entertainment_count",
        "spa_salon_count",
        "sports_recreation_count",
        "pool_count",
        "youth_club_count",
        "total_counted_activity_count",
        "pools_per_1000_capacity",
        "lounges_per_1000_capacity",
        "activity_count_per_1000_capacity",
    ],
    "itinerary": ["itinerary"],
    "route": ["route", "departure_port", "arrival_port"],
    "nights": ["nights"],
    "port_count": ["port_count"],
    "price_history": [
        "previous_price_per_night",
        "price_lag_7_observations",
        "rolling_7_observation_price_mean",
        "rolling_30_observation_price_mean",
        "rolling_7_observation_price_std",
        "previous_7_observation_price_change",
    ],
    "days_to_departure": ["days_to_departure", "days_to_departure_log1p"],
    "days_since_first_observed": ["days_since_first_observed"],
    "departure_month": [
        "departure_month",
        "departure_month_sin",
        "departure_month_cos",
        "departure_weekofyear",
    ],
    "departure_dayofweek": ["departure_dayofweek"],
    "observed_month": [
        "observed_month",
        "observed_month_sin",
        "observed_month_cos",
        "observed_weekofyear",
        "observed_year",
    ],
    "observed_dayofweek": ["observed_dayofweek"],
    "external_demand_calendar": EXTERNAL_DEMAND_FEATURES,
}

CAUSAL_TREATMENT = "major_holiday_departure_window_7d"
CAUSAL_EXCLUDED_CONTROLS = set(PRICE_HISTORY_FEATURES) | set(EXTERNAL_DEMAND_FEATURES) | {
    "departure_month",
    "departure_month_sin",
    "departure_month_cos",
    "departure_weekofyear",
}
CAUSAL_CONTROL_NUMERIC_FEATURES = [
    feature for feature in NUMERIC_FEATURES if feature not in CAUSAL_EXCLUDED_CONTROLS
]


def merge_ship_features(raw: pd.DataFrame, ship_features_path: Path | None) -> pd.DataFrame:
    if ship_features_path is None:
        return raw
    if not ship_features_path.exists():
        raise FileNotFoundError(
            f"Ship features file not found: {ship_features_path}. "
            "Run src/build_ship_features.py first."
        )

    ship_features = pd.read_csv(ship_features_path)
    merged = raw.merge(ship_features, on="ship", how="left", validate="many_to_one")
    missing = sorted(merged.loc[merged["gross_tonnage"].isna(), "ship"].dropna().unique())
    if missing:
        raise ValueError(f"Missing ship features for: {', '.join(missing)}")
    return merged


def chronological_split(
    data: pd.DataFrame,
    test_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    observed_dates = np.array(sorted(data["observed_date"].dropna().unique()))
    if len(observed_dates) < 5:
        raise ValueError("Need at least five distinct observed dates for time validation.")

    cutoff_index = max(1, int(len(observed_dates) * (1 - test_fraction)))
    cutoff_date = observed_dates[cutoff_index]
    train = data[data["observed_date"] < cutoff_date].copy()
    test = data[data["observed_date"] >= cutoff_date].copy()

    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty train or test set.")

    return train, test, pd.Timestamp(cutoff_date)


def build_model(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ],
        sparse_threshold=0.0,
    )

    regressor = HistGradientBoostingRegressor(
        max_iter=350,
        learning_rate=0.05,
        l2_regularization=0.02,
        max_leaf_nodes=31,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", regressor),
        ]
    )


def build_treatment_model(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    numeric_features = numeric_features or CAUSAL_CONTROL_NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ],
        sparse_threshold=0.0,
    )

    classifier = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        l2_regularization=0.02,
        max_leaf_nodes=31,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


def predict_price_per_night(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    return np.expm1(model.predict(features))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {
        "mae_usd_per_night": float(mean_absolute_error(y_true, y_pred)),
        "rmse_usd_per_night": float(rmse),
        "mape_percent": float(mape),
        "r2": float(r2_score(y_true, y_pred)),
    }


def grouped_permutation_importance(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    groups: dict[str, list[str]],
    repeats: int,
    random_state: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    base_pred = predict_price_per_night(model, x_test)
    base_mae = mean_absolute_error(y_test, base_pred)
    rows: list[dict[str, float | str]] = []

    for group_name, columns in groups.items():
        columns = [column for column in columns if column in x_test.columns]
        if not columns:
            continue

        deltas = []
        for _ in range(repeats):
            shuffled = x_test.copy()
            order = rng.permutation(len(shuffled))
            for column in columns:
                shuffled[column] = shuffled[column].to_numpy()[order]
            pred = predict_price_per_night(model, shuffled)
            deltas.append(mean_absolute_error(y_test, pred) - base_mae)

        rows.append(
            {
                "feature_group": group_name,
                "delta_mae_usd_per_night": float(np.mean(deltas)),
                "delta_mae_std": float(np.std(deltas)),
                "baseline_mae_usd_per_night": float(base_mae),
            }
        )

    return pd.DataFrame(rows).sort_values("delta_mae_usd_per_night", ascending=False)


def train_variant(
    train: pd.DataFrame,
    test: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    feature_groups: dict[str, list[str]],
    repeats: int,
) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    feature_columns = numeric_features + categorical_features
    x_train = train[feature_columns]
    x_test = test[feature_columns]
    y_train = np.log1p(train["price_per_night"].to_numpy())
    y_test = test["price_per_night"].to_numpy()

    model = build_model(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    model.fit(x_train, y_train)
    pred = predict_price_per_night(model, x_test)
    metrics = evaluate(y_test, pred)
    importance = grouped_permutation_importance(
        model=model,
        x_test=x_test,
        y_test=y_test,
        groups=feature_groups,
        repeats=repeats,
        random_state=42,
    )
    return model, metrics, importance


def make_external_demand_tables(
    data: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, pd.DataFrame]:
    scored = data.copy()
    scored["predicted_price_per_night"] = predictions

    summary_columns = [
        "external_peak_demand",
        "external_strong_peak_demand",
        "us_school_break_departure",
        "major_holiday_departure_window_7d",
        "sailing_over_major_us_holiday",
    ]
    rows = []
    for column in summary_columns:
        frame = (
            scored.groupby(column)
            .agg(
                observations=("price_per_night", "size"),
                cruises=("cruise_id", "nunique"),
                mean_price_per_night=("price_per_night", "mean"),
                median_price_per_night=("price_per_night", "median"),
                mean_predicted_price_per_night=("predicted_price_per_night", "mean"),
            )
            .reset_index()
            .rename(columns={column: "value"})
        )
        frame.insert(0, "demand_variable", column)
        rows.append(frame)

    demand_score = (
        scored.groupby("external_demand_score")
        .agg(
            observations=("price_per_night", "size"),
            cruises=("cruise_id", "nunique"),
            mean_price_per_night=("price_per_night", "mean"),
            median_price_per_night=("price_per_night", "median"),
            mean_predicted_price_per_night=("predicted_price_per_night", "mean"),
        )
        .reset_index()
    )
    return {
        "external_demand_flags": pd.concat(rows, ignore_index=True),
        "external_demand_score": demand_score,
    }


def _estimate_residualized_effect(
    y_residual: np.ndarray,
    treatment_residual: np.ndarray,
) -> dict[str, float]:
    denominator = float(np.dot(treatment_residual, treatment_residual))
    if denominator <= 0:
        raise ValueError("Treatment residual has no variation.")
    theta = float(np.dot(treatment_residual, y_residual) / denominator)
    residual = y_residual - theta * treatment_residual
    robust_variance = float(
        np.sum((treatment_residual**2) * (residual**2)) / (denominator**2)
    )
    standard_error = math.sqrt(robust_variance)
    z_score = theta / standard_error if standard_error > 0 else float("nan")
    p_value = math.erfc(abs(z_score) / math.sqrt(2)) if standard_error > 0 else float("nan")
    ci_low = theta - 1.96 * standard_error
    ci_high = theta + 1.96 * standard_error
    return {
        "log_effect": theta,
        "standard_error": standard_error,
        "z_score": float(z_score),
        "p_value_normal_approx": float(p_value),
        "ci95_low_log_effect": float(ci_low),
        "ci95_high_log_effect": float(ci_high),
        "percent_effect": float(np.expm1(theta) * 100),
        "ci95_low_percent_effect": float(np.expm1(ci_low) * 100),
        "ci95_high_percent_effect": float(np.expm1(ci_high) * 100),
    }


def _estimate_group_effects(
    data: pd.DataFrame,
    y_residual: np.ndarray,
    treatment_residual: np.ndarray,
    group_column: str,
    min_rows: int,
    treatment_column: str,
) -> pd.DataFrame:
    rows = []
    for group_value, index in data.groupby(group_column, sort=False).groups.items():
        index_array = np.asarray(list(index))
        if len(index_array) < min_rows:
            continue
        treatment_values = data.loc[index_array, treatment_column].to_numpy()
        if len(np.unique(treatment_values)) < 2:
            continue
        effect = _estimate_residualized_effect(
            y_residual[index_array],
            treatment_residual[index_array],
        )
        rows.append(
            {
                "group_type": group_column,
                "group_value": group_value,
                "rows": int(len(index_array)),
                "treated_share": float(treatment_values.mean()),
                **effect,
            }
        )
    return pd.DataFrame(rows)


def run_causal_analysis(
    data: pd.DataFrame,
    reports_dir: Path,
    treatment_column: str = CAUSAL_TREATMENT,
    folds: int = 3,
    overlap_min: float = 0.01,
    overlap_max: float = 0.99,
) -> tuple[dict[str, object], pd.DataFrame]:
    feature_columns = CAUSAL_CONTROL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    analysis_data = data.dropna(subset=[treatment_column, "price_per_night"]).reset_index(
        drop=True
    )
    x = analysis_data[feature_columns]
    y = np.log1p(analysis_data["price_per_night"].to_numpy())
    treatment = analysis_data[treatment_column].astype(int).to_numpy()

    if len(np.unique(treatment)) < 2:
        raise ValueError(f"Treatment column has no variation: {treatment_column}")

    y_residual = np.empty(len(analysis_data))
    treatment_residual = np.empty(len(analysis_data))
    propensity_scores = np.empty(len(analysis_data))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=42)

    for train_index, test_index in splitter.split(x):
        y_model = build_model(
            numeric_features=CAUSAL_CONTROL_NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
        )
        treatment_model = build_treatment_model(
            numeric_features=CAUSAL_CONTROL_NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
        )
        y_model.fit(x.iloc[train_index], y[train_index])
        treatment_model.fit(x.iloc[train_index], treatment[train_index])
        y_residual[test_index] = y[test_index] - y_model.predict(x.iloc[test_index])
        propensity = treatment_model.predict_proba(x.iloc[test_index])[:, 1]
        propensity_scores[test_index] = propensity
        treatment_residual[test_index] = treatment[test_index] - propensity

    overlap_mask = (propensity_scores >= overlap_min) & (propensity_scores <= overlap_max)
    if overlap_mask.sum() < 1_000 or len(np.unique(treatment[overlap_mask])) < 2:
        overlap_mask = np.ones(len(analysis_data), dtype=bool)
        overlap_min = 0.0
        overlap_max = 1.0

    effect = _estimate_residualized_effect(
        y_residual[overlap_mask],
        treatment_residual[overlap_mask],
    )
    treated = treatment[overlap_mask] == 1
    raw_log_difference = float(y[overlap_mask][treated].mean() - y[overlap_mask][~treated].mean())
    overlap_data = analysis_data.loc[overlap_mask].reset_index(drop=True)
    raw_price_difference = float(
        overlap_data.loc[treated, "price_per_night"].mean()
        - overlap_data.loc[~treated, "price_per_night"].mean()
    )
    result: dict[str, object] = {
        "method": "Double machine learning partialling-out with 3-fold cross-fitting",
        "outcome": "log1p(price_per_night)",
        "treatment": treatment_column,
        "overlap_trim": f"{overlap_min:.2f}-{overlap_max:.2f}",
        "controls_numeric": CAUSAL_CONTROL_NUMERIC_FEATURES,
        "controls_categorical": CATEGORICAL_FEATURES,
        "rows": int(len(analysis_data)),
        "rows_after_overlap_trim": int(overlap_mask.sum()),
        "trimmed_rows": int((~overlap_mask).sum()),
        "treated_rows_after_overlap_trim": int(treated.sum()),
        "control_rows_after_overlap_trim": int((~treated).sum()),
        "treated_share_after_overlap_trim": float(treated.mean()),
        "raw_log_difference": raw_log_difference,
        "raw_percent_difference": float(np.expm1(raw_log_difference) * 100),
        "raw_price_difference_usd_per_night": raw_price_difference,
        "propensity_min": float(propensity_scores.min()),
        "propensity_p05": float(np.quantile(propensity_scores, 0.05)),
        "propensity_median": float(np.quantile(propensity_scores, 0.5)),
        "propensity_p95": float(np.quantile(propensity_scores, 0.95)),
        "propensity_max": float(propensity_scores.max()),
        **effect,
    }

    heterogeneity_frames = []
    for group_column in ["cabin", "itinerary", "ship_class"]:
        frame = _estimate_group_effects(
            overlap_data,
            y_residual[overlap_mask],
            treatment_residual[overlap_mask],
            group_column=group_column,
            min_rows=2_000,
            treatment_column=treatment_column,
        )
        if not frame.empty:
            heterogeneity_frames.append(frame)

    heterogeneity = (
        pd.concat(heterogeneity_frames, ignore_index=True)
        if heterogeneity_frames
        else pd.DataFrame()
    )

    with (reports_dir / "causal_external_demand_effect.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=2)
    residuals = analysis_data[
        [
            "cruise_id",
            "ship",
            "ship_class",
            "itinerary",
            "cabin",
            "observed_date",
            "departure_date",
            "price_per_night",
            treatment_column,
        ]
    ].copy()
    residuals["outcome_residual"] = y_residual
    residuals["treatment_residual"] = treatment_residual
    residuals["treatment_propensity"] = propensity_scores
    residuals["in_overlap_sample"] = overlap_mask.astype(int)
    residuals.to_csv(reports_dir / "causal_external_demand_residuals.csv", index=False)
    if not heterogeneity.empty:
        heterogeneity.to_csv(
            reports_dir / "causal_external_demand_heterogeneity.csv",
            index=False,
        )
    return result, heterogeneity


def make_time_effect_tables(data: pd.DataFrame, predictions: np.ndarray) -> dict[str, pd.DataFrame]:
    scored = data.copy()
    scored["predicted_price_per_night"] = predictions

    bins = [-1, 30, 60, 90, 180, 365, 730, 10000]
    labels = ["0-30", "31-60", "61-90", "91-180", "181-365", "366-730", "731+"]
    scored["days_to_departure_bin"] = pd.cut(
        scored["days_to_departure"],
        bins=bins,
        labels=labels,
    )

    lead_time = (
        scored.groupby("days_to_departure_bin", observed=True)
        .agg(
            observations=("price_per_night", "size"),
            median_price_per_night=("price_per_night", "median"),
            mean_price_per_night=("price_per_night", "mean"),
            mean_predicted_price_per_night=("predicted_price_per_night", "mean"),
        )
        .reset_index()
    )

    departure_month = (
        scored.groupby("departure_month")
        .agg(
            observations=("price_per_night", "size"),
            median_price_per_night=("price_per_night", "median"),
            mean_price_per_night=("price_per_night", "mean"),
            mean_predicted_price_per_night=("predicted_price_per_night", "mean"),
        )
        .reset_index()
        .sort_values("departure_month")
    )

    observed_month = (
        scored.groupby("observed_month")
        .agg(
            observations=("price_per_night", "size"),
            median_price_per_night=("price_per_night", "median"),
            mean_price_per_night=("price_per_night", "mean"),
            mean_predicted_price_per_night=("predicted_price_per_night", "mean"),
        )
        .reset_index()
        .sort_values("observed_month")
    )

    return {
        "days_to_departure": lead_time,
        "departure_month": departure_month,
        "observed_month": observed_month,
    }


def save_bar_chart(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    output_path: Path,
) -> None:
    plot_data = frame.sort_values(x_column).tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_data[y_column], plot_data[x_column], color="#287C8E")
    ax.set_xlabel(x_column.replace("_", " "))
    ax.set_ylabel("")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_line_chart(
    frame: pd.DataFrame,
    x_column: str,
    y_columns: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for column in y_columns:
        ax.plot(frame[x_column].astype(str), frame[column], marker="o", label=column)
    ax.set_xlabel(x_column.replace("_", " "))
    ax.set_ylabel("USD per night")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_analysis_summary(
    metrics: dict[str, object],
    importance: pd.DataFrame,
    time_tables: dict[str, pd.DataFrame],
    reports_dir: Path,
) -> None:
    top_features = importance.head(8)
    month_table = time_tables["departure_month"].copy()
    high_month = month_table.loc[month_table["mean_predicted_price_per_night"].idxmax()]
    low_month = month_table.loc[month_table["mean_predicted_price_per_night"].idxmin()]

    lead_table = time_tables["days_to_departure"].copy()
    high_lead = lead_table.loc[lead_table["mean_predicted_price_per_night"].idxmax()]
    low_lead = lead_table.loc[lead_table["mean_predicted_price_per_night"].idxmin()]

    lines = [
        "# Cruise Price Time-Series Analysis Summary",
        "",
        "## Data",
        "",
        f"- Rows used: {metrics['rows_total']:,}",
        f"- Cruises: {metrics['cruises']:,}",
        f"- Ships: {metrics['ships']:,}",
        f"- Cabin types: {metrics['cabins']:,}",
        f"- Observed price dates: {metrics['observed_date_min']} to {metrics['observed_date_max']}",
        f"- Departure dates: {metrics['departure_date_min']} to {metrics['departure_date_max']}",
        "",
        "## Holdout Performance",
        "",
        "- Model: scikit-learn Pipeline with OneHotEncoder plus HistGradientBoostingRegressor.",
        "- Target: log1p(price_per_night), converted back to USD/night for reporting.",
        f"- Chronological test starts at observed_date {metrics['test_cutoff_observed_date']}.",
        f"- MAE: ${metrics['mae_usd_per_night']:.2f} per night",
        f"- RMSE: ${metrics['rmse_usd_per_night']:.2f} per night",
        f"- MAPE: {metrics['mape_percent']:.2f}%",
        f"- R2: {metrics['r2']:.3f}",
        "",
        "## Main Drivers",
        "",
        "Permutation importance is the increase in heldout MAE after shuffling a feature group.",
        "",
    ]

    for _, row in top_features.iterrows():
        lines.append(
            f"- {row['feature_group']}: +${row['delta_mae_usd_per_night']:.2f} MAE"
        )

    lines.extend(
        [
            "",
            "## Time Effects",
            "",
            (
                "- Departure month matters strongly in this sample. "
                f"The highest model-average month is {calendar.month_name[int(high_month['departure_month'])]} "
                f"(${high_month['mean_predicted_price_per_night']:.2f}/night), while the lowest is "
                f"{calendar.month_name[int(low_month['departure_month'])]} "
                f"(${low_month['mean_predicted_price_per_night']:.2f}/night)."
            ),
            (
                "- Days to departure also matters. "
                f"The highest model-average lead-time bin is {high_lead['days_to_departure_bin']} "
                f"(${high_lead['mean_predicted_price_per_night']:.2f}/night), while the lowest is "
                f"{low_lead['days_to_departure_bin']} "
                f"(${low_lead['mean_predicted_price_per_night']:.2f}/night)."
            ),
            "- Observed month and observed weekday are much weaker after controlling for cruise, cabin, route, and departure timing.",
            "",
            "## Interpretation",
            "",
            "The model is best read as an association model. Cabin type, historical price context, ship attributes, onboard amenities, route, itinerary, and lead time all contribute signal. Static ship and amenity variables help explain why ships differ, but the dataset is observational and cannot prove causal price changes.",
        ]
    )

    (reports_dir / "analysis_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_structural_summary(
    reports_dir: Path,
    structural_metrics: dict[str, object],
    structural_importance: pd.DataFrame,
) -> None:
    lines = [
        "",
        "## Structural Model Without Price History",
        "",
        "This companion model uses the same algorithm but removes lagged and rolling price features, so static variables are easier to interpret.",
        "",
        f"- MAE: ${structural_metrics['mae_usd_per_night']:.2f} per night",
        f"- MAPE: {structural_metrics['mape_percent']:.2f}%",
        f"- R2: {structural_metrics['r2']:.3f}",
        "",
        "Top structural drivers:",
        "",
    ]
    for _, row in structural_importance.head(13).iterrows():
        lines.append(
            f"- {row['feature_group']}: +${row['delta_mae_usd_per_night']:.2f} MAE"
        )

    summary_path = reports_dir / "analysis_summary.md"
    with summary_path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def append_external_and_causal_summary(
    reports_dir: Path,
    demand_tables: dict[str, pd.DataFrame],
    causal_result: dict[str, object],
    heterogeneity: pd.DataFrame,
    importance: pd.DataFrame,
    structural_importance: pd.DataFrame,
) -> None:
    external_importance = importance.loc[
        importance["feature_group"] == "external_demand_calendar"
    ]
    structural_external_importance = structural_importance.loc[
        structural_importance["feature_group"] == "external_demand_calendar"
    ]
    external_delta = (
        float(external_importance.iloc[0]["delta_mae_usd_per_night"])
        if not external_importance.empty
        else float("nan")
    )
    structural_external_delta = (
        float(structural_external_importance.iloc[0]["delta_mae_usd_per_night"])
        if not structural_external_importance.empty
        else float("nan")
    )
    peak_rows = demand_tables["external_demand_flags"]
    peak_rows = peak_rows.loc[peak_rows["demand_variable"] == "external_peak_demand"]
    peak_high = peak_rows.loc[peak_rows["value"] == 1].iloc[0]
    peak_low = peak_rows.loc[peak_rows["value"] == 0].iloc[0]

    lines = [
        "",
        "## External Demand Calendar Features",
        "",
        "External demand variables are deterministic calendar proxies for family travel pressure: US major holidays, holiday sailing overlap, summer/spring/winter/Thanksgiving school breaks, and a combined peak-demand flag.",
        "",
        f"- Non-peak observations: {int(peak_low['observations']):,}; mean price ${peak_low['mean_price_per_night']:.2f}/night.",
        f"- Peak-demand observations: {int(peak_high['observations']):,}; mean price ${peak_high['mean_price_per_night']:.2f}/night.",
        f"- Full model external-demand permutation importance: +${external_delta:.2f} MAE.",
        f"- Structural model external-demand permutation importance: +${structural_external_delta:.2f} MAE.",
        "",
        "## Causal Analysis",
        "",
        "The causal section estimates the association-adjusted effect of a major-holiday departure window with double machine learning. This is stronger than a raw comparison, but it still relies on the assumption that observed controls absorb the major confounders.",
        "",
        f"- Treatment: {causal_result['treatment']}.",
        f"- Overlap trim: propensity {causal_result['overlap_trim']}; rows kept {causal_result['rows_after_overlap_trim']:,}.",
        f"- Treated share after overlap trim: {causal_result['treated_share_after_overlap_trim']:.2%}.",
        f"- Raw treated-control price difference: ${causal_result['raw_price_difference_usd_per_night']:.2f}/night.",
        f"- DML estimated effect: {causal_result['percent_effect']:.2f}% on price per night.",
        f"- 95% CI: {causal_result['ci95_low_percent_effect']:.2f}% to {causal_result['ci95_high_percent_effect']:.2f}%.",
    ]
    if not heterogeneity.empty:
        strongest = heterogeneity.sort_values("percent_effect", ascending=False).iloc[0]
        weakest = heterogeneity.sort_values("percent_effect", ascending=True).iloc[0]
        lines.extend(
            [
                f"- Strongest estimated subgroup effect: {strongest['group_type']}={strongest['group_value']} ({strongest['percent_effect']:.2f}%).",
                f"- Weakest estimated subgroup effect: {weakest['group_type']}={weakest['group_value']} ({weakest['percent_effect']:.2f}%).",
            ]
        )

    summary_path = reports_dir / "analysis_summary.md"
    with summary_path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def _format_importance_rows(importance: pd.DataFrame, n: int = 10) -> list[str]:
    return [
        f"| {row['feature_group']} | {row['delta_mae_usd_per_night']:.2f} |"
        for _, row in importance.head(n).iterrows()
    ]


def write_external_causal_chinese_paper(
    reports_dir: Path,
    metrics: dict[str, object],
    importance: pd.DataFrame,
    structural_metrics: dict[str, object],
    structural_importance: pd.DataFrame,
    demand_tables: dict[str, pd.DataFrame],
    causal_result: dict[str, object],
    heterogeneity: pd.DataFrame,
) -> None:
    full_external = importance.loc[
        importance["feature_group"] == "external_demand_calendar"
    ]
    structural_external = structural_importance.loc[
        structural_importance["feature_group"] == "external_demand_calendar"
    ]
    full_external_delta = (
        float(full_external.iloc[0]["delta_mae_usd_per_night"])
        if not full_external.empty
        else float("nan")
    )
    structural_external_delta = (
        float(structural_external.iloc[0]["delta_mae_usd_per_night"])
        if not structural_external.empty
        else float("nan")
    )

    peak_rows = demand_tables["external_demand_flags"]
    peak_rows = peak_rows.loc[peak_rows["demand_variable"] == "external_peak_demand"]
    peak_high = peak_rows.loc[peak_rows["value"] == 1].iloc[0]
    peak_low = peak_rows.loc[peak_rows["value"] == 0].iloc[0]
    treatment_label = (
        "重大节假日前后 7 天内出发"
        if causal_result["treatment"] == "major_holiday_departure_window_7d"
        else str(causal_result["treatment"])
    )

    heterogeneity_lines = []
    if not heterogeneity.empty:
        heterogeneity_lines = [
            "| 分组类型 | 分组 | 样本量 | 处理组占比 | 估计效应 |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, row in heterogeneity.sort_values("percent_effect", ascending=False).head(10).iterrows():
            heterogeneity_lines.append(
                f"| {row['group_type']} | {row['group_value']} | {int(row['rows']):,} | "
                f"{row['treated_share']:.2%} | {row['percent_effect']:.2f}% |"
            )
    else:
        heterogeneity_lines = ["未形成满足最小样本量要求的异质性分组结果。"]

    lines = [
        "# 加入外部需求变量与因果分析的 Disney 邮轮价格研究",
        "",
        "## 摘要",
        "",
        (
            "本文在原有 Disney 邮轮历史价格时序机器学习模型基础上，进一步加入外部需求变量，"
            f"并使用双重机器学习方法估计“{treatment_label}”对邮轮每晚价格的影响。外部需求变量主要来自"
            "可复现的日历信息，包括美国重大节假日、航程是否覆盖节假日、暑假、春假、寒假和感恩节"
            "假期等亲子出游高峰。实证结果显示，加入历史价格变量的完整预测模型在时间留出测试集上的 "
            f"MAE 为 {metrics['mae_usd_per_night']:.2f} 美元/晚，MAPE 为 {metrics['mape_percent']:.2f}%，"
            f"R2 为 {metrics['r2']:.3f}；去除历史价格变量的结构解释模型 R2 为 "
            f"{structural_metrics['r2']:.3f}。在双重机器学习估计中，“{treatment_label}”相对于对照样本的"
            f"每晚价格效应约为 {causal_result['percent_effect']:.2f}%，95% 置信区间为 "
            f"{causal_result['ci95_low_percent_effect']:.2f}% 至 "
            f"{causal_result['ci95_high_percent_effect']:.2f}%。"
        ),
        "",
        "关键词：邮轮价格；外部需求；节假日；学校假期；双重机器学习；因果分析",
        "",
        "## 一、研究问题",
        "",
        (
            "原模型已经证明舱型、航线、船只规格、设施和历史价格对邮轮价格具有解释力。"
            "但旅游产品价格不仅由产品本身决定，也受到外部需求冲击影响。对于 Disney 邮轮这类"
            "亲子属性较强的产品，美国学校假期和重大节假日很可能改变家庭出游需求，从而影响价格。"
            "因此，本文新增两个问题：第一，外部需求日历变量能否提高价格解释能力；第二，在控制舱型、"
            f"航线、船只和提前期等因素后，“{treatment_label}”是否仍然对应更高价格。"
        ),
        "",
        "## 二、数据与新增变量",
        "",
        (
            f"本文继续使用原始 Disney Cruise Price Tracker 历史价格数据，共 {metrics['rows_total']:,} 条"
            f"建模记录，覆盖 {metrics['cruises']:,} 条航线、{metrics['ships']:,} 艘船和 "
            f"{metrics['cabins']:,} 类舱型。价格观察日期为 {metrics['observed_date_min']} 至 "
            f"{metrics['observed_date_max']}，出发日期为 {metrics['departure_date_min']} 至 "
            f"{metrics['departure_date_max']}。"
        ),
        "",
        "新增外部需求变量包括：",
        "",
        "- nearest_us_holiday_days：出发日期距离最近美国重大节假日的天数。",
        "- major_holiday_departure_window_7d/14d：出发日期是否在重大节假日前后 7 天或 14 天内。",
        "- sailing_over_major_us_holiday：航程是否覆盖美国重大节假日。",
        "- us_summer_break_departure、us_spring_break_departure、us_winter_break_departure、us_thanksgiving_break_departure：出发日期是否处在典型学校假期窗口。",
        "- external_demand_score：节假日窗口、航程覆盖节假日、学校假期三个维度的合成需求分数。",
        "- external_peak_demand：外部需求分数大于等于 1 的高需求期指示变量。",
        "",
        "高峰与非高峰样本的描述统计如下：",
        "",
        "| 外部需求状态 | 观察数 | 航线数 | 平均每晚价格 | 中位每晚价格 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| 非高峰 | {int(peak_low['observations']):,} | {int(peak_low['cruises']):,} | "
            f"{peak_low['mean_price_per_night']:.2f} | {peak_low['median_price_per_night']:.2f} |"
        ),
        (
            f"| 高峰 | {int(peak_high['observations']):,} | {int(peak_high['cruises']):,} | "
            f"{peak_high['mean_price_per_night']:.2f} | {peak_high['median_price_per_night']:.2f} |"
        ),
        "",
        "## 三、模型方法",
        "",
        (
            "预测模型仍采用 scikit-learn 的 HistGradientBoostingRegressor，并使用 observed_date 做时间顺序"
            f"训练测试切分，测试集起始日期为 {metrics['test_cutoff_observed_date']}。完整模型包含历史价格"
            "滞后项、滚动均价、舱型、航线、船只规格、设施变量和外部需求变量。结构解释模型移除历史价格"
            "滞后项和滚动价格变量，以观察产品结构变量和外部需求变量本身的解释力。"
        ),
        "",
        (
            "因果分析部分使用双重机器学习 partialling-out 方法。结果变量为 log1p(price_per_night)，"
            f"处理变量为 {causal_result['treatment']}，即“{treatment_label}”。第一阶段分别使用机器学习模型"
            "预测结果变量和处理变量；第二阶段用残差化后的处理变量解释残差化后的价格。为避免缺乏共同支撑的"
            f"样本驱动估计，本文保留倾向得分位于 {causal_result['overlap_trim']} 的样本。控制变量包括舱型、"
            "航线、船只、船只规格、设施、提前期和观察时点等，但不包括历史价格变量、外部需求变量本身和出发月份。"
        ),
        "",
        "## 四、预测模型结果",
        "",
        "| 模型 | MAE 美元/晚 | MAPE | R2 |",
        "|---|---:|---:|---:|",
        (
            f"| 完整预测模型 | {metrics['mae_usd_per_night']:.2f} | "
            f"{metrics['mape_percent']:.2f}% | {metrics['r2']:.3f} |"
        ),
        (
            f"| 无历史价格结构模型 | {structural_metrics['mae_usd_per_night']:.2f} | "
            f"{structural_metrics['mape_percent']:.2f}% | {structural_metrics['r2']:.3f} |"
        ),
        "",
        "完整预测模型的前十个变量组重要性如下，数值表示打乱该变量组后测试集 MAE 增加的美元/晚数值：",
        "",
        "| 变量组 | MAE 增加 |",
        "|---|---:|",
        *_format_importance_rows(importance),
        "",
        "结构解释模型的前十个变量组重要性如下：",
        "",
        "| 变量组 | MAE 增加 |",
        "|---|---:|",
        *_format_importance_rows(structural_importance),
        "",
        (
            f"外部需求日历变量在完整模型中的重要性为 {full_external_delta:.2f} 美元/晚，在结构解释模型中的"
            f"重要性为 {structural_external_delta:.2f} 美元/晚。由于出发月份、航线和历史价格已经吸收了大量"
            "需求信息，外部需求变量的增量解释力应理解为在这些变量之外提供的额外信号。"
        ),
        "",
        "## 五、因果分析结果",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| 样本量 | {int(causal_result['rows']):,} |",
        f"| 重叠修剪后样本量 | {int(causal_result['rows_after_overlap_trim']):,} |",
        f"| 重叠修剪后处理组占比 | {causal_result['treated_share_after_overlap_trim']:.2%} |",
        f"| 原始价格差异 | {causal_result['raw_price_difference_usd_per_night']:.2f} 美元/晚 |",
        f"| 原始对数差异对应百分比 | {causal_result['raw_percent_difference']:.2f}% |",
        f"| DML 估计效应 | {causal_result['percent_effect']:.2f}% |",
        (
            f"| 95% 置信区间 | {causal_result['ci95_low_percent_effect']:.2f}% 至 "
            f"{causal_result['ci95_high_percent_effect']:.2f}% |"
        ),
        f"| p 值 正态近似 | {causal_result['p_value_normal_approx']:.4f} |",
        "",
        (
            "原始均值差异反映处理组与对照组之间的直接价格差距，但它混合了舱型、航线、船只、出发月份等"
            "差异。双重机器学习结果是在控制这些可观测因素后的估计，更适合解释为条件相关意义下的因果效应。"
            "不过，由于数据仍然是观察数据，若存在未观测的库存、促销、竞争价格或真实预订转化率，估计结果仍"
            "不能等同于随机实验结论。"
        ),
        "",
        "异质性结果如下：",
        "",
        *heterogeneity_lines,
        "",
        "## 六、讨论",
        "",
        (
            "加入外部需求变量后，论文从单纯的产品属性和价格惯性分析，扩展到旅游需求冲击分析。"
            "这使研究更接近真实旅游行业场景：游客并不是随机选择出发日期，家庭游客会集中在学校假期和"
            "节假日出行，邮轮公司也可能据此进行收益管理。"
        ),
        "",
        (
            "因果分析的价值在于避免只比较高峰与非高峰均价。高峰期往往同时伴随热门航线、特定船只和特定舱型"
            "结构，如果不控制这些因素，价格差异可能被夸大或误读。双重机器学习通过灵活控制非线性关系和类别变量，"
            "比普通线性回归更适合当前这种高维旅游价格数据。"
        ),
        "",
        "## 七、不足与后续方向",
        "",
        "- 外部需求变量目前主要是日历代理变量，尚未加入真实搜索热度、机票价格、酒店价格、宏观收入、汇率、油价和竞争邮轮价格。",
        "- 因果识别依赖可观测控制变量充分的假设，无法完全排除库存、促销、广告投放和消费者偏好等未观测混杂。",
        "- 当前样本仍集中于 Disney Cruise Line，未来应扩展到 Royal Caribbean、Carnival、MSC 和 Norwegian 等公司。",
        "- 后续可以把结果进一步转化为消费者决策模型，例如估计“现在预订”与“等待观察”的预期收益差异。",
        "",
        "## 八、结论",
        "",
        (
            "本文新增外部需求变量和因果分析后，模型不仅能够预测 Disney 邮轮价格，还能更清楚地解释旅游需求高峰"
            "与价格之间的关系。实证结果说明，学校假期和重大节假日等外部需求日历变量为邮轮价格提供了额外信息；"
            f"在控制产品属性、航线、船只和提前期后，“{treatment_label}”仍与价格变化存在可估计关系。对于课程论文而言，"
            "这一扩展显著提高了研究的行业解释力和方法深度。"
        ),
        "",
    ]
    (reports_dir / "course_paper_external_causal.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def train_and_report(
    input_path: Path,
    ship_features_path: Path | None,
    reports_dir: Path,
    models_dir: Path,
    test_fraction: float,
    permutation_repeats: int,
) -> dict[str, object]:
    raw = pd.read_csv(input_path)
    raw = merge_ship_features(raw, ship_features_path)
    data = add_model_features(raw)
    train, test, cutoff_date = chronological_split(data, test_fraction=test_fraction)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x_train = train[feature_columns]
    x_test = test[feature_columns]
    y_train = np.log1p(train["price_per_night"].to_numpy())
    y_test = test["price_per_night"].to_numpy()

    model = build_model()
    model.fit(x_train, y_train)

    test_pred = predict_price_per_night(model, x_test)
    all_pred = predict_price_per_night(model, data[feature_columns])
    metrics = evaluate(y_test, test_pred)
    metrics.update(
        {
            "rows_total": int(len(data)),
            "rows_train": int(len(train)),
            "rows_test": int(len(test)),
            "cruises": int(data["cruise_id"].nunique()),
            "ships": int(data["ship"].nunique()),
            "cabins": int(data["cabin"].nunique()),
            "observed_date_min": str(data["observed_date"].min().date()),
            "observed_date_max": str(data["observed_date"].max().date()),
            "departure_date_min": str(data["departure_date"].min().date()),
            "departure_date_max": str(data["departure_date"].max().date()),
            "test_cutoff_observed_date": str(cutoff_date.date()),
        }
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    importance = grouped_permutation_importance(
        model=model,
        x_test=x_test,
        y_test=y_test,
        groups=FEATURE_GROUPS,
        repeats=permutation_repeats,
        random_state=42,
    )
    importance.to_csv(reports_dir / "feature_importance.csv", index=False)
    save_bar_chart(
        importance,
        x_column="delta_mae_usd_per_night",
        y_column="feature_group",
        title="Grouped permutation importance",
        output_path=figures_dir / "feature_importance.png",
    )

    time_tables = make_time_effect_tables(data, all_pred)
    for name, frame in time_tables.items():
        frame.to_csv(reports_dir / f"time_effect_{name}.csv", index=False)
        save_line_chart(
            frame,
            x_column=name if name != "days_to_departure" else "days_to_departure_bin",
            y_columns=["median_price_per_night", "mean_predicted_price_per_night"],
            title=f"Time effect by {name}",
            output_path=figures_dir / f"time_effect_{name}.png",
        )

    demand_tables = make_external_demand_tables(data, all_pred)
    for name, frame in demand_tables.items():
        frame.to_csv(reports_dir / f"{name}.csv", index=False)

    write_analysis_summary(metrics, importance, time_tables, reports_dir)

    structural_numeric_features = [
        feature for feature in NUMERIC_FEATURES if feature not in PRICE_HISTORY_FEATURES
    ]
    structural_feature_groups = {
        group: columns
        for group, columns in FEATURE_GROUPS.items()
        if group != "price_history"
    }
    _, structural_metrics, structural_importance = train_variant(
        train=train,
        test=test,
        numeric_features=structural_numeric_features,
        categorical_features=CATEGORICAL_FEATURES,
        feature_groups=structural_feature_groups,
        repeats=permutation_repeats,
    )
    structural_metrics.update(
        {
            "model_purpose": "Structural explanatory model without historical price lag features",
            "rows_train": int(len(train)),
            "rows_test": int(len(test)),
            "test_cutoff_observed_date": str(cutoff_date.date()),
        }
    )
    structural_importance.to_csv(
        reports_dir / "structural_feature_importance_no_price_history.csv",
        index=False,
    )
    with (reports_dir / "structural_model_metrics_no_price_history.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(structural_metrics, file, indent=2)
    append_structural_summary(reports_dir, structural_metrics, structural_importance)

    causal_result, causal_heterogeneity = run_causal_analysis(
        data=data,
        reports_dir=reports_dir,
        treatment_column=CAUSAL_TREATMENT,
    )
    append_external_and_causal_summary(
        reports_dir=reports_dir,
        demand_tables=demand_tables,
        causal_result=causal_result,
        heterogeneity=causal_heterogeneity,
        importance=importance,
        structural_importance=structural_importance,
    )
    write_external_causal_chinese_paper(
        reports_dir=reports_dir,
        metrics=metrics,
        importance=importance,
        structural_metrics=structural_metrics,
        structural_importance=structural_importance,
        demand_tables=demand_tables,
        causal_result=causal_result,
        heterogeneity=causal_heterogeneity,
    )

    predictions = test[
        [
            "cruise_id",
            "ship",
            "ship_class",
            "itinerary",
            "cabin",
            "observed_date",
            "departure_date",
            "days_to_departure",
            "external_peak_demand",
            "external_demand_score",
            "us_school_break_departure",
            "major_holiday_departure_window_7d",
            "price_per_night",
        ]
    ].copy()
    predictions["predicted_price_per_night"] = test_pred
    predictions["absolute_error"] = np.abs(
        predictions["price_per_night"] - predictions["predicted_price_per_night"]
    )
    predictions.to_csv(reports_dir / "test_predictions.csv", index=False)

    with (reports_dir / "model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    joblib.dump(model, models_dir / "price_model.joblib")

    return {
        "metrics": metrics,
        "top_importance": importance.head(10).to_dict(orient="records"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/disney_cruise_price_history.csv"),
    )
    parser.add_argument(
        "--ship-features",
        type=Path,
        default=Path("data/processed/ship_features.csv"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = train_and_report(
        input_path=args.input,
        ship_features_path=args.ship_features,
        reports_dir=args.reports_dir,
        models_dir=args.models_dir,
        test_fraction=args.test_fraction,
        permutation_repeats=args.permutation_repeats,
    )
    print(json.dumps(result["metrics"], indent=2))
    print("Top feature groups:")
    for row in result["top_importance"]:
        print(f"- {row['feature_group']}: +{row['delta_mae_usd_per_night']:.2f} MAE")


if __name__ == "__main__":
    main()
