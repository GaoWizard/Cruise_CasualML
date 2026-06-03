from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Iterable

import numpy as np
import pandas as pd


MONEY_RE = re.compile(r"[-+]?\$?[\d,]+(?:\.\d+)?")


def parse_money(value: object) -> float:
    """Parse money strings such as '$3,575.56' into floats."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return float("nan")
    match = MONEY_RE.search(text)
    if not match:
        return float("nan")
    return float(match.group(0).replace("$", "").replace(",", ""))


def parse_int(value: object, default: int = 0) -> int:
    match = re.search(r"\d+", str(value or ""))
    return int(match.group(0)) if match else default


def count_ports(ports: object) -> int:
    if ports is None or (isinstance(ports, float) and math.isnan(ports)):
        return 0
    parts = [part.strip() for part in str(ports).split(";") if part.strip()]
    return len(parts)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    current = date(year, month, 1)
    days_until_weekday = (weekday - current.weekday()) % 7
    return current + timedelta(days=days_until_weekday + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        current = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        current = date(year, month + 1, 1) - timedelta(days=1)
    return current - timedelta(days=(current.weekday() - weekday) % 7)


def _us_major_holidays_for_year(year: int) -> list[date]:
    """Return US holiday anchors that can shift family travel demand."""
    return [
        date(year, 1, 1),
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _last_weekday(year, 5, 0),
        date(year, 6, 19),
        date(year, 7, 4),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        date(year, 12, 25),
    ]


def _holiday_dates_for_frame(data: pd.DataFrame) -> pd.DatetimeIndex:
    min_year = int(
        min(data["departure_date"].dt.year.min(), data["return_date"].dt.year.min()) - 1
    )
    max_year = int(
        max(data["departure_date"].dt.year.max(), data["return_date"].dt.year.max()) + 1
    )
    dates = [
        holiday
        for year in range(min_year, max_year + 1)
        for holiday in _us_major_holidays_for_year(year)
    ]
    return pd.DatetimeIndex(sorted(pd.Timestamp(day) for day in dates))


def _between_month_day(
    series: pd.Series,
    start: tuple[int, int],
    end: tuple[int, int],
) -> pd.Series:
    month_day = series.dt.month * 100 + series.dt.day
    start_value = start[0] * 100 + start[1]
    end_value = end[0] * 100 + end[1]
    if start_value <= end_value:
        return (month_day >= start_value) & (month_day <= end_value)
    return (month_day >= start_value) | (month_day <= end_value)


def _thanksgiving_dates(years: Iterable[int]) -> dict[int, pd.Timestamp]:
    return {year: pd.Timestamp(_nth_weekday(int(year), 11, 3, 4)) for year in years}


def _add_external_demand_features(data: pd.DataFrame) -> pd.DataFrame:
    holiday_dates = _holiday_dates_for_frame(data)
    holiday_values = holiday_dates.values.astype("datetime64[D]")
    departure_values = data["departure_date"].values.astype("datetime64[D]")
    return_values = data["return_date"].values.astype("datetime64[D]")

    holiday_distances = np.abs(
        (departure_values[:, None] - holiday_values[None, :])
        .astype("timedelta64[D]")
        .astype(int)
    )
    data["nearest_us_holiday_days"] = holiday_distances.min(axis=1)
    data["major_holiday_departure_window_7d"] = (
        data["nearest_us_holiday_days"] <= 7
    ).astype(int)
    data["major_holiday_departure_window_14d"] = (
        data["nearest_us_holiday_days"] <= 14
    ).astype(int)

    sailing_over_holiday = (
        (departure_values[:, None] <= holiday_values[None, :])
        & (return_values[:, None] >= holiday_values[None, :])
    ).any(axis=1)
    data["sailing_over_major_us_holiday"] = sailing_over_holiday.astype(int)

    data["us_summer_break_departure"] = _between_month_day(
        data["departure_date"], (6, 1), (8, 15)
    ).astype(int)
    data["us_spring_break_departure"] = _between_month_day(
        data["departure_date"], (3, 10), (4, 20)
    ).astype(int)
    data["us_winter_break_departure"] = _between_month_day(
        data["departure_date"], (12, 20), (1, 5)
    ).astype(int)

    thanksgiving_by_year = _thanksgiving_dates(data["departure_date"].dt.year.dropna().unique())
    thanksgiving_dates = data["departure_date"].dt.year.map(thanksgiving_by_year)
    data["days_to_thanksgiving"] = (
        data["departure_date"] - pd.to_datetime(thanksgiving_dates)
    ).dt.days.abs()
    data["us_thanksgiving_break_departure"] = (
        data["days_to_thanksgiving"] <= 5
    ).astype(int)

    school_break_columns = [
        "us_summer_break_departure",
        "us_spring_break_departure",
        "us_winter_break_departure",
        "us_thanksgiving_break_departure",
    ]
    data["us_school_break_departure"] = data[school_break_columns].max(axis=1).astype(int)

    demand_components = [
        "major_holiday_departure_window_7d",
        "sailing_over_major_us_holiday",
        "us_school_break_departure",
    ]
    data["external_demand_score"] = data[demand_components].sum(axis=1)
    data["external_peak_demand"] = (data["external_demand_score"] >= 1).astype(int)
    data["external_strong_peak_demand"] = (
        data["external_demand_score"] >= 2
    ).astype(int)
    return data


def _add_price_history_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.sort_values(["cruise_id", "cabin", "observed_date"]).copy()
    grouped = data.groupby(["cruise_id", "cabin"], sort=False)["price_per_night"]

    data["previous_price_per_night"] = grouped.shift(1)
    data["price_lag_7_observations"] = grouped.shift(7)
    data["rolling_7_observation_price_mean"] = grouped.transform(
        lambda series: series.shift(1).rolling(7, min_periods=2).mean()
    )
    data["rolling_30_observation_price_mean"] = grouped.transform(
        lambda series: series.shift(1).rolling(30, min_periods=5).mean()
    )
    data["rolling_7_observation_price_std"] = grouped.transform(
        lambda series: series.shift(1).rolling(7, min_periods=2).std()
    )
    data["previous_7_observation_price_change"] = (
        data["previous_price_per_night"] - data["price_lag_7_observations"]
    )
    return data


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    date_columns = ["observed_date", "departure_date", "return_date"]
    for column in date_columns:
        data[column] = pd.to_datetime(data[column], errors="coerce")

    data["nights"] = pd.to_numeric(data["nights"], errors="coerce")
    data["price_usd"] = pd.to_numeric(data["price_usd"], errors="coerce")
    data["port_count"] = data["ports"].apply(count_ports)
    data["price_per_night"] = data["price_usd"] / data["nights"]
    data["days_to_departure"] = (
        data["departure_date"] - data["observed_date"]
    ).dt.days

    first_observed = data.groupby(["cruise_id", "cabin"])["observed_date"].transform("min")
    data["days_since_first_observed"] = (data["observed_date"] - first_observed).dt.days

    data["departure_month"] = data["departure_date"].dt.month
    data["departure_dayofweek"] = data["departure_date"].dt.dayofweek
    data["departure_weekofyear"] = data["departure_date"].dt.isocalendar().week.astype("Int64")
    data["observed_month"] = data["observed_date"].dt.month
    data["observed_dayofweek"] = data["observed_date"].dt.dayofweek
    data["observed_weekofyear"] = data["observed_date"].dt.isocalendar().week.astype("Int64")
    data["observed_year"] = data["observed_date"].dt.year

    data["departure_month_sin"] = np.sin(2 * np.pi * data["departure_month"] / 12)
    data["departure_month_cos"] = np.cos(2 * np.pi * data["departure_month"] / 12)
    data["observed_month_sin"] = np.sin(2 * np.pi * data["observed_month"] / 12)
    data["observed_month_cos"] = np.cos(2 * np.pi * data["observed_month"] / 12)
    data["days_to_departure_log1p"] = np.log1p(data["days_to_departure"].clip(lower=0))

    data["route"] = data["departure_port"].fillna("Unknown") + " -> " + data[
        "arrival_port"
    ].fillna("Unknown")

    data = _add_external_demand_features(data)
    data = _add_price_history_features(data)

    if "maiden_voyage_date" in data.columns:
        data["maiden_voyage_date"] = pd.to_datetime(data["maiden_voyage_date"], errors="coerce")
        data["ship_age_years_at_departure"] = (
            data["departure_date"] - data["maiden_voyage_date"]
        ).dt.days / 365.25

    numeric_columns = [
        "gross_tonnage",
        "capacity",
        "crew",
        "staterooms",
        "length_ft",
        "speed_knots",
        "passenger_decks",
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
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    if {"gross_tonnage", "capacity"}.issubset(data.columns):
        data["gross_tonnage_per_passenger"] = data["gross_tonnage"] / data["capacity"]
    if {"crew", "capacity"}.issubset(data.columns):
        data["crew_per_passenger"] = data["crew"] / data["capacity"]
    if {"staterooms", "capacity"}.issubset(data.columns):
        data["staterooms_per_passenger"] = data["staterooms"] / data["capacity"]

    required = [
        "observed_date",
        "departure_date",
        "nights",
        "price_usd",
        "price_per_night",
        "days_to_departure",
    ]
    data = data.dropna(subset=required)
    data = data[(data["price_per_night"] > 0) & (data["days_to_departure"] >= 0)]

    categorical_columns: Iterable[str] = [
        "ship",
        "itinerary",
        "departure_port",
        "arrival_port",
        "route",
        "cabin",
        "ship_class",
    ]
    for column in categorical_columns:
        if column in data.columns:
            data[column] = data[column].fillna("Unknown").astype(str)

    return data.reset_index(drop=True)
