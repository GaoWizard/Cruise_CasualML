import math

import pandas as pd

from features import add_model_features, parse_money


def test_parse_money_handles_currency_and_na():
    assert parse_money("$3,575.56") == 3575.56
    assert parse_money("N/A") != parse_money("N/A")
    assert math.isnan(parse_money(""))


def test_add_model_features_creates_time_columns():
    frame = pd.DataFrame(
        {
            "cruise_id": ["sample"],
            "ship": ["Disney Wish"],
            "itinerary": ["Bahamian Cruise"],
            "departure_port": ["Port Canaveral"],
            "arrival_port": ["Port Canaveral"],
            "departure_date": ["2026-05-11"],
            "return_date": ["2026-05-15"],
            "nights": [4],
            "ports": ["Disney Castaway Cay; Nassau"],
            "observed_date": ["2026-05-01"],
            "cabin": ["Inside"],
            "price_usd": [2000.0],
        }
    )

    result = add_model_features(frame)

    assert result.loc[0, "price_per_night"] == 500.0
    assert result.loc[0, "days_to_departure"] == 10
    assert result.loc[0, "port_count"] == 2
    assert result.loc[0, "departure_month"] == 5


def test_add_model_features_creates_external_demand_columns():
    frame = pd.DataFrame(
        {
            "cruise_id": ["july_fourth"],
            "ship": ["Disney Wish"],
            "itinerary": ["Bahamian Cruise"],
            "departure_port": ["Port Canaveral"],
            "arrival_port": ["Port Canaveral"],
            "departure_date": ["2026-07-03"],
            "return_date": ["2026-07-06"],
            "nights": [3],
            "ports": ["Disney Castaway Cay; Nassau"],
            "observed_date": ["2026-05-01"],
            "cabin": ["Inside"],
            "price_usd": [2400.0],
        }
    )

    result = add_model_features(frame)

    assert result.loc[0, "nearest_us_holiday_days"] == 1
    assert result.loc[0, "major_holiday_departure_window_7d"] == 1
    assert result.loc[0, "sailing_over_major_us_holiday"] == 1
    assert result.loc[0, "us_summer_break_departure"] == 1
    assert result.loc[0, "external_peak_demand"] == 1
