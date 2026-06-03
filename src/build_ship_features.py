from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests


ACTIVITIES_API_URL = (
    "https://disneycruise.disney.go.com/dcl-web-api/finder/"
    "finder-service/list-entity/dcl/onboard-activities/dining"
)
ACTIVITIES_PUBLIC_URL = "https://disneycruise.disney.go.com/en-gb/onboard-activities/list/dining/"

SHIP_SLUGS = {
    "Disney Magic": "magic",
    "Disney Wonder": "wonder",
    "Disney Dream": "dream",
    "Disney Fantasy": "fantasy",
    "Disney Wish": "wish",
    "Disney Treasure": "treasure",
    "Disney Adventure": "adventure",
    "Disney Destiny": "destiny",
}

ACTIVITY_FACETS = {
    "dining_venue_count": ("dining", ()),
    "main_dining_count": ("main-dining", ("dining",)),
    "adult_exclusive_dining_count": ("adult-exclusive", ("dining",)),
    "nightclub_lounge_count": ("nightclubs-lounges", ()),
    "shop_count": ("shops", ()),
    "character_experience_count": ("character-experiences", ()),
    "deck_party_count": ("deck-parties", ()),
    "live_show_entertainment_count": ("live-shows-entertainment", ()),
    "spa_salon_count": ("spa-salon", ()),
    "sports_recreation_count": ("sports-recreation", ()),
    "pool_count": ("pools", ()),
    "youth_club_count": ("youth-clubs", ()),
}


def fetch_activity_data(cache_path: Path, refresh: bool) -> dict:
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json,text/plain,*/*",
            "User-Agent": "CruisePriceResearch/0.1",
        }
    )
    response = session.get(ACTIVITIES_API_URL, timeout=60)
    response.raise_for_status()
    data = response.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def count_activity_facets(activity_data: dict) -> pd.DataFrame:
    rows = []
    activities = activity_data.get("results", [])

    for ship, slug in SHIP_SLUGS.items():
        ship_facet = f"{slug}-ship"
        row: dict[str, object] = {"ship": ship}

        for column, (facet, required_facets) in ACTIVITY_FACETS.items():
            row[column] = sum(
                1
                for item in activities
                if ship_facet in item.get("filterParams", {}).get("facets", [])
                and facet in item.get("filterParams", {}).get("facets", [])
                and all(
                    required_facet in item.get("filterParams", {}).get("facets", [])
                    for required_facet in required_facets
                )
            )

        activity_count_columns = [column for column in ACTIVITY_FACETS if column.endswith("_count")]
        row["total_counted_activity_count"] = sum(int(row[column]) for column in activity_count_columns)
        row["amenity_source_url"] = ACTIVITIES_PUBLIC_URL
        row["amenity_api_url"] = ACTIVITIES_API_URL
        rows.append(row)

    return pd.DataFrame(rows)


def build_ship_features(
    specs_path: Path,
    raw_dir: Path,
    processed_dir: Path,
    refresh: bool,
) -> pd.DataFrame:
    specs = pd.read_csv(specs_path)
    activity_data = fetch_activity_data(
        cache_path=raw_dir / "disney_onboard_activities.json",
        refresh=refresh,
    )
    amenities = count_activity_facets(activity_data)

    features = specs.merge(amenities, on="ship", how="left", validate="one_to_one")
    features["dining_venues_per_1000_capacity"] = (
        features["dining_venue_count"] / features["capacity"] * 1000
    )
    features["main_dining_per_1000_capacity"] = (
        features["main_dining_count"] / features["capacity"] * 1000
    )
    features["pools_per_1000_capacity"] = features["pool_count"] / features["capacity"] * 1000
    features["lounges_per_1000_capacity"] = (
        features["nightclub_lounge_count"] / features["capacity"] * 1000
    )
    features["activity_count_per_1000_capacity"] = (
        features["total_counted_activity_count"] / features["capacity"] * 1000
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    amenities.to_csv(processed_dir / "ship_amenity_counts.csv", index=False)
    features.to_csv(processed_dir / "ship_features.csv", index=False)
    return features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", type=Path, default=Path("data/reference/ship_specs.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--refresh", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    features = build_ship_features(
        specs_path=args.specs,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        refresh=args.refresh,
    )
    print(f"Saved ship features for {len(features):,} ships to {args.processed_dir / 'ship_features.csv'}")


if __name__ == "__main__":
    main()
