from __future__ import annotations

import argparse
import io
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    from .features import parse_int, parse_money
except ImportError:  # pragma: no cover
    from features import parse_int, parse_money


BASE_URL = "https://disneycruisepricetracker.com"
INDEX_URL = f"{BASE_URL}/cruise-history/"
DEFAULT_USER_AGENT = "CruisePriceResearch/0.1 (local reproducible analysis)"


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/")
    slug = path.split("/")[-1] if path else "index"
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", slug)


def read_or_fetch(
    session: requests.Session,
    url: str,
    cache_path: Path,
    refresh: bool,
    timeout: int = 30,
) -> str:
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")

    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    text = response.text
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")
    return text


def discover_cruise_urls(index_html: str) -> list[str]:
    soup = BeautifulSoup(index_html, "lxml")
    urls: list[str] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        url = urljoin(BASE_URL, anchor["href"]).split("#")[0]
        normalized = url.rstrip("/") + "/"
        if not normalized.startswith(INDEX_URL):
            continue
        if normalized == INDEX_URL:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        urls.append(normalized)

    return urls


def select_urls(urls: list[str], max_cruises: int, strategy: str) -> list[str]:
    if max_cruises <= 0 or max_cruises >= len(urls):
        return urls
    if strategy == "first":
        return urls[:max_cruises]
    if strategy != "even":
        raise ValueError(f"Unknown selection strategy: {strategy}")

    if max_cruises == 1:
        return [urls[0]]

    last_index = len(urls) - 1
    indexes = [
        round(index * last_index / (max_cruises - 1))
        for index in range(max_cruises)
    ]
    selected = []
    seen = set()
    for index in indexes:
        if index not in seen:
            seen.add(index)
            selected.append(urls[index])
    return selected


def parse_metadata(html: str, source_url: str) -> dict[str, object]:
    soup = BeautifulSoup(html, "lxml")
    title_tag = soup.find("h2")
    title = title_tag.get_text(" ", strip=True) if title_tag else slug_from_url(source_url)

    fields: dict[str, str] = {}
    for item in soup.find_all("li"):
        text = item.get_text(" ", strip=True)
        if ":" not in text:
            continue
        key, value = text.split(":", 1)
        key = key.strip().lower()
        if key in {"ship", "departure", "arrival", "dates", "ports", "year"}:
            fields[key] = value.strip()

    dates = fields.get("dates", "")
    date_match = re.search(
        r"(?P<start>\d{2}/\d{2}/\d{4})\s*-\s*(?P<end>\d{2}/\d{2}/\d{4})",
        dates,
    )

    itinerary = "Unknown"
    title_match = re.match(
        r"(?P<nights>\d+)\s+night\s+(?P<itinerary>.+?)\s+from\s+",
        title,
        flags=re.IGNORECASE,
    )
    if title_match:
        itinerary = title_match.group("itinerary").strip()

    return {
        "cruise_id": slug_from_url(source_url),
        "source_url": source_url,
        "title": title,
        "ship": fields.get("ship", "Unknown"),
        "itinerary": itinerary,
        "departure_port": fields.get("departure", "Unknown"),
        "arrival_port": fields.get("arrival", "Unknown"),
        "departure_date": pd.to_datetime(date_match.group("start")).date()
        if date_match
        else pd.NaT,
        "return_date": pd.to_datetime(date_match.group("end")).date() if date_match else pd.NaT,
        "nights": parse_int(title),
        "ports": fields.get("ports", ""),
        "source_year": fields.get("year", ""),
    }


def parse_price_history(html: str, metadata: dict[str, object]) -> pd.DataFrame:
    try:
        tables = pd.read_html(io.StringIO(html))
    except ValueError:
        return pd.DataFrame()

    if not tables:
        return pd.DataFrame()

    table = tables[0]
    if "Date" not in table.columns:
        return pd.DataFrame()

    long_data = table.melt(
        id_vars=["Date"],
        var_name="cabin",
        value_name="price_raw",
    )
    long_data["price_usd"] = long_data["price_raw"].apply(parse_money)
    long_data = long_data.dropna(subset=["price_usd"])
    long_data["observed_date"] = pd.to_datetime(long_data["Date"], errors="coerce").dt.date
    long_data = long_data.dropna(subset=["observed_date"])
    long_data = long_data.drop(columns=["Date", "price_raw"])

    for key, value in metadata.items():
        long_data[key] = value

    ordered_columns = [
        "cruise_id",
        "source_url",
        "title",
        "ship",
        "itinerary",
        "departure_port",
        "arrival_port",
        "departure_date",
        "return_date",
        "nights",
        "ports",
        "source_year",
        "observed_date",
        "cabin",
        "price_usd",
    ]
    return long_data[ordered_columns]


def scrape(
    max_cruises: int,
    raw_dir: Path,
    processed_dir: Path,
    refresh: bool,
    delay_seconds: float,
    selection: str,
) -> pd.DataFrame:
    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_USER_AGENT})

    index_html = read_or_fetch(
        session=session,
        url=INDEX_URL,
        cache_path=raw_dir / "cruise_history_index.html",
        refresh=refresh,
    )
    urls = discover_cruise_urls(index_html)
    selected_urls = select_urls(urls, max_cruises=max_cruises, strategy=selection)

    processed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"source_url": selected_urls}).to_csv(
        processed_dir / "scraped_source_urls.csv",
        index=False,
    )

    pages_dir = raw_dir / "pages"
    frames: list[pd.DataFrame] = []
    errors: list[dict[str, str]] = []
    scraped_at = datetime.now(timezone.utc).isoformat()

    for index, url in enumerate(selected_urls, start=1):
        cache_path = pages_dir / f"{slug_from_url(url)}.html"
        try:
            html = read_or_fetch(session, url, cache_path, refresh=refresh)
            metadata = parse_metadata(html, url)
            frame = parse_price_history(html, metadata)
            if not frame.empty:
                frame["scraped_at_utc"] = scraped_at
                frames.append(frame)
        except Exception as exc:  # pragma: no cover - keeps long scrape resilient
            errors.append({"source_url": url, "error": repr(exc)})

        if delay_seconds > 0 and index < len(selected_urls):
            time.sleep(delay_seconds)

    if errors:
        pd.DataFrame(errors).to_csv(processed_dir / "scrape_errors.csv", index=False)

    if not frames:
        raise RuntimeError("No price history rows were parsed from the selected pages.")

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["observed_date", "departure_date", "ship", "cabin"]).reset_index(
        drop=True
    )
    output_path = processed_dir / "disney_cruise_price_history.csv"
    data.to_csv(output_path, index=False)
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cruises", type=int, default=80)
    parser.add_argument(
        "--selection",
        choices=["even", "first"],
        default="even",
        help="Use even to cover the full index date range, or first for earliest listed cruises.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=0.1)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data = scrape(
        max_cruises=args.max_cruises,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        refresh=args.refresh,
        delay_seconds=args.delay_seconds,
        selection=args.selection,
    )
    print(
        f"Saved {len(data):,} price observations from "
        f"{data['cruise_id'].nunique():,} cruises to "
        f"{args.processed_dir / 'disney_cruise_price_history.csv'}"
    )


if __name__ == "__main__":
    main()
