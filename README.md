# Cruise Price Time-Series Modeling

This project builds a reproducible machine learning analysis from real public cruise price history pages.

## Data Source

Primary source: Disney Cruise Price Tracker

- Index: https://disneycruisepricetracker.com/cruise-history/
- Example history page: https://disneycruisepricetracker.com/cruise-history/2026-05-11_2026-05-15_disney-wish/

Each cruise page includes metadata such as ship, sailing dates, departure port, arrival port, ports of call, and a daily historical price table by cabin type. The scraper stores the raw HTML files and a normalized CSV so the analysis can be traced back to the source pages.

## Project Layout

- `src/scrape_disney_history.py`: downloads and parses public cruise history pages.
- `src/build_ship_features.py`: builds ship specification and onboard amenity features.
- `src/model_price.py`: trains a time-aware price model and writes reports.
- `src/features.py`: shared parsing and feature engineering helpers.
- `data/raw/`: cached source HTML files, ignored by git.
- `data/processed/`: normalized CSV data, ignored by git.
- `reports/`: metrics, feature importance, and time effect outputs, ignored by git.
- `models/`: trained model artifact, ignored by git.

## Run

```powershell
.\.venv\Scripts\python.exe src\scrape_disney_history.py --max-cruises 180 --selection even
.\.venv\Scripts\python.exe src\build_ship_features.py
.\.venv\Scripts\python.exe src\model_price.py
```

The model uses chronological validation by `observed_date`, so later observed prices are held out from training. The target is `price_per_night`, modeled on a log scale.

## Main Time Features

- `observed_date`: date when the tracker recorded the price.
- `days_to_departure`: departure date minus observed date.
- `days_since_first_observed`: age of the price history for a cruise and cabin.
- `departure_month` and `observed_month`: seasonal timing effects.
- `departure_dayofweek` and `observed_dayofweek`: weekday effects.

## Added Ship and Amenity Features

- Ship specifications: gross tonnage, passenger capacity, crew, staterooms, length, speed, passenger decks, class, and ship age at departure.
- Dining and onboard activity counts: dining venues, main dining, adult-exclusive dining, lounges, shops, character experiences, deck parties, live shows, spa/salon, sports/recreation, pools, and youth clubs.
- Historical price features: previous observed price, seven-observation lag, rolling 7- and 30-observation means, rolling volatility, and prior 7-observation price change.

## Notes

This is a panel time-series model over many cruise-and-cabin histories. It can estimate how time and cruise attributes correlate with price, but it is observational rather than a randomized experiment. Feature importance and time effect tables should be read as model-based associations.
