"""Shared constants: themes, months, currencies and origin airports."""
from __future__ import annotations

THEMES = ["beach", "culture", "nightlife", "nature", "food", "adventure", "shopping", "family"]
THEME_IDX = {t: i for i, t in enumerate(THEMES)}

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

# Fixed demo FX rates (to EUR). Reporting currency of the whole system is EUR.
CURRENCY_TO_EUR = {"eur": 1.0, "usd": 0.92, "gbp": 1.17, "inr": 0.011}
CURRENCY_SYMBOL = {"eur": "€", "usd": "$", "gbp": "£", "inr": "₹"}

# code: (city, lat, lon, price factor, currency used by travellers from there)
ORIGINS = {
    "AMS": ("Amsterdam", 52.31, 4.76, 1.00, "eur"),
    "LHR": ("London", 51.47, -0.45, 1.05, "gbp"),
    "FRA": ("Frankfurt", 50.11, 8.68, 1.00, "eur"),
    "DEL": ("Delhi", 28.56, 77.10, 0.90, "inr"),
    "BLR": ("Bengaluru", 12.97, 77.59, 0.90, "inr"),
    "BOM": ("Mumbai", 19.08, 72.88, 0.90, "inr"),
    "JFK": ("New York", 40.64, -73.78, 1.00, "usd"),
    "SFO": ("San Francisco", 37.62, -122.38, 1.05, "usd"),
}

HOTEL_TIERS = ["budget", "mid", "luxury"]
HOTEL_TIER_FACTOR = {"budget": 0.45, "mid": 0.9, "luxury": 2.0}
