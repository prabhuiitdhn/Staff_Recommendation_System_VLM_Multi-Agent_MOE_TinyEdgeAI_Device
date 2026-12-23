"""Hand-written destination catalogue (41 cities). Prices/popularity are illustrative, not real data.

Theme order: beach, culture, nightlife, nature, food, adventure, shopping, family (0-10 scale).
"""
from __future__ import annotations

# id, city, country, region, lat, lon, daily_cost_eur, safety, popularity, best_months, themes
DESTINATIONS = [
    ("AMS", "Amsterdam", "Netherlands", "Europe", 52.37, 4.90, 95, .92, .90, [4, 5, 6, 7, 8, 9], (1, 9, 8, 3, 6, 2, 6, 6)),
    ("VCE", "Venice", "Italy", "Europe", 45.44, 12.33, 105, .90, .85, [4, 5, 6, 9, 10], (2, 10, 5, 3, 8, 1, 6, 4)),
    ("CDG", "Paris", "France", "Europe", 48.86, 2.35, 110, .85, 1.0, [4, 5, 6, 9, 10], (0, 10, 7, 1, 9, 1, 9, 6)),
    ("LON", "London", "United Kingdom", "Europe", 51.51, -0.13, 115, .86, .95, [5, 6, 7, 8, 9], (0, 10, 8, 1, 7, 1, 9, 7)),
    ("BCN", "Barcelona", "Spain", "Europe", 41.39, 2.17, 85, .84, .95, [5, 6, 7, 9, 10], (7, 9, 9, 2, 9, 3, 7, 7)),
    ("FCO", "Rome", "Italy", "Europe", 41.90, 12.50, 85, .85, .95, [4, 5, 6, 9, 10], (1, 10, 6, 1, 10, 1, 6, 6)),
    ("LIS", "Lisbon", "Portugal", "Europe", 38.72, -9.14, 70, .90, .80, [4, 5, 6, 9, 10], (5, 8, 8, 3, 9, 3, 4, 6)),
    ("PRG", "Prague", "Czechia", "Europe", 50.08, 14.44, 60, .92, .80, [5, 6, 7, 8, 9], (0, 9, 8, 2, 7, 1, 4, 5)),
    ("BER", "Berlin", "Germany", "Europe", 52.52, 13.40, 80, .88, .75, [5, 6, 7, 8, 9], (1, 8, 10, 3, 6, 2, 5, 5)),
    ("VIE", "Vienna", "Austria", "Europe", 48.21, 16.37, 90, .94, .70, [4, 5, 6, 9, 12], (0, 10, 5, 3, 8, 1, 5, 6)),
    ("BUD", "Budapest", "Hungary", "Europe", 47.50, 19.04, 55, .88, .70, [5, 6, 7, 9], (0, 8, 9, 3, 7, 2, 3, 5)),
    ("ATH", "Athens", "Greece", "Europe", 37.98, 23.73, 70, .82, .75, [4, 5, 6, 9, 10], (4, 10, 6, 3, 8, 2, 4, 5)),
    ("JTR", "Santorini", "Greece", "Europe", 36.39, 25.46, 120, .90, .80, [5, 6, 7, 8, 9], (8, 7, 5, 5, 7, 3, 3, 3)),
    ("IST", "Istanbul", "Turkey", "Europe", 41.01, 28.98, 55, .75, .85, [4, 5, 6, 9, 10], (2, 10, 6, 2, 10, 2, 9, 5)),
    ("DBV", "Dubrovnik", "Croatia", "Europe", 42.65, 18.09, 90, .92, .60, [5, 6, 9], (6, 8, 4, 5, 6, 4, 2, 5)),
    ("KEF", "Reykjavik", "Iceland", "Europe", 64.15, -21.94, 130, .97, .60, [6, 7, 8, 2, 3], (0, 4, 4, 10, 5, 9, 2, 5)),
    ("EDI", "Edinburgh", "United Kingdom", "Europe", 55.95, -3.19, 95, .90, .60, [5, 6, 7, 8], (0, 9, 6, 6, 6, 4, 4, 5)),
    ("CPH", "Copenhagen", "Denmark", "Europe", 55.68, 12.57, 120, .95, .60, [5, 6, 7, 8], (3, 8, 7, 3, 8, 2, 5, 7)),
    ("ZRH", "Zurich", "Switzerland", "Europe", 47.38, 8.54, 150, .97, .55, [6, 7, 8, 12], (1, 5, 3, 9, 6, 7, 5, 6)),
    ("PMI", "Palma de Mallorca", "Spain", "Europe", 39.57, 2.65, 80, .90, .65, [5, 6, 7, 8, 9], (10, 4, 7, 5, 6, 5, 3, 9)),
    ("NCE", "Nice", "France", "Europe", 43.70, 7.27, 120, .88, .60, [5, 6, 7, 8, 9], (8, 7, 7, 4, 8, 3, 6, 6)),
    ("GOI", "Goa", "India", "Asia", 15.30, 74.12, 40, .78, .75, [11, 12, 1, 2], (10, 4, 9, 5, 7, 5, 3, 5)),
    ("JAI", "Jaipur", "India", "Asia", 26.91, 75.79, 35, .78, .60, [10, 11, 12, 1, 2, 3], (0, 10, 2, 2, 8, 3, 8, 5)),
    ("DEL", "Delhi", "India", "Asia", 28.61, 77.21, 35, .72, .75, [10, 11, 2, 3], (0, 10, 5, 1, 10, 2, 9, 4)),
    ("BKK", "Bangkok", "Thailand", "Asia", 13.76, 100.50, 45, .78, .95, [11, 12, 1, 2], (3, 8, 10, 2, 10, 4, 9, 6)),
    ("DPS", "Bali", "Indonesia", "Asia", -8.65, 115.22, 50, .82, .90, [4, 5, 6, 7, 8, 9], (9, 8, 6, 8, 7, 8, 4, 6)),
    ("HND", "Tokyo", "Japan", "Asia", 35.68, 139.69, 110, .95, .95, [3, 4, 10, 11], (0, 10, 8, 3, 10, 3, 9, 7)),
    ("SIN", "Singapore", "Singapore", "Asia", 1.35, 103.82, 110, .97, .80, [2, 3, 4, 5, 6, 7], (3, 7, 7, 4, 9, 3, 9, 9)),
    ("DXB", "Dubai", "UAE", "Asia", 25.20, 55.27, 130, .95, .90, [11, 12, 1, 2, 3], (6, 5, 7, 3, 7, 7, 10, 8)),
    ("HKT", "Phuket", "Thailand", "Asia", 7.88, 98.39, 50, .80, .80, [11, 12, 1, 2, 3], (10, 3, 7, 6, 7, 7, 3, 6)),
    ("KTM", "Kathmandu", "Nepal", "Asia", 27.72, 85.32, 30, .75, .50, [3, 4, 10, 11], (0, 8, 3, 9, 5, 10, 4, 2)),
    ("COK", "Kerala", "India", "Asia", 9.93, 76.27, 40, .82, .50, [10, 11, 12, 1, 2, 3], (6, 6, 2, 9, 8, 5, 2, 7)),
    ("NYC", "New York", "USA", "North America", 40.71, -74.00, 170, .80, 1.0, [4, 5, 6, 9, 10, 12], (0, 9, 10, 3, 9, 2, 10, 7)),
    ("SFO", "San Francisco", "USA", "North America", 37.77, -122.42, 160, .78, .75, [5, 6, 9, 10], (3, 6, 6, 7, 8, 6, 6, 6)),
    ("MIA", "Miami", "USA", "North America", 25.76, -80.19, 140, .75, .75, [11, 12, 1, 2, 3, 4], (9, 4, 9, 3, 7, 5, 7, 7)),
    ("CUN", "Cancun", "Mexico", "North America", 21.16, -86.85, 100, .70, .80, [12, 1, 2, 3, 4], (10, 5, 8, 5, 6, 7, 4, 8)),
    ("GIG", "Rio de Janeiro", "Brazil", "South America", -22.91, -43.17, 70, .60, .80, [12, 1, 2, 3], (9, 6, 9, 7, 7, 6, 4, 5)),
    ("YYC", "Banff", "Canada", "North America", 51.18, -115.57, 130, .93, .60, [6, 7, 8, 9], (0, 2, 2, 10, 4, 10, 1, 7)),
    ("RAK", "Marrakech", "Morocco", "Africa", 31.63, -8.00, 50, .72, .70, [3, 4, 5, 10, 11], (1, 9, 4, 5, 9, 6, 9, 5)),
    ("CPT", "Cape Town", "South Africa", "Africa", -33.92, 18.42, 65, .70, .75, [11, 12, 1, 2, 3], (7, 6, 6, 9, 9, 8, 4, 6)),
    ("SYD", "Sydney", "Australia", "Oceania", -33.87, 151.21, 130, .93, .85, [10, 11, 12, 1, 2, 3], (9, 6, 7, 6, 8, 6, 6, 9)),
    ("ZQN", "Queenstown", "New Zealand", "Oceania", -45.03, 168.66, 120, .95, .50, [12, 1, 2, 3], (1, 2, 5, 10, 6, 10, 2, 6)),
]

# theme -> [(activity name, cost factor x daily cost, hours)]
ACTIVITY_TEMPLATES = {
    "beach": [("Beach day with sunset drinks", 0.3, 5), ("Snorkelling or boat trip", 0.8, 4)],
    "culture": [("Old-town walking tour", 0.3, 3), ("Top museum visit", 0.4, 3), ("Historic landmark entry", 0.35, 2)],
    "nightlife": [("Club or live-music night", 0.8, 5), ("Rooftop bar evening", 0.6, 3)],
    "nature": [("Scenic hike", 0.2, 6), ("National park day trip", 0.7, 8)],
    "food": [("Street-food tour", 0.5, 3), ("Cooking class", 0.9, 4), ("Local market tasting", 0.3, 2)],
    "adventure": [("Guided adventure activity", 1.2, 6), ("Kayak or bike expedition", 0.8, 5)],
    "shopping": [("Flagship district shopping", 0.4, 4), ("Local craft market", 0.3, 3)],
    "family": [("Family-friendly attraction", 0.7, 5), ("Zoo, aquarium or theme park", 0.9, 6)],
}
