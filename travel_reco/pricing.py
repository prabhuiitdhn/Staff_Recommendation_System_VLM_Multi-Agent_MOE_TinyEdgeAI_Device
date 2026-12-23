"""Deterministic price model shared by the data generator and the Cost agent."""
from __future__ import annotations

import math
from typing import Dict, Tuple

from .constants import HOTEL_TIER_FACTOR, HOTEL_TIERS, ORIGINS
from .schemas import CostQuote, Destination


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def month_gap(month: int, best: list) -> int:
    """Circular distance in months to the nearest best month (0 = in season)."""
    return min(min((month - b) % 12, (b - month) % 12) for b in best)


def season_fit(best_months: list, month: int) -> float:
    gap = month_gap(month, best_months)
    return 1.0 if gap == 0 else 0.6 if gap == 1 else 0.25


def season_price_mult(best_months: list, month: int) -> float:
    """Peak season costs more: the classic quality-vs-price trade-off the Cost agent exploits."""
    gap = month_gap(month, best_months)
    return 1.25 if gap == 0 else 1.0 if gap == 1 else 0.8


def flight_profile(origin: str, dest: Destination) -> Tuple[float, int, float]:
    """(distance km, stops, duration hours) for an origin->dest pair."""
    _, lat, lon, _, _ = ORIGINS[origin]
    km = haversine_km(lat, lon, dest.lat, dest.lon)
    stops = 0 if km < 4500 else (1 if km < 11000 else 2)
    return km, stops, km / 820 + 0.7 + stops * 2.0


def base_flight_price(origin: str, dest: Destination, month: int) -> float:
    km, _, _ = flight_profile(origin, dest)
    return (55 + 0.065 * km) * ORIGINS[origin][3] * season_price_mult(dest.best_months, month)


def base_hotel_night(dest: Destination, tier: str, month: int) -> float:
    return (dest.daily_cost * HOTEL_TIER_FACTOR[tier] + 15) * season_price_mult(dest.best_months, month)


class PriceBook:
    """Look-ups over the generated flight/hotel tables; builds CostQuote objects."""

    def __init__(self, flights: Dict[Tuple[str, str, int], Tuple[float, int, float]],
                 hotels: Dict[Tuple[str, str], float], dests: Dict[str, Destination]):
        self.flights, self.hotels, self.dests = flights, hotels, dests

    def flight(self, origin: str, dest_id: str, month: int):
        return self.flights.get((origin, dest_id, month))

    def hotel_night(self, dest_id: str, tier: str, month: int) -> float:
        d = self.dests[dest_id]
        return self.hotels[(dest_id, tier)] * season_price_mult(d.best_months, month)

    def _total(self, origin, dest_id, month, days, travelers, tier):
        f = self.flight(origin, dest_id, month)
        if f is None:
            return None
        price, stops, hours = f
        d = self.dests[dest_id]
        rooms = math.ceil(travelers / 2)
        nights = max(1, days - 1)
        hotel = self.hotel_night(dest_id, tier, month)
        total = price * travelers + hotel * nights * rooms + d.daily_cost * 0.55 * days * travelers
        return total, price, hours, stops, hotel, rooms, nights

    def quote(self, origin: str, dest_id: str, month: int, days: int, travelers: int,
              budget_eur: float | None, hotel_pref: str | None, flex: int) -> CostQuote | None:
        """Pick the richest hotel tier that fits the budget (or the preferred one), then look for a cheaper month."""
        tiers = [hotel_pref] if hotel_pref else ["mid", "budget", "luxury"]
        chosen = None
        for tier in tiers:
            t = self._total(origin, dest_id, month, days, travelers, tier)
            if t is None:
                return None
            if budget_eur is None or t[0] <= budget_eur:
                chosen = (tier, t)
                break
        if chosen is None:  # nothing fits: report the preferred tier, else the cheapest one
            tier = hotel_pref or "budget"
            chosen = (tier, self._total(origin, dest_id, month, days, travelers, tier))
        tier, (total, price, hours, stops, hotel, rooms, nights) = chosen
        cheapest_m, cheapest_total = month, total
        for dm in range(-flex, flex + 1):
            m = (month - 1 + dm) % 12 + 1
            t = self._total(origin, dest_id, m, days, travelers, tier)
            if t and t[0] < cheapest_total:
                cheapest_m, cheapest_total = m, t[0]
        min_t = self._total(origin, dest_id, month, days, travelers, "budget")[0]
        d = self.dests[dest_id]
        return CostQuote(dest_id=dest_id, month=month, flight_eur=round(price, 2), flight_hours=round(hours, 1),
                         stops=stops, hotel_tier=tier, hotel_night_eur=round(hotel, 2), nights=nights, rooms=rooms,
                         daily_eur=round(d.daily_cost * 0.55, 2), total_eur=round(total, 2),
                         min_total_eur=round(min_t, 2), cheapest_month=cheapest_m,
                         cheapest_month_total_eur=round(cheapest_total, 2))


__all__ = ["PriceBook", "season_fit", "season_price_mult", "flight_profile", "base_flight_price",
           "base_hotel_night", "haversine_km", "HOTEL_TIERS"]
