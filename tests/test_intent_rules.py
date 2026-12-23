from travel_reco.agents.intent_rules import extract_intent_rules as ex


def test_budget_currencies_and_k_suffix():
    assert ex("budget \u20b960,000")["budget_amount"] == 60000 and ex("budget \u20b960,000")["budget_currency"] == "inr"
    assert ex("under 90k INR")["budget_amount"] == 90000
    assert ex("max spend 2500 euro")["budget_currency"] == "eur"
    assert ex("about \u00a3750")["budget_currency"] == "gbp"


def test_days_month_origin_party():
    r = ex("A long weekend in March from Bangalore, just me")
    assert (r["days"], r["month"], r["origin"], r["travelers"]) == (3, 3, "BLR", 1)
    assert ex("5 nights in November")["days"] == 6 and ex("one week in June")["days"] == 7


def test_avoid_and_flight_limit_and_same_price():
    r = ex("beaches, no nightlife, avoid Bali, under 8 hours flight, same price as that trip")
    assert r["avoid_themes"] == ["nightlife"] and r["avoid_cities"] == ["Bali"]
    assert r["max_flight_hours"] == 8.0 and r["same_price"] is True
    assert "nightlife" not in r["themes"]


def test_lowercase_may_is_not_a_month():
    assert ex("I may want a beach")["month"] is None and ex("trip in May")["month"] == 5
