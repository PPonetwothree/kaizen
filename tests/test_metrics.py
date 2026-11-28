"""Reference calculations (hand-computed) for the tool service's pure functions."""
import math

import pytest

from kaizen.tools import metrics as M


def test_contribution_margin():
    r = M.contribution_margin(100000, 30000, 15000, 5000, 2000, 18000)
    assert r["cm"] == 30000
    assert r["cm_pct"] == 30.0


def test_margin_bridge_sums_to_total():
    prev = dict(gross_revenue=100000, discount=10000, cogs=30000, fees=10000, shipping=5000, return_costs=2000, ad_spend=13000)
    curr = dict(gross_revenue=120000, discount=24000, cogs=36000, fees=12000, shipping=6000, return_costs=2400, ad_spend=21600)
    r = M.margin_bridge(prev, curr)
    assert r["cm_pct_prev"] == 30.0
    assert r["cm_pct_curr"] == 15.0
    assert r["delta_pp_total"] == -15.0
    parts = sum(r[f"delta_pp_{k}"] for k in M.COST_LINES)
    assert parts == pytest.approx(r["delta_pp_total"], abs=0.05)
    assert r["delta_pp_discount"] == -10.0
    assert r["biggest_drag"] == "discount"


def test_reorder_point_and_plan():
    rop = M.reorder_point(daily_demand=10, sd=4, lead_time=16, z=1.65)
    assert rop["safety_stock"] == round(1.65 * 4 * 4)
    assert rop["reorder_point"] == 160 + 26
    plan = M.reorder_plan(on_hand=100, in_transit=50, daily_demand=10, sd=4, lead_time=16, review_days=30, z=1.65)
    assert plan["days_of_cover"] == 15.0
    assert plan["stockout_risk"] == "high"           # 15 days cover < 16 days lead time
    assert plan["order_qty"] == 10 * 46 + 26 - 150
    assert plan["expected_stockout_days"] == 1


def test_out_of_stock_now_is_high_risk():
    plan = M.reorder_plan(on_hand=1, in_transit=400, daily_demand=10, sd=2, lead_time=30)
    assert plan["stockout_risk"] == "high"
    assert plan["expected_stockout_days"] == 7


def test_cash_forecast_runway():
    r = M.cash_forecast(100, [10, 10, 10], [50, 50, 50])
    assert r["balances"] == [60, 20, -20]
    assert r["runs_out"] is True
    assert r["runway_weeks"] == 2.0
    assert r["min_balance_week"] == 3


def test_price_scenario_breakeven():
    r = M.price_scenario(net_price=100, units_28d=1000, unit_variable_cost=60, price_change_pct=10, volume_change_pct=-10)
    assert r["new_net_price"] == 110
    assert r["cm_28d"] == 40000
    assert r["new_cm_28d"] == 900 * 50
    assert r["cm_impact_28d"] == 5000
    assert r["max_volume_drop_pct"] == 20.0          # 40000 / 50 = 800 units -> -20%


def test_elasticity_recovers_slope():
    prices = [100 * (1 + 0.02 * i) for i in range(30)]
    units = [1000 * (p / 100) ** -1.5 for p in prices]
    r = M.price_elasticity(prices, units)
    assert r["elasticity"] == pytest.approx(-1.5, abs=0.01)
    assert r["r2"] == pytest.approx(1.0, abs=0.01)


def test_dscr_and_current_ratio():
    assert M.dscr(300000, 150000, 100000)["dscr"] == 1.5
    assert M.current_ratio(100, 50, 50, 100)["current_ratio"] == 2.0


@pytest.mark.parametrize("x,out", [(1234567, "₹12,34,567"), (999, "₹999"), (-150000, "-₹1,50,000"), (100000, "₹1,00,000")])
def test_indian_number_format(x, out):
    assert M.fmt_inr(x) == out


def test_ageing_buckets():
    assert [M.ageing_bucket(d) for d in (0, 5, 20, 45, 90)] == ["not_due", "1-15", "16-30", "31-60", "60+"]
