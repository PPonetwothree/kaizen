"""Pure metric functions. No I/O, no LLM: agents never do arithmetic in text (PRD guardrail).

Each function documents its formula; `FORMULAS` is what the evidence drawer shows the founder.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

FORMULAS = {
    "contribution_margin": "CM = net_revenue - cogs - fees - shipping - return_costs - ad_spend; CM% = CM / net_revenue x 100",
    "margin_bridge": "For each cost line: delta_pp = (line_prev / rev_prev - line_curr / rev_curr) x 100; sum of deltas = CM%_curr - CM%_prev",
    "price_elasticity": "OLS of ln(daily units) on ln(daily net unit price); elasticity = slope (clamped to [-3, -0.3])",
    "price_scenario": "new_units = units x (1 + volume_change); CM/unit = net_price - unit_variable_cost; impact = new_units x new CM/unit - units x old CM/unit",
    "demand_forecast": "daily_demand = 0.6 x mean(last 7 days) + 0.4 x mean(last 28 days); sd = std(last 28 days)",
    "reorder_point": "ROP = daily_demand x lead_time + z x sd x sqrt(lead_time)",
    "reorder_plan": "order_qty = max(0, daily_demand x (lead_time + review_days) + safety_stock - (on_hand + in_transit)); "
                    "days_of_cover = (on_hand + in_transit) / daily_demand; order_by = as_of + max(0, days_of_cover - lead_time - safety_days); "
                    "margin_at_risk = max(0, lead_time + review_days - days_of_cover) x daily_demand x unit_margin, "
                    "unit_margin = avg net price (28d) - COGS; out of stock now => at least 7 stock-out days",
    "cash_forecast": "balance_w = balance_(w-1) + scheduled_inflows_w + projected_collections_w - scheduled_outflows_w - recurring_outflows_w; "
                     "runway = first week balance < 0",
    "receivables_ageing": "days_past_due = as_of - due_date for pending inflows; bucketed 0 / 1-15 / 16-30 / 31-60 / 60+",
    "dscr": "DSCR = (trailing monthly CM - fixed costs excl. EMI) / monthly debt service",
    "current_ratio": "current_ratio = (cash + receivables + inventory at cost) / payables",
    "competitor_price_move": "price_change_pct = (price_new - price_old) / price_old x 100",
    "revenue_at_risk": "revenue_at_risk = our_net_revenue_28d x share_at_risk (assumption, default 10%)",
}


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def contribution_margin(net_revenue: float, cogs: float, fees: float, shipping: float,
                        return_costs: float, ad_spend: float) -> dict:
    cm = net_revenue - cogs - fees - shipping - return_costs - ad_spend
    return {"net_revenue": round(net_revenue, 2), "cogs": round(cogs, 2), "fees": round(fees, 2),
            "shipping": round(shipping, 2), "return_costs": round(return_costs, 2), "ad_spend": round(ad_spend, 2),
            "cm": round(cm, 2), "cm_pct": round(safe_div(cm, net_revenue) * 100, 1)}


COST_LINES = ("discount", "cogs", "fees", "shipping", "return_costs", "ad_spend")


def margin_bridge(prev: dict, curr: dict) -> dict:
    """Decompose the change in CM% of gross revenue into cost-line contributions (percentage points).

    prev / curr: {"gross_revenue", "discount", "cogs", "fees", "shipping", "return_costs", "ad_spend"}.
    CM here is measured on gross revenue so that discounting shows as its own line.
    """
    def cm_pct(p: dict) -> float:
        g = p["gross_revenue"]
        return safe_div(g - sum(p[k] for k in COST_LINES), g) * 100

    out = {"cm_pct_prev": round(cm_pct(prev), 2), "cm_pct_curr": round(cm_pct(curr), 2)}
    for k in COST_LINES:
        out[f"delta_pp_{k}"] = round((safe_div(prev[k], prev["gross_revenue"]) - safe_div(curr[k], curr["gross_revenue"])) * 100, 2)
    out["delta_pp_total"] = round(out["cm_pct_curr"] - out["cm_pct_prev"], 2)
    worst = min(COST_LINES, key=lambda k: out[f"delta_pp_{k}"])
    out["biggest_drag"] = worst
    out["biggest_drag_pp"] = out[f"delta_pp_{worst}"]
    return out


def price_elasticity(prices: Sequence[float], units: Sequence[float]) -> dict:
    p = np.asarray(prices, dtype=float)
    q = np.asarray(units, dtype=float)
    mask = (p > 0) & (q > 0)
    p, q = p[mask], q[mask]
    if len(p) < 10 or np.std(np.log(p)) < 1e-3:
        return {"elasticity": -1.2, "r2": 0.0, "n": int(len(p)), "method": "default (insufficient price variation)"}
    x, y = np.log(p), np.log(q)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    e = float(np.clip(slope, -3.0, -0.3))
    return {"elasticity": round(e, 2), "r2": round(1 - ss_res / ss_tot, 2), "n": int(len(p)), "method": "log-log OLS"}


def price_scenario(net_price: float, units_28d: float, unit_variable_cost: float, price_change_pct: float,
                   elasticity: float | None = None, volume_change_pct: float | None = None) -> dict:
    """Margin impact of a price change over a 28-day window. Variable cost per unit excludes ads."""
    if volume_change_pct is None:
        volume_change_pct = (elasticity if elasticity is not None else -1.2) * price_change_pct
    new_price = net_price * (1 + price_change_pct / 100)
    new_units = units_28d * (1 + volume_change_pct / 100)
    old_cm = units_28d * (net_price - unit_variable_cost)
    new_cm = new_units * (new_price - unit_variable_cost)
    breakeven = (safe_div(old_cm, new_price - unit_variable_cost) / units_28d - 1) * 100 if units_28d else 0.0
    return {"net_price": round(net_price, 2), "new_net_price": round(new_price, 2),
            "units_28d": round(units_28d, 0), "new_units_28d": round(new_units, 0),
            "price_change_pct": round(price_change_pct, 1), "volume_change_pct": round(volume_change_pct, 1),
            "cm_28d": round(old_cm, 2), "new_cm_28d": round(new_cm, 2), "cm_impact_28d": round(new_cm - old_cm, 2),
            "breakeven_volume_change_pct": round(breakeven, 1),
            "max_volume_drop_pct": round(max(0.0, -breakeven), 1),
            "min_volume_rise_pct": round(max(0.0, breakeven), 1)}


def demand_forecast(daily_units: Sequence[float]) -> dict:
    s = np.asarray(daily_units, dtype=float)
    last7 = s[-7:] if len(s) else np.zeros(1)
    last28 = s[-28:] if len(s) else np.zeros(1)
    daily = 0.6 * float(last7.mean()) + 0.4 * float(last28.mean())
    return {"daily_demand": round(daily, 2), "sd": round(float(last28.std(ddof=0)), 2),
            "mean_7d": round(float(last7.mean()), 2), "mean_28d": round(float(last28.mean()), 2)}


def reorder_point(daily_demand: float, sd: float, lead_time: float, z: float = 1.65) -> dict:
    safety = z * sd * math.sqrt(max(lead_time, 0))
    return {"safety_stock": round(safety, 0), "reorder_point": round(daily_demand * lead_time + safety, 0)}


def reorder_plan(on_hand: float, in_transit: float, daily_demand: float, sd: float, lead_time: int,
                 review_days: int = 30, z: float = 1.65) -> dict:
    rop = reorder_point(daily_demand, sd, lead_time, z)
    position = on_hand + in_transit
    cover_total = safe_div(position, daily_demand) if daily_demand > 0 else 9999.0
    cover_on_hand = safe_div(on_hand, daily_demand) if daily_demand > 0 else 9999.0
    target = daily_demand * (lead_time + review_days) + rop["safety_stock"]
    qty = max(0.0, target - position)
    safety_days = safe_div(rop["safety_stock"], daily_demand) if daily_demand > 0 else 0.0
    days_until_order = max(0.0, cover_total - lead_time - safety_days)
    if cover_total < lead_time or cover_on_hand < 2:
        risk = "high"
    elif cover_total < lead_time + safety_days + 7:
        risk = "medium"
    else:
        risk = "low"
    stockout_days = max(0.0, lead_time - cover_total) if daily_demand > 0 else 0.0
    if daily_demand > 0 and cover_on_hand < 2:
        stockout_days = max(stockout_days, float(min(lead_time, 7)))   # out now; assume >= 1 week until stock lands
    uncovered_days = max(0.0, lead_time + review_days - cover_total) if daily_demand > 0 else 0.0
    return {"on_hand": int(on_hand), "in_transit": int(in_transit), "daily_demand": round(daily_demand, 2),
            "lead_time_days": int(lead_time), "safety_stock": rop["safety_stock"], "reorder_point": rop["reorder_point"],
            "days_of_cover": round(cover_total, 1), "days_of_cover_on_hand": round(cover_on_hand, 1),
            "order_qty": int(round(qty)), "days_until_order": round(days_until_order, 0),
            "stockout_risk": risk, "expected_stockout_days": round(stockout_days, 0),
            "uncovered_days": round(uncovered_days, 0)}


def cash_forecast(opening_balance: float, weekly_inflows: Sequence[float], weekly_outflows: Sequence[float]) -> dict:
    """weekly_outflows are positive numbers (money leaving)."""
    bal = opening_balance
    balances = []
    runway = None
    for w, (i, o) in enumerate(zip(weekly_inflows, weekly_outflows), start=1):
        bal = bal + i - o
        balances.append(round(bal, 2))
        if runway is None and bal < 0:
            runway = w
    weeks = len(balances)
    min_bal = min(balances) if balances else opening_balance
    return {"opening_balance": round(opening_balance, 2), "balances": balances,
            "min_balance": round(min_bal, 2), "min_balance_week": (balances.index(min_bal) + 1) if balances else 0,
            "closing_balance": balances[-1] if balances else round(opening_balance, 2),
            "runway_weeks": float(runway - 1) if runway else float(weeks), "runs_out": runway is not None,
            "horizon_weeks": weeks}


def ageing_bucket(days_past_due: int) -> str:
    if days_past_due <= 0:
        return "not_due"
    if days_past_due <= 15:
        return "1-15"
    if days_past_due <= 30:
        return "16-30"
    if days_past_due <= 60:
        return "31-60"
    return "60+"


def dscr(monthly_cm: float, monthly_fixed_ex_emi: float, monthly_debt_service: float) -> dict:
    cfads = monthly_cm - monthly_fixed_ex_emi
    return {"cfads_monthly": round(cfads, 2), "debt_service_monthly": round(monthly_debt_service, 2),
            "dscr": round(safe_div(cfads, monthly_debt_service), 2), "benchmark": 1.25}


def current_ratio(cash: float, receivables: float, inventory_at_cost: float, payables: float) -> dict:
    return {"cash": round(cash, 2), "receivables": round(receivables, 2), "inventory_at_cost": round(inventory_at_cost, 2),
            "payables": round(payables, 2), "current_ratio": round(safe_div(cash + receivables + inventory_at_cost, payables), 2)}


def pct_change(old: float, new: float) -> float:
    return round(safe_div(new - old, old) * 100, 1)


# ---- display formatting shared by agents and the critic --------------------------------------
def fmt_inr(x: float) -> str:
    """Indian digit grouping, no decimals: 1234567 -> ₹12,34,567."""
    neg = x < 0
    n = str(int(round(abs(x))))
    if len(n) > 3:
        head, tail = n[:-3], n[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        n = ",".join(groups) + "," + tail
    return ("-₹" if neg else "₹") + n


def fmt_lakh(x: float) -> str:
    return f"{'-' if x < 0 else ''}₹{abs(x) / 1e5:.1f} L"


def fmt(value, kind: str) -> str:
    if kind == "inr":
        return fmt_inr(value)
    if kind == "lakh":
        return fmt_lakh(value)
    if kind == "pct":
        return f"{value:.1f}%"
    if kind == "pp":
        return f"{value:+.1f} pp"
    if kind == "int":
        return f"{int(round(value)):,}"
    if kind == "num1":
        return f"{value:.1f}"
    if kind == "num2":
        return f"{value:.2f}"
    if kind == "weeks":
        return f"{value:.0f} weeks"
    if kind == "days":
        return f"{value:.0f} days"
    return str(value)


@dataclass
class Figure:
    """One number shown to the user, bound to the calculation that produced it."""
    key: str
    value: float | str
    fmt: str
    calc_id: str
    field: str            # "output.<key>" or "inputs.<key>"

    @property
    def display(self) -> str:
        return fmt(self.value, self.fmt) if not isinstance(self.value, str) else self.value

    def to_dict(self) -> dict:
        return {"key": self.key, "value": self.value, "fmt": self.fmt, "calc_id": self.calc_id,
                "field": self.field, "display": self.display}
