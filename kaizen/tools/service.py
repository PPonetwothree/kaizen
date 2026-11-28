"""Tool service: the only place numbers are produced.

Each tool queries the warehouse, calls a pure metric function, records an evidence pointer for the
source rows it used and a `calculation` row (formula, inputs, output). Agents receive the calc_id and
must cite it; the critic rejects any figure that does not resolve to one.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from ..config import BusinessProfile
from ..warehouse.db import Warehouse, dumps, new_id
from . import metrics as M

KEPT = ("delivered", "in_transit")
BRIDGE_LABELS = {"discount": "deeper discounts", "cogs": "product cost mix", "fees": "marketplace fees",
                 "shipping": "shipping costs", "return_costs": "returns and RTO", "ad_spend": "ad spend"}


@dataclass
class Calc:
    calc_id: str
    tool: str
    inputs: dict
    output: dict
    evidence_ids: list[str] = field(default_factory=list)


class ToolService:
    def __init__(self, wh: Warehouse, profile: BusinessProfile, run_id: str):
        self.wh = wh
        self.profile = profile
        self.run_id = run_id
        self.calls: list[str] = []
        self._lock = threading.Lock()

    # ---- bookkeeping --------------------------------------------------------
    def record(self, tool: str, formula_key: str, inputs: dict, output: dict, evidence_ids: list[str]) -> Calc:
        calc_id = new_id("calc")
        self.wh.insert_row("calculation", {
            "calc_id": calc_id, "run_id": self.run_id, "tool": tool, "formula": M.FORMULAS[formula_key],
            "inputs": dumps(inputs), "output": dumps(output), "evidence_ids": dumps(evidence_ids),
            "created_at": datetime.now(),
        })
        with self._lock:
            self.calls.append(calc_id)
        return Calc(calc_id, tool, inputs, output, evidence_ids)

    def ev_rows(self, table: str, description: str, **filters: Any) -> str:
        clean = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in filters.items() if v is not None}
        return self.wh.add_evidence("rows", {"table": table, "filters": clean}, description)

    def as_of(self) -> date:
        d = self.wh.scalar("SELECT MAX(date) FROM order_line")
        return pd.Timestamp(d).date() if d is not None else date.today()

    @staticmethod
    def window(as_of: date, days: int, offset_days: int = 0) -> tuple[date, date]:
        end = as_of - timedelta(days=offset_days)
        return end - timedelta(days=days - 1), end

    # ---- pricing & margin ---------------------------------------------------
    def _margin_frame(self, start: date, end: date) -> pd.DataFrame:
        sql = f"""
        WITH s AS (SELECT order_id, any_value(status) AS status FROM shipment GROUP BY order_id),
        o AS (
            SELECT ol.sku_id, ol.channel, ol.qty, ol.gross_price, ol.discount, ol.fees,
                   coalesce(s.status, 'delivered') AS st
            FROM order_line ol LEFT JOIN s USING (order_id)
            WHERE ol.date BETWEEN ? AND ? AND ol.sku_id IS NOT NULL
        ),
        agg AS (
            SELECT sku_id, channel,
                   SUM(CASE WHEN st IN {KEPT} THEN gross_price ELSE 0 END) AS gross_revenue,
                   SUM(CASE WHEN st IN {KEPT} THEN discount ELSE 0 END) AS discount,
                   SUM(CASE WHEN st IN {KEPT} THEN fees ELSE 0 END) AS fees,
                   SUM(CASE WHEN st IN {KEPT} THEN qty ELSE 0 END) AS units,
                   SUM(qty) AS units_ordered,
                   SUM(CASE WHEN st = 'rto' THEN qty ELSE 0 END) AS units_rto,
                   SUM(CASE WHEN st = 'returned' THEN qty ELSE 0 END) AS units_returned
            FROM o GROUP BY sku_id, channel
        ),
        ship AS (
            SELECT sku_id, channel, SUM(ship_cost) AS shipping FROM shipment
            WHERE date BETWEEN ? AND ? GROUP BY sku_id, channel
        ),
        ret AS (
            SELECT r.sku_id, ol.channel, SUM(r.cost) AS return_costs
            FROM return_line r JOIN (SELECT DISTINCT order_id, channel FROM order_line) ol USING (order_id)
            WHERE r.date BETWEEN ? AND ? GROUP BY r.sku_id, ol.channel
        )
        SELECT agg.*, coalesce(ship.shipping, 0) AS shipping, coalesce(ret.return_costs, 0) AS return_costs,
               sku.cogs AS unit_cogs, sku.name
        FROM agg
        LEFT JOIN ship USING (sku_id, channel)
        LEFT JOIN ret USING (sku_id, channel)
        LEFT JOIN sku USING (sku_id)
        """
        df = self.wh.df(sql, [start, end, start, end, start, end])
        if df.empty:
            return df
        df["net_revenue"] = df["gross_revenue"] - df["discount"]
        df["cogs"] = df["units"] * df["unit_cogs"].fillna(0)
        ads = self.wh.df(
            "SELECT sku_id, SUM(spend) AS spend FROM ad_spend WHERE date BETWEEN ? AND ? GROUP BY sku_id", [start, end])
        brand_spend = float(ads.loc[ads["sku_id"].isna(), "spend"].sum())
        sku_spend = ads.dropna(subset=["sku_id"]).set_index("sku_id")["spend"].to_dict()
        total_rev = float(df["net_revenue"].sum()) or 1.0
        sku_rev = df.groupby("sku_id")["net_revenue"].transform("sum")
        df["ad_spend"] = (
            df["sku_id"].map(sku_spend).fillna(0) * (df["net_revenue"] / sku_rev.where(sku_rev > 0, 1))
            + brand_spend * df["net_revenue"] / total_rev
        )
        return df

    def margin_by_sku_channel(self, start: date, end: date) -> list[Calc]:
        df = self._margin_frame(start, end)
        out = []
        ad_ev = self.ev_rows("ad_spend", f"Ad spend {start}..{end}", date_from=start, date_to=end)
        for r in df.itertuples(index=False):
            ev = [
                self.ev_rows("order_line", f"{r.sku_id} orders on {r.channel}, {start}..{end}",
                             sku_id=r.sku_id, channel=r.channel, date_from=start, date_to=end),
                self.ev_rows("return_line", f"{r.sku_id} returns/RTO {start}..{end}", sku_id=r.sku_id, date_from=start, date_to=end),
                ad_ev,
            ]
            res = M.contribution_margin(r.net_revenue, r.cogs, r.fees, r.shipping, r.return_costs, r.ad_spend)
            res.update({"units": int(r.units), "units_ordered": int(r.units_ordered),
                        "rto_rate_pct": round(M.safe_div(r.units_rto, r.units_ordered) * 100, 1),
                        "discount_pct": round(M.safe_div(r.discount, r.gross_revenue) * 100, 1),
                        "cm_loss": round(max(0.0, -res["cm"]), 2)})
            out.append(self.record("margin_by_sku_channel", "contribution_margin",
                                   {"sku_id": r.sku_id, "name": r.name, "channel": r.channel,
                                    "start": start, "end": end, "window_days": (end - start).days + 1}, res, ev))
        return out

    def _totals(self, start: date, end: date) -> dict:
        df = self._margin_frame(start, end)
        keys = ("gross_revenue", "discount", "cogs", "fees", "shipping", "return_costs", "ad_spend")
        return {k: round(float(df[k].sum()), 2) if not df.empty else 0.0 for k in keys}

    def margin_bridge(self, as_of: date, days: int = 28) -> Calc:
        cs, ce = self.window(as_of, days)
        ps, pe = self.window(as_of, days, offset_days=days)
        prev, curr = self._totals(ps, pe), self._totals(cs, ce)
        res = M.margin_bridge(prev, curr)
        res["cm_curr"] = round(curr["gross_revenue"] - sum(curr[k] for k in M.COST_LINES), 2)
        res["cm_prev"] = round(prev["gross_revenue"] - sum(prev[k] for k in M.COST_LINES), 2)
        res["cm_change"] = round(res["cm_curr"] - res["cm_prev"], 2)
        res["net_revenue_curr"] = round(curr["gross_revenue"] - curr["discount"], 2)
        res["cm_drop_inr"] = round(max(0.0, -res["delta_pp_total"]) / 100 * curr["gross_revenue"], 2)
        res["biggest_drag_label"] = BRIDGE_LABELS[res["biggest_drag"]]
        res["direction"] = "fell" if res["delta_pp_total"] < 0 else "rose"
        res["cm_pct_net_curr"] = round(M.safe_div(res["cm_curr"], res["net_revenue_curr"]) * 100, 1)
        ev = [self.ev_rows("order_line", f"All orders {ps}..{ce}", date_from=ps, date_to=ce),
              self.ev_rows("ad_spend", f"Ad spend {ps}..{ce}", date_from=ps, date_to=ce),
              self.ev_rows("return_line", f"Returns {ps}..{ce}", date_from=ps, date_to=ce)]
        return self.record("margin_bridge", "margin_bridge",
                           {"prev_window": [ps, pe], "curr_window": [cs, ce], "prev": prev, "curr": curr,
                            "window_days": days, "target_cm_pct": self.profile.target_cm_pct}, res, ev)

    def sku_daily(self, sku_id: str, start: date, end: date) -> pd.DataFrame:
        return self.wh.df("""
            SELECT date, SUM(qty) AS units, SUM(gross_price - discount) / NULLIF(SUM(qty), 0) AS net_unit_price
            FROM order_line WHERE sku_id = ? AND date BETWEEN ? AND ? GROUP BY date ORDER BY date
        """, [sku_id, start, end])

    def price_scenario(self, sku_id: str, price_change_pct: float, as_of: date,
                       volume_change_pct: float | None = None) -> Calc:
        s, e = self.window(as_of, 28)
        rows = [c for c in self.margin_by_sku_channel(s, e) if c.inputs["sku_id"] == sku_id]
        units = sum(c.output["units"] for c in rows)
        net = sum(c.output["net_revenue"] for c in rows)
        var_cost = sum(c.output["cogs"] + c.output["fees"] + c.output["shipping"] + c.output["return_costs"] for c in rows)
        hist = self.sku_daily(sku_id, *self.window(as_of, 180))
        el = M.price_elasticity(hist["net_unit_price"].fillna(0).tolist(), hist["units"].tolist())
        net_price = M.safe_div(net, units)
        res = M.price_scenario(net_price, units, M.safe_div(var_cost, units), price_change_pct,
                               elasticity=el["elasticity"], volume_change_pct=volume_change_pct)
        res.update({"elasticity": el["elasticity"], "elasticity_r2": el["r2"], "elasticity_method": el["method"],
                    "price_change_label": f"{price_change_pct:+.1f}%"})
        ev = [self.ev_rows("order_line", f"{sku_id} daily orders (elasticity, 180d)", sku_id=sku_id,
                           date_from=as_of - timedelta(days=179), date_to=as_of)]
        for c in rows:
            ev.extend(c.evidence_ids[:1])
        return self.record("price_scenario", "price_scenario",
                           {"sku_id": sku_id, "name": self.wh.scalar("SELECT name FROM sku WHERE sku_id = ?", [sku_id]) or sku_id,
                            "price_change_pct": price_change_pct,
                            "assumed_volume_change_pct": volume_change_pct, "window": [s, e]}, res, ev)

    # ---- market -------------------------------------------------------------
    def competitor_moves(self, start: date, end: date) -> list[Calc]:
        df = self.wh.df("SELECT * FROM market_event WHERE date BETWEEN ? AND ? ORDER BY date", [start, end])
        out = []
        for r in df.itertuples(index=False):
            ev = [self.ev_rows("market_event", f"{r.competitor} {r.type} on {r.date}", event_id=r.event_id)]
            if r.url:
                ev.append(self.wh.add_evidence("url", {"url": r.url}, f"{r.competitor}: {r.detail}"))
            res = {"competitor": r.competitor, "type": r.type, "product": r.product, "our_sku_id": r.our_sku_id,
                   "detail": r.detail, "date": pd.Timestamp(r.date).date().isoformat(),
                   "price_old": None if pd.isna(r.price_old) else float(r.price_old),
                   "price_new": None if pd.isna(r.price_new) else float(r.price_new),
                   "price_change_pct": None, "relevance": r.relevance}
            if r.type == "price" and res["price_old"] and res["price_new"] is not None:
                res["price_change_pct"] = M.pct_change(r.price_old, r.price_new)
            out.append(self.record("competitor_moves", "competitor_price_move",
                                   {"event_id": r.event_id, "window": [start, end]}, res, ev))
        return out

    def our_price(self, sku_id: str, as_of: date) -> Calc:
        s, e = self.window(as_of, 28)
        df = self.sku_daily(sku_id, s, e)
        units = float(df["units"].sum())
        net = float((df["units"] * df["net_unit_price"].fillna(0)).sum())
        mrp = self.wh.scalar("SELECT mrp FROM sku WHERE sku_id = ?", [sku_id]) or 0.0
        res = {"avg_net_price": round(M.safe_div(net, units), 2), "mrp": float(mrp),
               "net_revenue_28d": round(net, 2), "units_28d": int(units)}
        ev = [self.ev_rows("order_line", f"{sku_id} orders {s}..{e}", sku_id=sku_id, date_from=s, date_to=e)]
        return self.record("our_price", "contribution_margin", {"sku_id": sku_id, "window": [s, e]}, res, ev)

    def revenue_at_risk(self, sku_id: str, as_of: date, share_at_risk: float = 0.10) -> Calc:
        ours = self.our_price(sku_id, as_of)
        res = {"net_revenue_28d": ours.output["net_revenue_28d"], "share_at_risk_pct": share_at_risk * 100,
               "revenue_at_risk_28d": round(ours.output["net_revenue_28d"] * share_at_risk, 2),
               "avg_net_price": ours.output["avg_net_price"]}
        return self.record("revenue_at_risk", "revenue_at_risk",
                           {"sku_id": sku_id, "share_at_risk": share_at_risk, "our_price_calc": ours.calc_id},
                           res, ours.evidence_ids)

    # ---- inventory ----------------------------------------------------------
    def reorder_plan(self, as_of: date) -> list[Calc]:
        snap_date = self.wh.scalar("SELECT MAX(date) FROM inventory_snapshot WHERE date <= ?", [as_of])
        if snap_date is None:
            return []
        snap = self.wh.df("""
            SELECT i.sku_id, SUM(on_hand) AS on_hand, SUM(in_transit) AS in_transit, MAX(lead_time_days) AS lead_time,
                   any_value(s.name) AS name, any_value(s.cogs) AS cogs, any_value(s.mrp) AS mrp
            FROM inventory_snapshot i LEFT JOIN sku s USING (sku_id)
            WHERE i.date = ? GROUP BY i.sku_id ORDER BY i.sku_id
        """, [snap_date])
        s28, e28 = self.window(as_of, 28)
        sales = self.wh.df("""
            SELECT sku_id, date, SUM(qty) AS units, SUM(gross_price - discount) AS net FROM order_line
            WHERE date BETWEEN ? AND ? AND sku_id IS NOT NULL GROUP BY sku_id, date
        """, [s28, e28])
        stockout_days = self.wh.df("""
            SELECT sku_id, COUNT(DISTINCT date) AS zero_days FROM inventory_snapshot
            WHERE date BETWEEN ? AND ? AND on_hand <= 0 GROUP BY sku_id
        """, [s28, e28]).set_index("sku_id")["zero_days"].to_dict()
        days = list(pd.date_range(s28, e28, freq="D").date)
        if not sales.empty:
            sales["date"] = pd.to_datetime(sales["date"]).dt.date
        out = []
        for r in snap.itertuples(index=False):
            series = [0.0] * len(days)
            if not sales.empty:
                ser = sales[sales["sku_id"] == r.sku_id]
                series = ser.set_index("date")["units"].reindex(days).fillna(0).tolist()
            fc = M.demand_forecast(series)
            lead = self.profile.lead_time(r.sku_id, int(r.lead_time) if pd.notna(r.lead_time) else None)
            plan = M.reorder_plan(r.on_hand, r.in_transit, fc["daily_demand"], fc["sd"], lead,
                                  self.profile.review_period_days, self.profile.service_level_z)
            sku_sales = sales[sales["sku_id"] == r.sku_id] if not sales.empty else sales
            units28 = float(sku_sales["units"].sum()) if not sku_sales.empty else 0.0
            avg_price = (float(sku_sales["net"].sum()) / units28) if units28 else float(r.mrp or 0) * 0.85
            unit_margin = avg_price - float(r.cogs or 0)
            plan.update({
                "order_by": (as_of + timedelta(days=int(plan["days_until_order"]))).isoformat(),
                "order_value_at_cost": round(plan["order_qty"] * float(r.cogs or 0), 2),
                "inventory_value_at_cost": round(float(r.on_hand) * float(r.cogs or 0), 2),
                "lost_margin_if_stockout": round(plan["expected_stockout_days"] * fc["daily_demand"] * unit_margin, 2),
                "margin_at_risk": round(plan["uncovered_days"] * fc["daily_demand"] * unit_margin, 2),
                "unit_margin": round(unit_margin, 2), "avg_net_price_28d": round(avg_price, 2),
                "zero_stock_days_28d": int(stockout_days.get(r.sku_id, 0)),
                "mean_7d": fc["mean_7d"], "mean_28d": fc["mean_28d"],
            })
            ev = [self.ev_rows("inventory_snapshot", f"{r.sku_id} stock on {snap_date}", sku_id=r.sku_id,
                               date_from=snap_date, date_to=snap_date),
                  self.ev_rows("order_line", f"{r.sku_id} sales {s28}..{e28}", sku_id=r.sku_id, date_from=s28, date_to=e28)]
            out.append(self.record("reorder_plan", "reorder_plan",
                                   {"sku_id": r.sku_id, "name": r.name, "as_of": as_of, "snapshot_date": snap_date,
                                    "lead_time_days": lead, "review_days": self.profile.review_period_days,
                                    "service_z": self.profile.service_level_z, "unit_cogs": r.cogs}, plan, ev))
        return out

    # ---- cash ---------------------------------------------------------------
    def cash_balance(self, as_of: date) -> Calc:
        bal = float(self.wh.scalar(
            "SELECT COALESCE(SUM(amount), 0) FROM cash_txn WHERE status = 'paid' AND date <= ?", [as_of]))
        ev = [self.ev_rows("cash_txn", f"Paid bank transactions to {as_of}", status="paid", date_to=as_of)]
        return self.record("cash_balance", "cash_forecast", {"as_of": as_of}, {"cash_balance": round(bal, 2)}, ev)

    def receivables_ageing(self, as_of: date) -> Calc:
        df = self.wh.df("SELECT * FROM cash_txn WHERE status = 'pending' AND amount > 0")
        buckets: dict[str, float] = {}
        overdue_items = []
        for r in df.itertuples(index=False):
            dpd = (as_of - pd.Timestamp(r.due_date).date()).days
            b = M.ageing_bucket(dpd)
            buckets[b] = buckets.get(b, 0.0) + float(r.amount)
            if dpd > 0:
                overdue_items.append({"txn_id": r.txn_id, "counterparty": r.counterparty, "amount": round(float(r.amount), 2),
                                      "due_date": pd.Timestamp(r.due_date).date(), "days_past_due": dpd})
        overdue_items.sort(key=lambda x: -x["amount"])
        res = {"total_receivables": round(float(df["amount"].sum()) if not df.empty else 0.0, 2),
               "overdue_total": round(sum(i["amount"] for i in overdue_items), 2),
               "buckets": {k: round(v, 2) for k, v in buckets.items()}, "overdue_items": overdue_items[:10],
               "top_overdue_counterparty": overdue_items[0]["counterparty"] if overdue_items else "",
               "top_overdue_amount": overdue_items[0]["amount"] if overdue_items else 0.0,
               "top_overdue_days": overdue_items[0]["days_past_due"] if overdue_items else 0}
        ev = [self.ev_rows("cash_txn", "Pending receivables", status="pending", type="settlement")]
        return self.record("receivables_ageing", "receivables_ageing", {"as_of": as_of}, res, ev)

    def planned_purchases(self, as_of: date) -> list[dict]:
        """POs the inventory plan says to raise now, paid on supplier terms (arrival + 30 days)."""
        out = []
        for c in self.reorder_plan(as_of):
            o = c.output
            if o["stockout_risk"] in ("high", "medium") and o["order_qty"] > 0:
                pay = date.fromisoformat(o["order_by"]) + timedelta(days=int(o["lead_time_days"]) + 30)
                out.append({"sku_id": c.inputs["sku_id"], "amount": o["order_value_at_cost"], "pay_date": pay,
                            "calc_id": c.calc_id})
        return out

    def cash_forecast(self, as_of: date, weeks: int = 13, planned_purchases: list[dict] | None = None) -> Calc:
        opening = self.cash_balance(as_of)
        pend = self.wh.df("SELECT * FROM cash_txn WHERE status = 'pending'")
        week_starts = [as_of + timedelta(days=1 + 7 * i) for i in range(weeks)]

        def week_of(d: date) -> int | None:
            if d <= as_of:
                return 0
            idx = (d - week_starts[0]).days // 7
            return idx if idx < weeks else None

        sched_in = [0.0] * weeks
        sched_out = [0.0] * weeks
        for r in pend.itertuples(index=False):
            due = pd.Timestamp(r.due_date).date()
            w = week_of(due)
            if w is None:
                continue
            if r.amount > 0:
                if due > as_of:              # overdue receivables are excluded (upside, listed to chase)
                    sched_in[w] += float(r.amount)
            else:
                sched_out[w] += -float(r.amount)

        # projected collections from future sales: trailing 28d net payable revenue by channel, after channel lag
        s28, e28 = self.window(as_of, 28)
        df = self._margin_frame(s28, e28)
        weekly_net = (df.groupby("channel").apply(lambda g: float((g["net_revenue"] - g["fees"]).sum()), include_groups=False) / 4.0
                      ).to_dict() if not df.empty else {}
        lag_weeks = {"shopify": 0, "amazon": 3, "flipkart": 4}
        proj_in = [0.0] * weeks
        for ch, amt in weekly_net.items():
            for w in range(lag_weeks.get(ch, 2), weeks):
                proj_in[w] += amt

        # recurring outflows from the last 90 days of history
        hist = self.wh.df("""
            SELECT type, SUM(-amount) AS total FROM cash_txn
            WHERE status = 'paid' AND amount < 0 AND date > ? AND date <= ? GROUP BY type
        """, [as_of - timedelta(days=90), as_of]).set_index("type")["total"].to_dict()
        monthly = {k: hist.get(k, 0.0) / 3.0 for k in ("salary", "rent", "emi", "gst")}
        hist28 = self.wh.df("""
            SELECT type, SUM(-amount) AS total FROM cash_txn
            WHERE status = 'paid' AND amount < 0 AND date > ? AND date <= ? GROUP BY type
        """, [as_of - timedelta(days=28), as_of]).set_index("type")["total"].to_dict()
        weekly_var = {k: hist28.get(k, 0.0) / 4.0 for k in ("ads", "logistics")}
        recurring = [0.0] * weeks
        for w, ws in enumerate(week_starts):
            days_in = [ws + timedelta(days=i) for i in range(7)]
            for k, day in (("salary", 1), ("rent", 5), ("emi", 10), ("gst", 20)):
                if any(d.day == day for d in days_in):
                    recurring[w] += monthly[k]
            recurring[w] += sum(weekly_var.values())
        purchases = [0.0] * weeks
        for p in planned_purchases or []:
            w = week_of(p["pay_date"])
            if w is not None and w >= 0:
                purchases[w] += p["amount"]

        inflows = [a + b for a, b in zip(sched_in, proj_in)]
        outflows = [a + b + c for a, b, c in zip(sched_out, recurring, purchases)]
        res = M.cash_forecast(opening.output["cash_balance"], inflows, outflows)
        res.update({
            "week_starts": week_starts, "scheduled_inflows": [round(x, 2) for x in sched_in],
            "projected_collections": [round(x, 2) for x in proj_in], "scheduled_outflows": [round(x, 2) for x in sched_out],
            "recurring_outflows": [round(x, 2) for x in recurring], "planned_purchases": [round(x, 2) for x in purchases],
            "total_inflows": round(sum(inflows), 2), "total_outflows": round(sum(outflows), 2),
        })
        buffer = sum(monthly[k] for k in ("salary", "rent", "emi"))
        res["buffer_target"] = round(buffer, 2)
        res["buffer_shortfall"] = round(max(0.0, buffer - res["min_balance"]), 2)
        res["planned_purchases_total"] = round(sum(purchases), 2)
        ev = opening.evidence_ids + [
            self.ev_rows("cash_txn", "Pending receivables and payables", status="pending"),
            self.ev_rows("cash_txn", f"Recurring outflows {as_of - timedelta(days=90)}..{as_of}",
                         status="paid", date_from=as_of - timedelta(days=90), date_to=as_of),
        ]
        return self.record("cash_forecast", "cash_forecast",
                           {"as_of": as_of, "weeks": weeks, "opening_calc": opening.calc_id,
                            "monthly_fixed": {k: round(v, 2) for k, v in monthly.items()},
                            "weekly_variable": {k: round(v, 2) for k, v in weekly_var.items()},
                            "channel_lag_weeks": lag_weeks, "planned_purchase_count": len(planned_purchases or [])},
                           res, ev)

    def loan_readiness(self, as_of: date) -> list[Calc]:
        s, e = self.window(as_of, 28)
        t = self._totals(s, e)
        cm_month = (t["gross_revenue"] - sum(t[k] for k in M.COST_LINES)) * 30 / 28
        hist = self.wh.df("""
            SELECT type, SUM(-amount) AS total FROM cash_txn WHERE status='paid' AND amount < 0 AND date > ? AND date <= ?
            GROUP BY type""", [as_of - timedelta(days=90), as_of]).set_index("type")["total"].to_dict()
        fixed = (hist.get("salary", 0) + hist.get("rent", 0)) / 3
        emi = hist.get("emi", 0) / 3 or sum(c.get("emi_inr", 0) for c in self.profile.credit_lines)
        ev_cash = self.ev_rows("cash_txn", "Paid outflows, last 90 days", status="paid",
                               date_from=as_of - timedelta(days=90), date_to=as_of)
        ev_ord = self.ev_rows("order_line", f"Orders {s}..{e}", date_from=s, date_to=e)
        d = self.record("dscr", "dscr", {"window": [s, e], "totals_28d": t},
                        M.dscr(cm_month, fixed, emi), [ev_cash, ev_ord])
        cash = self.cash_balance(as_of).output["cash_balance"]
        rec = float(self.wh.scalar("SELECT COALESCE(SUM(amount),0) FROM cash_txn WHERE status='pending' AND amount > 0"))
        pay = float(self.wh.scalar("SELECT COALESCE(SUM(-amount),0) FROM cash_txn WHERE status='pending' AND amount < 0"))
        snap = self.wh.scalar("SELECT MAX(date) FROM inventory_snapshot WHERE date <= ?", [as_of])
        inv = float(self.wh.scalar("""SELECT COALESCE(SUM(i.on_hand * s.cogs), 0) FROM inventory_snapshot i
                                      JOIN sku s USING (sku_id) WHERE i.date = ?""", [snap]) or 0)
        ev_pend = self.ev_rows("cash_txn", "Pending receivables and payables", status="pending")
        ev_inv = self.ev_rows("inventory_snapshot", f"Stock on {snap}", date_from=snap, date_to=snap)
        c = self.record("current_ratio", "current_ratio", {"as_of": as_of, "snapshot_date": snap},
                        M.current_ratio(cash, rec, inv, pay), [ev_pend, ev_inv])
        return [d, c]
