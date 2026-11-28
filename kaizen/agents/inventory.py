"""Inventory and demand agent: demand forecast, reorder points, stock-out and dead-stock risk (FR-12)."""
from __future__ import annotations

from datetime import date

from .base import AgentContext, AgentOutput, BaseAgent, Finding, fig


class InventoryAgent(BaseAgent):
    name = "inventory_agent"
    area = "inventory"

    def run(self, ctx: AgentContext, task: dict) -> AgentOutput:
        out = AgentOutput(self.name)
        plans = ctx.tools.reorder_plan(ctx.as_of)
        out.tables["reorder_list"] = sorted(
            [{**{k: c.inputs[k] for k in ("sku_id", "name", "lead_time_days")}, **c.output, "calc_id": c.calc_id}
             for c in plans], key=lambda r: ({"high": 0, "medium": 1, "low": 2}[r["stockout_risk"]], r["days_of_cover"]))
        dead_days = ctx.profile.alert_thresholds.get("dead_stock_cover_days", 120)

        for c in plans:
            o = c.output
            if o["stockout_risk"] in ("high", "medium") and o["order_qty"] > 0:
                out_now = o["days_of_cover_on_hand"] < 2
                claim = ("{name} has {cover} of stock cover (on hand plus in transit) against a supplier lead time "
                         "of {lead}, with demand running at {daily} units a day.")
                if out_now:
                    claim = ("{name} is effectively out of stock ({on_hand} on hand, {in_transit} in transit) "
                             "while demand runs at {daily} units a day.")
                conf, reason = "high", "Stock and sales data are fresh and complete"
                if o["zero_stock_days_28d"] > 0 or out_now:
                    conf, reason = "medium", "Recent stock-outs cap observed sales, so true demand is likely higher"
                out.findings.append(Finding(
                    self.name, self.area, "reorder",
                    claim,
                    "Raise a purchase order for {qty} units of {name} by {order_by}; {margin} of margin depends on this order.",
                    [fig(c, "name", "str", source="inputs"), fig(c, "days_of_cover", "days", "cover"),
                     fig(c, "lead_time_days", "days", "lead", source="inputs"), fig(c, "daily_demand", "num1", "daily"),
                     fig(c, "on_hand", "int"), fig(c, "in_transit", "int"),
                     fig(c, "order_qty", "int", "qty"), fig(c, "order_by", "str"), fig(c, "margin_at_risk", "inr", "margin")],
                    impact_key="margin", owner="Ops lead", evidence_ids=list(c.evidence_ids),
                    confidence=conf, confidence_reason=reason, due=date.fromisoformat(o["order_by"]),
                    signals={"risk": o["stockout_risk"], "out_now": out_now,
                             "below_rop": o["on_hand"] + o["in_transit"] <= o["reorder_point"]}))
            elif o["days_of_cover"] > dead_days and o["inventory_value_at_cost"] > 50000:
                out.findings.append(Finding(
                    self.name, self.area, "dead_stock",
                    "{name} has {cover} of cover at current demand, tying up {value} of cash at cost.",
                    "Stop reorders for {name}, bundle it into festive gift sets, or run a clearance offer on one channel.",
                    [fig(c, "name", "str", source="inputs"), fig(c, "days_of_cover", "days", "cover"),
                     fig(c, "inventory_value_at_cost", "inr", "value")],
                    impact_key="value", owner="Ops lead", evidence_ids=list(c.evidence_ids),
                    confidence="high", confidence_reason="Stock level and 28-day sales are both observed"))
        return out
