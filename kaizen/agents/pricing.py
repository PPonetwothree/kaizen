"""Pricing and margin agent: contribution margin by SKU x channel, month-on-month bridge, price scenarios."""
from __future__ import annotations

from datetime import timedelta

from .base import AgentContext, AgentOutput, BaseAgent, Finding, fig


class PricingAgent(BaseAgent):
    name = "pricing_agent"
    area = "pricing"

    def run(self, ctx: AgentContext, task: dict) -> AgentOutput:
        out = AgentOutput(self.name)
        t, as_of = ctx.tools, ctx.as_of
        params = task.get("params", {})

        # 1. Month-on-month margin bridge (price/discount, ad cost, returns, COGS, fees, shipping)
        b = t.margin_bridge(as_of)
        out.tables["margin_bridge"] = [{"line": k.replace("delta_pp_", ""), "delta_pp": v, "calc_id": b.calc_id}
                                       for k, v in b.output.items() if k.startswith("delta_pp_")]
        if b.output["delta_pp_total"] < 0 or task.get("mode") == "question":
            claim = ("Contribution margin {direction} from {cm_prev_pct} to {cm_curr_pct} of gross revenue ({delta}) "
                     "over the last {window} days versus the {window} days before. The biggest drag was "
                     "{drag_label} ({drag_pp})")
            figs = [fig(b, "direction", "str"), fig(b, "cm_pct_prev", "pct", "cm_prev_pct"),
                    fig(b, "cm_pct_curr", "pct", "cm_curr_pct"), fig(b, "delta_pp_total", "pp", "delta"),
                    fig(b, "window_days", "int", "window", source="inputs"),
                    fig(b, "biggest_drag_label", "str", "drag_label"), fig(b, "biggest_drag_pp", "pp", "drag_pp"),
                    fig(b, "cm_drop_inr", "inr", "impact"), fig(b, "target_cm_pct", "pct", "target", source="inputs")]
            if b.output["biggest_drag"] != "ad_spend":
                claim += ", followed by ad spend ({ads_pp})"
                figs.append(fig(b, "delta_pp_ad_spend", "pp", "ads_pp"))
            out.findings.append(Finding(
                self.name, self.area, "margin_bridge", claim + ".",
                "Cap festive discounts on the worst-margin SKUs and review Meta bids to bring CM back towards the "
                "{target} target; the drop is worth {impact} over the window.",
                figs, impact_key="impact", owner="Growth lead", evidence_ids=list(b.evidence_ids)))

        # 2. SKU x channel combinations that lose money
        s, e = t.window(as_of, 28)
        rows = t.margin_by_sku_channel(s, e)
        out.tables["margin_by_sku_channel"] = [{**c.inputs, **c.output, "calc_id": c.calc_id} for c in rows]
        losers = sorted([c for c in rows if c.output["cm"] < 0 and c.output["net_revenue"] > 15000],
                        key=lambda c: c.output["cm"])[:3]
        for c in losers:
            out.findings.append(Finding(
                self.name, self.area, "negative_cm",
                "{name} on {channel} lost {loss} in contribution margin over the last {window} days "
                "(CM {cm_pct} of net revenue), with a {disc} average discount and {rto} of units returned to origin.",
                "Cut the {channel} discount on {name}, push prepaid over COD, and trim its ad spend until CM turns positive.",
                [fig(c, "name", "str", source="inputs"), fig(c, "channel", "str", source="inputs"),
                 fig(c, "cm_loss", "inr", "loss"), fig(c, "window_days", "int", "window", source="inputs"),
                 fig(c, "cm_pct", "pct"), fig(c, "discount_pct", "pct", "disc"), fig(c, "rto_rate_pct", "pct", "rto")],
                impact_key="loss", owner="Growth lead", evidence_ids=list(c.evidence_ids)))

        # 3. Price-change scenario (question mode; FR-14)
        sku_id, pct = params.get("sku_id"), params.get("price_change_pct")
        if sku_id and pct is not None:
            sc = t.price_scenario(sku_id, float(pct), as_of, params.get("volume_change_pct"))
            weak = sc.output["elasticity"] in (-3.0, -0.3) or sc.output["elasticity_r2"] < 0.3
            gain = sc.output["cm_impact_28d"] >= 0
            out.tables["price_scenario"] = [{**sc.inputs, **sc.output, "calc_id": sc.calc_id}]
            out.findings.append(Finding(
                self.name, self.area, "price_scenario",
                "A {pct} price change on {name} moves the average net price from {p0} to {p1}. With an estimated "
                "elasticity of {el}, volume changes by {vol} and 28-day contribution margin changes by {impact_signed}; "
                + ("the change only pays off if volume falls by less than {breakeven}." if float(pct) >= 0
                   else "the change only pays off if volume rises by more than {breakeven}."),
                ("The change looks margin-positive: test it on one channel for two weeks before rolling it out."
                 if gain else "Do not raise the price across the board: test a smaller change or a value pack instead."),
                [fig(sc, "price_change_label", "str", "pct"), fig(sc, "name", "str", source="inputs"),
                 fig(sc, "net_price", "inr", "p0"), fig(sc, "new_net_price", "inr", "p1"),
                 fig(sc, "elasticity", "num2", "el"), fig(sc, "volume_change_pct", "pct", "vol"),
                 fig(sc, "cm_impact_28d", "inr", "impact_signed"),
                 fig(sc, "max_volume_drop_pct" if float(pct) >= 0 else "min_volume_rise_pct", "pct", "breakeven")],
                owner="Founder", evidence_ids=list(sc.evidence_ids),
                confidence="low" if weak else "medium",
                confidence_reason=("Elasticity estimate is weak (clamped or poor fit) because festive demand and "
                                   "discounts move together in this data" if weak else
                                   "Scenario rests on an elasticity estimated from past discount variation")))
            for m in t.competitor_moves(as_of - timedelta(days=60), as_of):
                if m.output["our_sku_id"] == sku_id and m.output["price_new"] is not None:
                    out.findings.append(Finding(
                        self.name, self.area, "competitor_band",
                        "{competitor} now sells a comparable product ({product}) at {price}, against our average "
                        "net price of {ours}.",
                        "Factor the competitor price band into any increase on {name}.",
                        [fig(m, "competitor", "str"), fig(m, "product", "str"), fig(m, "price_new", "inr", "price"),
                         fig(sc, "net_price", "inr", "ours"), fig(sc, "name", "str", source="inputs")],
                        owner="Founder", evidence_ids=list(m.evidence_ids) + list(sc.evidence_ids[:1]),
                        confidence="medium",
                        confidence_reason="Competitor price observed on a public page; pack sizes may differ"))
        return out
