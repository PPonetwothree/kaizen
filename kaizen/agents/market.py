"""Market and competitor agent: competitor price moves, launches, policy and news, plus filings retrieval."""
from __future__ import annotations

from datetime import timedelta

from ..ingestion import documents
from .base import AgentContext, AgentOutput, BaseAgent, Finding, fig


class MarketAgent(BaseAgent):
    name = "market_agent"
    area = "market"

    def run(self, ctx: AgentContext, task: dict) -> AgentOutput:
        out = AgentOutput(self.name)
        t, as_of = ctx.tools, ctx.as_of
        days = int(task.get("params", {}).get("lookback_days", 30))
        moves = t.competitor_moves(as_of - timedelta(days=days - 1), as_of)
        cut_threshold = ctx.profile.alert_thresholds.get("competitor_price_cut_pct", 10.0)
        out.tables["market_events"] = [{**m.output, "calc_id": m.calc_id} for m in moves]

        for m in moves:
            o = m.output
            if o["type"] == "price" and o["price_change_pct"] is not None and o["our_sku_id"]:
                risk = t.revenue_at_risk(o["our_sku_id"], as_of, 0.10 if o["price_change_pct"] <= -cut_threshold else 0.05)
                ev = list(m.evidence_ids) + list(risk.evidence_ids)
                ev += self._doc_evidence(ctx, o["competitor"], "festive pricing price cut hero serum strategy")
                big = o["price_change_pct"] <= -cut_threshold
                out.findings.append(Finding(
                    self.name, self.area, "competitor_price",
                    "{competitor} changed the price of {product} from {old} to {new} ({pct}) on {date}; our comparable "
                    "SKU sells at an average net price of {ours}.",
                    ("Hold list price but defend with a value pack or bundle on {sku}; match only if its weekly sales "
                     "drop for two weeks running. Revenue at risk is about {risk} over four weeks."
                     if big else "Monitor {sku}: the move is small, but about {risk} of four-week revenue is exposed."),
                    [fig(m, "competitor", "str"), fig(m, "product", "str"), fig(m, "price_old", "inr", "old"),
                     fig(m, "price_new", "inr", "new"), fig(m, "price_change_pct", "pct", "pct"), fig(m, "date", "str"),
                     fig(risk, "avg_net_price", "inr", "ours"), fig(m, "our_sku_id", "str", "sku"),
                     fig(risk, "revenue_at_risk_28d", "inr", "risk")],
                    impact_key="risk", owner="Founder", evidence_ids=ev, extra_calc_ids=[risk.calc_id],
                    signals={"price_change_pct": o["price_change_pct"]},
                    confidence="medium",
                    confidence_reason="Rupee impact assumes a share of SKU revenue at risk; it is an estimate, not observed"))
            elif o["type"] == "launch" and o["our_sku_id"]:
                risk = t.revenue_at_risk(o["our_sku_id"], as_of, 0.05)
                out.findings.append(Finding(
                    self.name, self.area, "competitor_launch",
                    "{competitor} launched {product} at {new} on {date}, competing with our {sku}.",
                    "Brief the growth lead on positioning for {sku}; about {risk} of four-week revenue is exposed.",
                    [fig(m, "competitor", "str"), fig(m, "product", "str"), fig(m, "price_new", "inr", "new"),
                     fig(m, "date", "str"), fig(m, "our_sku_id", "str", "sku"), fig(risk, "revenue_at_risk_28d", "inr", "risk")],
                    impact_key="risk", owner="Growth lead", evidence_ids=list(m.evidence_ids) + list(risk.evidence_ids),
                    confidence="medium", confidence_reason="Launch seen on a public listing; sales impact is an assumption"))
            elif o["type"] in ("policy", "news"):
                out.findings.append(Finding(
                    self.name, self.area, f"market_{o['type']}",
                    "Market {kind} item on {date}: {detail}",
                    "Note for the founder; no action this week unless it is confirmed by an official source.",
                    [fig(m, "type", "str", "kind"), fig(m, "date", "str"), fig(m, "detail", "str")],
                    owner="Founder", evidence_ids=list(m.evidence_ids),
                    confidence="low", confidence_reason="Single news or notice item; not yet verified against an official source"))
        return out

    @staticmethod
    def _doc_evidence(ctx: AgentContext, competitor: str, query: str) -> list[str]:
        """Attach the best-matching filing passage for this competitor as evidence (no new claims from it)."""
        hits = [h for h in documents.search(ctx.wh, f"{competitor} {query}", k=3)
                if competitor.lower() in str(h["doc_id"]).lower()]
        if not hits or hits[0]["score"] < 0.05:
            return []
        h = hits[0]
        return [ctx.wh.add_evidence("doc", {"doc_id": h["doc_id"], "page": int(h["page"]), "chunk_id": h["chunk_id"]},
                                    f"{h['doc_id']} p.{h['page']}: {h['text'][:160]}")]
