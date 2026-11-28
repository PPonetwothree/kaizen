"""Cash flow and credit agent: 13-week forecast, runway, receivables ageing, loan-readiness ratios (FR-13)."""
from __future__ import annotations

from datetime import date, timedelta

from .base import AgentContext, AgentOutput, BaseAgent, Finding, fig

DISCLAIMER = "This is analysis, not financial or lending advice."


class CashAgent(BaseAgent):
    name = "cash_agent"
    area = "cash"

    def run(self, ctx: AgentContext, task: dict) -> AgentOutput:
        out = AgentOutput(self.name)
        t, as_of = ctx.tools, ctx.as_of

        # Planned purchases from the inventory plan feed the cash forecast (Cash x Inventory collaboration).
        purchases = t.planned_purchases(as_of)

        fc = t.cash_forecast(as_of, 13, purchases)
        o = fc.output
        out.tables["cash_forecast"] = [
            {"week": i + 1, "week_start": o["week_starts"][i], "inflows": o["scheduled_inflows"][i] + o["projected_collections"][i],
             "outflows": o["scheduled_outflows"][i] + o["recurring_outflows"][i] + o["planned_purchases"][i],
             "balance": o["balances"][i], "calc_id": fc.calc_id} for i in range(o["horizon_weeks"])]
        threshold = ctx.profile.alert_thresholds.get("runway_weeks", 8)
        if o["runs_out"]:
            claim = ("Cash of {cash} today runs out in week {runway} of the 13-week forecast, after planned stock "
                     "purchases of {purchases}; the low point is {min_bal} in week {min_week}.")
            action = "Line up working capital now: chase overdue settlements, phase the purchase orders, or draw on the credit line."
        else:
            claim = ("Cash is {cash} today. The 13-week forecast, including {purchases} of planned stock purchases, "
                     "bottoms out at {min_bal} in week {min_week} and ends at {closing}.")
            action = ("Keep at least {buffer} (one month of salaries, rent and EMI) in the bank; the forecast falls "
                      "short of that by {shortfall} at its low point." if o["buffer_shortfall"] > 0 else
                      "No action needed on runway this week; keep the purchase orders on schedule.")
        figs = [fig(fc, "opening_balance", "inr", "cash"), fig(fc, "runway_weeks", "int", "runway"),
                fig(fc, "min_balance", "inr", "min_bal"), fig(fc, "min_balance_week", "int", "min_week"),
                fig(fc, "closing_balance", "inr", "closing"), fig(fc, "buffer_target", "inr", "buffer"),
                fig(fc, "buffer_shortfall", "inr", "shortfall")]
        figs.append(fig(fc, "planned_purchases_total", "inr", "purchases"))
        conf, reason = "medium", "Forecast projects future collections from the last 28 days of sales"
        if o["runway_weeks"] < threshold:
            conf, reason = "high", "Shortfall appears even before uncertain projected collections"
        out.findings.append(Finding(self.name, self.area, "runway", claim, action, figs,
                                    impact_key="shortfall", owner="Finance", evidence_ids=list(fc.evidence_ids),
                                    confidence=conf, confidence_reason=reason,
                                    signals={"runway_weeks": o["runway_weeks"], "runs_out": o["runs_out"]}))

        ra = t.receivables_ageing(as_of)
        if ra.output["overdue_total"] > 0:
            out.findings.append(Finding(
                self.name, self.area, "receivables",
                "{party} owes {amount}, now {days} days past due; overdue receivables total {overdue}.",
                "Raise a settlement dispute with {party} this week and reconcile the payout report.",
                [fig(ra, "top_overdue_counterparty", "str", "party"), fig(ra, "top_overdue_amount", "inr", "amount"),
                 fig(ra, "top_overdue_days", "int", "days"), fig(ra, "overdue_total", "inr", "overdue")],
                impact_key="overdue", owner="Finance", evidence_ids=list(ra.evidence_ids),
                confidence="high", confidence_reason="Pending settlement and its due date are in the bank ledger"))
        out.tables["receivables"] = ra.output["overdue_items"]

        d, cr = t.loan_readiness(as_of)
        out.findings.append(Finding(
            self.name, self.area, "loan_readiness",
            "Debt service coverage is {dscr} (monthly cash from operations {cfads} against {ds} of EMI) and the "
            "current ratio is {cr}. " + DISCLAIMER,
            ("Lenders usually look for coverage above {bench}: improve contribution margin before applying for new credit."
             if d.output["dscr"] < 1.25 else "Ratios look loan-ready; prepare the last 12 months of statements."),
            [fig(d, "dscr", "num2"), fig(d, "cfads_monthly", "inr", "cfads"), fig(d, "debt_service_monthly", "inr", "ds"),
             fig(cr, "current_ratio", "num2", "cr"), fig(d, "benchmark", "num2", "bench")],
            owner="Finance", evidence_ids=list(d.evidence_ids) + list(cr.evidence_ids),
            confidence="medium", confidence_reason="Uses a 28-day festive window scaled to a month"))
        return out
