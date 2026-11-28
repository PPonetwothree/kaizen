import copy
import json

from kaizen.agents.base import AgentContext, Finding, fig
from kaizen.agents.critic import Critic, unverified_numbers
from kaizen.agents.orchestrator import Orchestrator, classify, extract_params
from kaizen.llm.router import ModelRouter
from kaizen.tools.metrics import Figure


def _ctx(wh, settings):
    return AgentContext.create(wh, settings, router=ModelRouter(settings))


def _finding(ctx):
    b = ctx.tools.margin_bridge(ctx.as_of)
    return Finding("pricing_agent", "pricing", "margin_bridge",
                   "CM moved from {a} to {b}.", "Act on {a}.",
                   [fig(b, "cm_pct_prev", "pct", "a"), fig(b, "cm_pct_curr", "pct", "b")],
                   evidence_ids=list(b.evidence_ids))


def test_critic_approves_clean_finding(wh, settings):
    ctx = _ctx(wh, settings)
    f = Critic(ctx).review(_finding(ctx))
    assert f.status == "approved", f.critic_notes


def test_critic_rejects_tampered_number(wh, settings):
    ctx = _ctx(wh, settings)
    f = _finding(ctx)
    f.figures[0] = Figure("a", f.figures[0].value + 1, "pct", f.figures[0].calc_id, f.figures[0].field)
    assert Critic(ctx).review(f).status == "rejected"


def test_critic_rejects_number_without_calculation(wh, settings):
    ctx = _ctx(wh, settings)
    f = _finding(ctx)
    f.claim_template += " Sales grew 12% too."
    out = Critic(ctx).review(f)
    assert out.status == "rejected" and any("without a calculation" in n for n in out.critic_notes)


def test_critic_marks_unsupported_claim_as_hypothesis(wh, settings):
    ctx = _ctx(wh, settings)
    f = _finding(ctx)
    f.evidence_ids = []
    assert Critic(ctx).review(f).status == "hypothesis"


def test_number_scanner_ignores_sku_codes():
    assert unverified_numbers("GLW-SRM-200 over a 13-week window", []) == []
    assert unverified_numbers("costs ₹1,200 now", ["₹1,200"]) == []
    assert unverified_numbers("up 4.5 pp", []) == ["4.5"]


def test_routing_and_params(wh, settings):
    r = ModelRouter(settings)
    assert classify("Why did contribution margin fall last month?", r)[0] == "pricing"
    assert classify("What should we reorder before the festive sale?", r)[0] == "inventory"
    assert classify("Will we run short of cash in the next 13 weeks?", r)[0] == "cash"
    assert classify("What did our top 3 competitors change this month?", r)[0] == "market"
    p = extract_params("Can we raise the price of our 200 ml serum by 8% without losing volume?", wh)
    assert p == {"price_change_pct": 8.0, "sku_id": "GLW-SRM-200"}


def test_router_never_sends_pii_to_cloud(settings):
    r = ModelRouter(settings)
    r._cloud_ok = True  # pretend cloud is up
    r.s = copy.copy(settings)
    r.s.llm_mode = "hybrid"
    r._local_ok = False
    assert r.route("redaction", sensitivity="pii") == "template"
    assert r.route("critic") == "cloud"


def test_weekly_brief_end_to_end(wh, settings):
    res = Orchestrator(wh, settings).weekly_brief()
    findings = res["all_findings"]
    assert len(res["top"]) == 5
    assert all(f.status == "approved" for f in findings), [(f.kind, f.critic_notes) for f in findings if f.status != "approved"]
    areas = {f.area for f in findings}
    assert areas == {"pricing", "inventory", "cash", "market"}
    kinds = {f.kind for f in findings}
    assert {"margin_bridge", "negative_cm", "reorder", "dead_stock", "runway", "receivables", "competitor_price"} <= kinds
    impacts = [f.impact_inr for f in res["top"]]
    assert impacts == sorted(impacts, reverse=True)
    # every stored figure resolves to a stored calculation (FR-09) and every claim has evidence (FR-10)
    stored = wh.df("SELECT figures, evidence_ids FROM finding WHERE run_id = ?", [res["run_id"]])
    for row in stored.itertuples(index=False):
        for g in json.loads(row.figures):
            assert wh.scalar("SELECT COUNT(*) FROM calculation WHERE calc_id = ?", [g["calc_id"]]) == 1
        assert json.loads(row.evidence_ids)
    assert wh.scalar("SELECT COUNT(*) FROM recommendation") >= 5
    assert wh.scalar("SELECT COUNT(DISTINCT agent) FROM run_log WHERE run_id = ?", [res["run_id"]]) >= 6


def test_known_stories_are_found(wh, settings):
    res = Orchestrator(wh, settings).weekly_brief()
    by_kind = {}
    for f in res["all_findings"]:
        by_kind.setdefault(f.kind, []).append(f)
    assert any("Niacinamide Face Serum 200 ml" in f.claim for f in by_kind["reorder"])
    assert any("Under-eye Cream" in f.claim for f in by_kind["dead_stock"])
    assert any("Sheet Mask" in f.claim for f in by_kind["negative_cm"])
    assert any("DermaLeaf" in f.claim for f in by_kind["competitor_price"])
    assert any("Flipkart" in f.claim for f in by_kind["receivables"])
    bridge = by_kind["margin_bridge"][0]
    assert "fell" in bridge.claim


def test_question_flow_prioritises_scenario(wh, settings):
    res = Orchestrator(wh, settings).ask("Can we raise the price of our 200 ml serum by 8% without losing volume?")
    assert res["findings"][0].kind == "price_scenario"
    assert res["findings"][0].confidence in ("low", "medium")


def test_alert_flow(wh, settings):
    res = Orchestrator(wh, settings).check_alerts()
    kinds = {f.kind for f in res["findings"]}
    assert "competitor_price" in kinds and "reorder" in kinds
    assert wh.scalar("SELECT COUNT(*) FROM change_event WHERE processed = FALSE") == 0
