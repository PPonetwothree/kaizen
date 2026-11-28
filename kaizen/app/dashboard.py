"""Kaizen web dashboard (FR-16): KPI cards, findings feed, Q&A box, evidence drawer.

Run:  streamlit run kaizen/app/dashboard.py
"""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from kaizen.agents.briefing import AREA_LABEL, BADGE  # noqa: E402
from kaizen.agents.orchestrator import Orchestrator  # noqa: E402
from kaizen.config import BusinessProfile, Settings  # noqa: E402
from kaizen.demo import ensure_demo, init_demo  # noqa: E402
from kaizen.ingestion import IngestionPipeline, skumap  # noqa: E402
from kaizen.ingestion.pipeline import freshness  # noqa: E402
from kaizen.llm.router import ModelRouter, month_spend  # noqa: E402
from kaizen.tools.metrics import fmt_inr  # noqa: E402
from kaizen.tools.service import ToolService  # noqa: E402

st.set_page_config(page_title="Kaizen", page_icon=str(Path(__file__).with_name("seal.svg")), layout="wide")
settings = Settings()
st.markdown(f"<style>{Path(__file__).with_name('style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def page_head(kanji: str, title: str, note: str | None = None) -> None:
    st.markdown(f'<div class="kz-head"><span class="kz-kanji">{kanji}</span><h1>{esc(title)}</h1>'
                + (f'<p class="kz-note">{esc(note)}</p>' if note else "") + "</div>", unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="kz-section">{esc(title)}</div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    cells = "".join(f'<div class="kz-kpi"><div class="kz-kpi-label">{esc(label)}</div>'
                    f'<div class="kz-kpi-value">{esc(value)}</div>'
                    + (f'<div class="kz-kpi-delta">{esc(delta)}</div>' if delta else "") + "</div>"
                    for label, value, delta in items)
    st.markdown(f'<div class="kz-kpis">{cells}</div>', unsafe_allow_html=True)


@st.cache_resource
def get_wh():
    return ensure_demo(settings)


wh = get_wh()
profile = BusinessProfile.load(settings.profile_path)
EXAMPLES = [
    "Why did contribution margin fall last month?",
    "Can we raise the price of our 200 ml serum by 8% without losing volume?",
    "What did our top 3 competitors change this month?",
    "What should we reorder before the festive sale?",
    "Will we run short of cash in the next 13 weeks?",
]


def data_version() -> int:
    return int(wh.scalar("SELECT COUNT(*) FROM source_manifest") or 0) + int(wh.scalar("SELECT COUNT(*) FROM sku_map WHERE method='manual'") or 0)


@st.cache_data(show_spinner=False)
def kpis(version: int) -> dict:
    t = ToolService(wh, profile, "dashboard_kpis")
    as_of = t.as_of()
    b = t.margin_bridge(as_of)
    fc = t.cash_forecast(as_of, 13, t.planned_purchases(as_of))
    plans = t.reorder_plan(as_of)
    return {"as_of": as_of, "net_rev": b.output["net_revenue_curr"], "cm_pct": b.output["cm_pct_net_curr"],
            "delta": b.output["delta_pp_total"], "cash": fc.output["opening_balance"], "min_bal": fc.output["min_balance"],
            "at_risk": sum(1 for p in plans if p.output["stockout_risk"] == "high"),
            "calcs": {"bridge": b.calc_id, "cash": fc.calc_id}}


# ---------------------------------------------------------------------------------------------------
def evidence_drawer(finding_id: str) -> None:
    row = wh.df("SELECT * FROM finding WHERE finding_id = ?", [finding_id])
    if row.empty:
        st.caption("Finding not stored.")
        return
    r = row.iloc[0]
    figs = json.loads(r["figures"])
    st.markdown("**Numbers in this finding** — each comes from a recorded calculation")
    st.dataframe(pd.DataFrame([{"figure": f["key"], "shown as": f["display"], "calculation": f["calc_id"], "field": f["field"]}
                               for f in figs if f.get("fmt") != "str"]), hide_index=True, use_container_width=True)
    for cid in json.loads(r["calculation_ids"]):
        c = wh.df("SELECT tool, formula, inputs, output FROM calculation WHERE calc_id = ?", [cid])
        if c.empty:
            continue
        c = c.iloc[0]
        st.markdown(f"`{cid}` · **{c['tool']}**")
        st.code(c["formula"], language="text")
        cols = st.columns(2)
        cols[0].caption("Inputs")
        cols[0].json(json.loads(c["inputs"]), expanded=False)
        cols[1].caption("Output")
        cols[1].json(json.loads(c["output"]), expanded=False)
    st.markdown("**Sources**")
    for eid in json.loads(r["evidence_ids"]):
        try:
            meta, rows = wh.evidence_rows(eid, limit=50)
        except KeyError:
            continue
        st.caption(f"{meta['kind']} · {meta['description']}")
        if meta["kind"] == "url":
            st.markdown(f"[{json.loads(meta['ref'])['url']}]({json.loads(meta['ref'])['url']})")
        else:
            st.dataframe(rows, hide_index=True, use_container_width=True, height=min(240, 40 + 35 * len(rows)))
    notes = json.loads(r["critic_notes"] or "[]")
    if notes:
        st.caption("Critic: " + "; ".join(notes))


def finding_card(f) -> None:
    impact = next((g.display for g in f.figures if g.key == f.impact_key), "")
    hyp = '<span class="kz-hyp">hypothesis</span>' if f.status == "hypothesis" else ""
    due = f" · due {esc(f.due)}" if f.due else ""
    st.markdown(f"""<div class="kz-card">
  <div class="kz-card-top">
    <span class="kz-area">{esc(AREA_LABEL.get(f.area, f.area))}</span>{hyp}
    <span class="kz-conf kz-conf-{f.confidence}">{esc(BADGE[f.confidence])}</span>
    <span class="kz-impact">{esc(impact)}</span>
  </div>
  <p class="kz-claim">{esc(f.claim)}</p>
  <p class="kz-action">{esc(f.recommended_action)}</p>
  <p class="kz-meta">{esc(f.owner)}{due} — {esc(f.confidence_reason)}</p>
</div>""", unsafe_allow_html=True)
    with st.expander("Evidence"):
        evidence_drawer(f.finding_id)


@st.cache_resource
def _router() -> ModelRouter:
    return ModelRouter(settings)


def router() -> ModelRouter:
    r = _router()                      # availability probes and the SDK import happen once per server
    r.spent = month_spend(wh)
    return r


# ---------------------------------------------------------------------------------------------------
PAGES = ["Weekly brief", "Ask", "Alerts", "Reorder & cash", "Recommendations",
         "Data sources", "SKU mapping", "Business profile", "Run log"]
with st.sidebar:
    st.markdown(f'<div class="kz-brand"><span class="kz-seal">改</span><div><div class="kz-word">Kaizen</div>'
                f'<div class="kz-sub">{esc(profile.brand_name)}</div></div></div>', unsafe_allow_html=True)
    page = st.radio("View", PAGES, label_visibility="collapsed")
    s = router().status()
    models = (f"local {s['local_model']} · {'on' if s['local'] else 'off'}<br>"
              f"cloud {s['cloud_model']} · {'on' if s['cloud'] else 'off'}<br>"
              f"spend ₹{s['spent_inr']:.0f} of ₹{s['budget_inr']:.0f}")
    if not (s["local"] or s["cloud"]):
        models += "<br>templates only; numbers still come from the tool service"
    st.markdown(f'<div class="kz-side-foot"><div class="kz-side-label">Models · {esc(s["mode"])}</div>{models}'
                f'<div class="kz-side-label">Data</div>Synthetic demo brand</div>', unsafe_allow_html=True)

k = kpis(data_version())

if page == "Weekly brief":
    page_head("週報", "Weekly brief", f"Week ending {k['as_of']:%d %B %Y}")
    kpi_row([("Net revenue, 28 days", fmt_inr(k["net_rev"]), None),
             ("Contribution margin", f"{k['cm_pct']:.1f}%", f"{k['delta']:+.1f} pp vs prior 28 days"),
             ("Cash today", fmt_inr(k["cash"]), None),
             ("13-week low point", fmt_inr(k["min_bal"]), None),
             ("SKUs at stock-out risk", str(k["at_risk"]), None)])
    if st.button("Generate this week's brief", type="primary"):
        with st.spinner("Ingestion check → 4 analysts in parallel → critic → briefing agent ..."):
            st.session_state["weekly"] = Orchestrator(wh, settings, profile, router()).weekly_brief()
    res = st.session_state.get("weekly")
    if res:
        summary = res["markdown"].split("> ", 1)[1].split("\n", 1)[0] if "> " in res["markdown"] else ""
        if summary:
            st.markdown(f'<blockquote class="kz-summary">{esc(summary)}</blockquote>', unsafe_allow_html=True)
        section("Top five actions")
        for f in res["top"]:
            finding_card(f)
        if res["rest"]:
            with st.expander(f"Also worth knowing ({len(res['rest'])})"):
                for f in res["rest"]:
                    finding_card(f)
        st.download_button("Download brief (Markdown)", res["markdown"], file_name=f"brief_{k['as_of']}.md")
    else:
        last = wh.df("SELECT markdown, created_at FROM brief WHERE kind='weekly' ORDER BY created_at DESC LIMIT 1")
        if not last.empty:
            st.caption(f"Last brief generated {last.iloc[0]['created_at']:%d %b %H:%M}")
            st.markdown(f'<div class="kz-doc">\n\n{last.iloc[0]["markdown"]}\n\n</div>', unsafe_allow_html=True)
        else:
            st.caption("No brief yet.")

elif page == "Ask":
    page_head("問", "Ask", "A question about pricing, stock, competitors or cash.")
    st.markdown('<div class="kz-examples-label">Examples</div>', unsafe_allow_html=True)
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}", type="tertiary"):
            st.session_state["q"] = ex
    q = st.text_input("Your question", value=st.session_state.get("q", ""), placeholder=EXAMPLES[0])
    if st.button("Ask", type="primary") and q.strip():
        t0 = datetime.now()
        with st.spinner("Routing to the right agents ..."):
            st.session_state["answer"] = Orchestrator(wh, settings, profile, router()).ask(q.strip())
        st.session_state["answer_secs"] = (datetime.now() - t0).total_seconds()
    res = st.session_state.get("answer")
    if res:
        st.markdown(f'<div class="kz-doc">\n\n{res["markdown"].split("**Supporting findings**")[0]}\n\n</div>', unsafe_allow_html=True)
        st.caption(f"Answered in {st.session_state.get('answer_secs', 0):.1f} s · composed by: {res['tier']} · run `{res['run_id']}`")
        for f in res["findings"]:
            finding_card(f)

elif page == "Alerts":
    page_head("警", "Alerts")
    st.caption(f"Thresholds: stock below reorder point / high stock-out risk · competitor price cut ≥ "
               f"{profile.alert_thresholds['competitor_price_cut_pct']:.0f}% · runway < {profile.alert_thresholds['runway_weeks']:.0f} weeks")
    pending = int(wh.scalar("SELECT COUNT(*) FROM change_event WHERE processed = FALSE") or 0)
    st.caption(f"{pending} unprocessed change event(s) from ingestion")
    if st.button("Check alerts now", type="primary"):
        st.session_state["alerts"] = Orchestrator(wh, settings, profile, router()).check_alerts()
    res = st.session_state.get("alerts")
    if res:
        if not res["findings"]:
            st.success("No alerts.")
        for f in res["findings"]:
            finding_card(f)

elif page == "Reorder & cash":
    t = ToolService(wh, profile, "dashboard_tables")
    page_head("在庫・資金", "Reorder & cash")
    section("Reorder list")
    plans = t.reorder_plan(k["as_of"])
    df = pd.DataFrame([{"SKU": c.inputs["sku_id"], "Name": c.inputs["name"], "Risk": c.output["stockout_risk"],
                        "Cover (days)": c.output["days_of_cover"], "Daily demand": c.output["daily_demand"],
                        "On hand": c.output["on_hand"], "In transit": c.output["in_transit"],
                        "Lead time": c.output["lead_time_days"], "Order qty": c.output["order_qty"],
                        "Order by": c.output["order_by"], "calc": c.calc_id} for c in plans])
    order = {"high": 0, "medium": 1, "low": 2}
    st.dataframe(df.sort_values(["Risk", "Cover (days)"], key=lambda s: s.map(order) if s.name == "Risk" else s),
                 hide_index=True, use_container_width=True)
    section("13-week cash forecast")
    fc = t.cash_forecast(k["as_of"], 13, t.planned_purchases(k["as_of"]))
    cf = pd.DataFrame({"week starting": fc.output["week_starts"], "balance": fc.output["balances"]}).set_index("week starting")
    st.line_chart(cf)
    st.caption(f"Formula: {wh.scalar('SELECT formula FROM calculation WHERE calc_id = ?', [fc.calc_id])}")
    section("Receivables to chase")
    ra = t.receivables_ageing(k["as_of"])
    st.dataframe(pd.DataFrame(ra.output["overdue_items"]), hide_index=True, use_container_width=True)
    st.json(ra.output["buckets"], expanded=False)

elif page == "Recommendations":
    page_head("提言", "Recommendations")
    recs = wh.df("""SELECT r.rec_id, r.action, r.owner, r.due, r.outcome, r.reason, f.area, f.impact_inr
                    FROM recommendation r LEFT JOIN finding f USING (finding_id) ORDER BY r.updated_at DESC LIMIT 100""")
    if recs.empty:
        st.caption("Generate a weekly brief to create recommendations.")
    for r in recs.itertuples(index=False):
        with st.container():
            st.markdown(f'<div class="kz-card"><p class="kz-action">{esc(r.action)}</p><p class="kz-meta">'
                        f'{esc(AREA_LABEL.get(r.area, r.area))} · {esc(r.owner)} · due {esc(r.due)} · {esc(r.outcome)}</p></div>',
                        unsafe_allow_html=True)
            if r.outcome == "open":
                c = st.columns([1, 1, 4])
                reason = c[2].text_input("Reason (optional)", key=f"why_{r.rec_id}", label_visibility="collapsed",
                                         placeholder="Reason (optional)")
                for col, label, val in ((c[0], "Done", "done"), (c[1], "Dismiss", "dismissed")):
                    if col.button(label, key=f"{val}_{r.rec_id}"):
                        wh.execute("UPDATE recommendation SET outcome = ?, reason = ?, updated_at = ? WHERE rec_id = ?",
                                   [val, reason or None, datetime.now(), r.rec_id])
                        st.rerun()
    if not recs.empty:
        done = (recs["outcome"] == "done").sum()
        st.caption(f"Acted on: {done} of {len(recs)} (success metric: ≥ 2 per week)")

elif page == "Data sources":
    page_head("資料", "Data sources")
    up = st.file_uploader("Upload CSV, Excel or PDF (type is detected automatically)", type=["csv", "xlsx", "xls", "pdf"],
                          accept_multiple_files=True)
    if up and st.button("Ingest", type="primary"):
        pipe = IngestionPipeline(wh, settings.data_dir / "uploads")
        inbox = settings.data_dir / "uploads" / "incoming"
        inbox.mkdir(parents=True, exist_ok=True)
        for f in up:
            p = inbox / Path(f.name).name
            p.write_bytes(f.getbuffer())
            r = pipe.ingest_file(p)
            (st.success if r.status == "loaded" else st.warning)(
                f"{f.name}: {r.source_type} via {r.agent} — {r.status}, rows {sum(r.rows.values())}")
            for fl in r.flags:
                st.caption(f"{fl['severity']}: {fl['detail']}")
        st.cache_data.clear()
    section("Freshness")
    st.dataframe(freshness(wh, today=pd.Timestamp(k["as_of"] + timedelta(days=1))), hide_index=True, use_container_width=True)
    section("Data-quality flags")
    st.dataframe(wh.df('SELECT created_at, source_id, severity, "check", detail FROM dq_flag ORDER BY created_at DESC'),
                 hide_index=True, use_container_width=True)
    section("Source manifest")
    st.dataframe(wh.df("SELECT source_id, source_type, path, owner, rights_note, rows_loaded, status, data_start, data_end, loaded_at "
                       "FROM source_manifest ORDER BY loaded_at DESC"), hide_index=True, use_container_width=True)
    with st.expander("Reset demo data"):
        if st.button("Regenerate synthetic brand and reload everything"):
            st.cache_resource.clear()
            wh.close()
            init_demo(settings, log=lambda *a: None)
            st.cache_data.clear()
            st.rerun()

elif page == "SKU mapping":
    page_head("品番", "SKU mapping", "Match each channel's SKU codes to the master list.")
    pending = skumap.unmapped(wh)
    skus = wh.df("SELECT sku_id, name FROM sku ORDER BY sku_id")
    options = skus["sku_id"].tolist()
    if pending.empty:
        st.success("Every channel SKU is mapped.")
    for r in pending.itertuples(index=False):
        with st.container(border=True):
            st.markdown(f"**{r.channel}** · `{r.channel_sku}` · {r.rows} rows · suggestion confidence {r.confidence:.2f}")
            idx = options.index(r.suggested_sku_id) if r.suggested_sku_id in options else 0
            choice = st.selectbox("Master SKU", options, index=idx, key=f"map_{r.channel}_{r.channel_sku}",
                                  format_func=lambda s: f"{s} — {skus.set_index('sku_id').loc[s, 'name']}")
            if st.button("Confirm mapping", key=f"ok_{r.channel}_{r.channel_sku}"):
                n = skumap.set_mapping(wh, r.channel, r.channel_sku, choice)
                st.success(f"Mapped; {n} rows updated.")
                st.cache_data.clear()
                st.rerun()
    section("All mappings")
    st.dataframe(wh.df("SELECT * FROM sku_map ORDER BY channel, channel_sku"), hide_index=True, use_container_width=True)

elif page == "Business profile":
    page_head("設定", "Business profile")
    with st.form("profile"):
        brand = st.text_input("Brand name", profile.brand_name)
        target = st.number_input("Target contribution margin (%)", value=float(profile.target_cm_pct), step=1.0)
        lead = st.number_input("Default supplier lead time (days)", value=int(profile.default_lead_time_days), step=1)
        review = st.number_input("Reorder review period (days)", value=int(profile.review_period_days), step=1)
        z = st.number_input("Service-level z (1.65 ≈ 95%)", value=float(profile.service_level_z), step=0.05)
        comps = st.text_input("Competitors to watch (comma-separated)", ", ".join(profile.competitors))
        section("Alert thresholds")
        th = dict(profile.alert_thresholds)
        th["competitor_price_cut_pct"] = st.number_input("Competitor price cut (%)", value=float(th["competitor_price_cut_pct"]))
        th["runway_weeks"] = st.number_input("Runway below (weeks)", value=float(th["runway_weeks"]))
        th["dead_stock_cover_days"] = st.number_input("Dead stock above (days of cover)", value=float(th["dead_stock_cover_days"]))
        lt = st.text_area("Per-SKU lead times (JSON, sku_id → days)", json.dumps(profile.supplier_lead_times))
        credit = st.text_area("Credit lines (JSON)", json.dumps(profile.credit_lines, indent=1))
        if st.form_submit_button("Save", type="primary"):
            try:
                profile.brand_name, profile.target_cm_pct = brand, target
                profile.default_lead_time_days, profile.review_period_days, profile.service_level_z = int(lead), int(review), z
                profile.competitors = [c.strip() for c in comps.split(",") if c.strip()]
                profile.alert_thresholds = th
                profile.supplier_lead_times = json.loads(lt or "{}")
                profile.credit_lines = json.loads(credit or "[]")
                profile.save(settings.profile_path)
                st.cache_data.clear()
                st.success("Saved.")
            except ValueError as e:
                st.error(f"Invalid JSON: {e}")

elif page == "Run log":
    page_head("記録", "Run log")
    runs = wh.df("SELECT run_id, MIN(started_at) AS started, COUNT(*) AS steps, SUM(cost_inr) AS cost_inr "
                 "FROM run_log GROUP BY run_id ORDER BY started DESC LIMIT 30")
    if runs.empty:
        st.caption("No runs yet.")
    else:
        rid = st.selectbox("Run", runs["run_id"], format_func=lambda r: f"{r} · {runs.set_index('run_id').loc[r, 'started']:%d %b %H:%M}")
        st.dataframe(wh.df("SELECT step_no, agent, action, model_tier, duration_ms, tokens_in, tokens_out, cost_inr, inputs, outputs "
                           "FROM run_log WHERE run_id = ? ORDER BY step_no", [rid]), hide_index=True, use_container_width=True)
