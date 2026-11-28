"""Static site export for hosts that only serve files (Netlify, GitHub Pages).

Runs the real pipeline at build time (synthetic data -> ingestion -> agents -> critic -> briefing) and writes
read-only HTML pages with the same evidence trail as the dashboard. Live questions, uploads and profile edits
need the Python server (the Streamlit dashboard); the static site shows the five example questions answered
at build time.

  python -m kaizen export --out site
"""
from __future__ import annotations

import html
import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .agents.briefing import AREA_LABEL, BADGE
from .agents.orchestrator import Orchestrator
from .config import BusinessProfile, Settings
from .demo import init_demo
from .ingestion import skumap
from .ingestion.pipeline import freshness
from .llm.router import ModelRouter
from .tools.metrics import fmt_inr
from .tools.service import ToolService

APP = Path(__file__).resolve().parent / "app"
EXAMPLES = [
    "Why did contribution margin fall last month?",
    "Can we raise the price of our 200 ml serum by 8% without losing volume?",
    "What did our top 3 competitors change this month?",
    "What should we reorder before the festive sale?",
    "Will we run short of cash in the next 13 weeks?",
]
PAGES = [("index.html", "週報", "Weekly brief"), ("ask.html", "問", "Ask"), ("alerts.html", "警", "Alerts"),
         ("reorder.html", "在庫・資金", "Reorder & cash"), ("sources.html", "資料", "Data sources"),
         ("skus.html", "品番", "SKU mapping"), ("profile.html", "設定", "Business profile"),
         ("runlog.html", "記録", "Run log")]
FONTS = ("https://fonts.googleapis.com/css2?family=Shippori+Mincho:wght@500;600"
         "&family=Zen+Kaku+Gothic+New:wght@400;500;700&display=swap")


def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def table(df: pd.DataFrame, max_rows: int = 200, cls: str = "") -> str:
    if df is None or df.empty:
        return '<p class="kz-meta">Nothing to show.</p>'
    df = df.head(max_rows)
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if v is None or v is pd.NaT or (not isinstance(v, (str, list, dict)) and pd.isna(v)):
                v = ""
            elif isinstance(v, float):
                v = "" if pd.isna(v) else (f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:,.0f}")
            elif isinstance(v, (pd.Timestamp, datetime)):
                v = v.strftime("%Y-%m-%d %H:%M") if getattr(v, "hour", 0) or getattr(v, "minute", 0) else v.strftime("%Y-%m-%d")
            num = isinstance(v, (int, float)) and not isinstance(v, bool)
            cells.append(f'<td class="{"num" if num else ""}">{esc(v)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="kz-table {cls}"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def line_chart(labels: list[str], values: list[float], floor: float | None = None) -> str:
    w, h, pl, pr, pt, pb = 760, 260, 70, 16, 16, 34
    extra = [floor] if floor is not None else []
    lo, hi = min(values + extra), max(values + extra)
    lo, hi = min(lo, 0), hi * 1.08 or 1
    x = lambda i: pl + i * (w - pl - pr) / max(1, len(values) - 1)
    y = lambda v: pt + (hi - v) * (h - pt - pb) / (hi - lo)
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    grid = ""
    for k in range(5):
        v = lo + k * (hi - lo) / 4
        grid += (f'<line x1="{pl}" x2="{w - pr}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="g"/>'
                 f'<text x="{pl - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{esc(fmt_inr(v))}</text>')
    ticks = "".join(f'<text x="{x(i):.1f}" y="{h - 10}" text-anchor="middle">{esc(pd.Timestamp(lab).strftime("%d %b"))}</text>'
                    for i, lab in enumerate(labels) if i % 2 == 0)
    fl = (f'<line x1="{pl}" x2="{w - pr}" y1="{y(floor):.1f}" y2="{y(floor):.1f}" class="floor"/>'
          f'<text x="{w - pr}" y="{y(floor) - 6:.1f}" text-anchor="end" class="floor-t">buffer target</text>') if floor else ""
    low = min(range(len(values)), key=values.__getitem__)
    dot = f'<circle cx="{x(low):.1f}" cy="{y(values[low]):.1f}" r="4" class="low"/>'
    return (f'<svg class="kz-chart" viewBox="0 0 {w} {h}" role="img" aria-label="13-week cash balance">'
            f'{grid}{fl}<polyline points="{pts}" class="line"/>{dot}{ticks}</svg>')


class SiteBuilder:
    def __init__(self, out: Path, data_dir: Path, end_date: date | None = None):
        self.out = out
        self.settings = Settings(data_dir=data_dir, llm_mode="offline")
        data_dir.mkdir(parents=True, exist_ok=True)
        self.wh = init_demo(self.settings, end_date=end_date, log=lambda *a: None)
        self.profile = BusinessProfile.load(self.settings.profile_path)
        self.router = ModelRouter(self.settings)
        self.built_at = datetime.now()

    # ---- pieces ---------------------------------------------------------------------------------
    def evidence(self, finding_id: str) -> str:
        row = self.wh.df("SELECT * FROM finding WHERE finding_id = ?", [finding_id])
        if row.empty:
            return '<p class="kz-meta">Finding not stored.</p>'
        r = row.iloc[0]
        parts = ['<div class="kz-ev-label">Numbers in this finding, each from a recorded calculation</div>',
                 table(pd.DataFrame([{"figure": f["key"], "shown as": f["display"], "calculation": f["calc_id"],
                                      "field": f["field"]} for f in json.loads(r["figures"]) if f.get("fmt") != "str"]))]
        for cid in json.loads(r["calculation_ids"]):
            c = self.wh.df("SELECT tool, formula, inputs, output FROM calculation WHERE calc_id = ?", [cid])
            if c.empty:
                continue
            c = c.iloc[0]
            parts.append(f'<div class="kz-ev-label"><code>{esc(cid)}</code> · {esc(c["tool"])}</div>'
                         f'<pre class="kz-pre">{esc(c["formula"])}</pre>'
                         f'<details class="kz-raw"><summary>Inputs and output</summary><div class="kz-two">'
                         f'<pre class="kz-pre">{esc(json.dumps(json.loads(c["inputs"]), indent=1, ensure_ascii=False))}</pre>'
                         f'<pre class="kz-pre">{esc(json.dumps(json.loads(c["output"]), indent=1, ensure_ascii=False))}</pre>'
                         f'</div></details>')
        parts.append('<div class="kz-ev-label">Sources</div>')
        for eid in json.loads(r["evidence_ids"]):
            try:
                meta, rows = self.wh.evidence_rows(eid, limit=20)
            except KeyError:
                continue
            parts.append(f'<p class="kz-meta">{esc(meta["kind"])} · {esc(meta["description"])}</p>')
            if meta["kind"] == "url":
                u = json.loads(meta["ref"])["url"]
                parts.append(f'<p class="kz-meta"><a href="{esc(u)}" rel="noopener">{esc(u)}</a></p>')
            else:
                parts.append(table(rows, 20, "small"))
        notes = json.loads(r["critic_notes"] or "[]")
        if notes:
            parts.append(f'<p class="kz-meta">Critic: {esc("; ".join(notes))}</p>')
        return "".join(parts)

    def card(self, f) -> str:
        impact = next((g.display for g in f.figures if g.key == f.impact_key), "")
        hyp = '<span class="kz-hyp">hypothesis</span>' if f.status == "hypothesis" else ""
        due = f" · due {esc(f.due)}" if f.due else ""
        return f"""<article class="kz-card">
  <div class="kz-card-top"><span class="kz-area">{esc(AREA_LABEL.get(f.area, f.area))}</span>{hyp}
    <span class="kz-conf kz-conf-{esc(f.confidence)}">{esc(BADGE[f.confidence])}</span>
    <span class="kz-impact">{esc(impact)}</span></div>
  <p class="kz-claim">{esc(f.claim)}</p>
  <p class="kz-action">{esc(f.recommended_action)}</p>
  <p class="kz-meta">{esc(f.owner)}{due} — {esc(f.confidence_reason)}</p>
  <details class="kz-ev"><summary>Evidence</summary>{self.evidence(f.finding_id)}</details>
</article>"""

    def page(self, fname: str, body: str, note: str | None = None) -> None:
        _, kanji, title = next(p for p in PAGES if p[0] == fname)
        nav = "".join(f'<a href="{p[0]}"{" aria-current=page" if p[0] == fname else ""}>{esc(p[2])}</a>' for p in PAGES)
        doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · Kaizen</title>
<link rel="icon" href="seal.svg" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}"><link rel="stylesheet" href="style.css"><link rel="stylesheet" href="site.css">
</head><body>
<aside class="kz-side">
  <a class="kz-brand" href="index.html"><span class="kz-seal">改</span><span><span class="kz-word">Kaizen</span>
  <span class="kz-sub">{esc(self.profile.brand_name)}</span></span></a>
  <nav class="kz-nav">{nav}</nav>
  <div class="kz-side-foot"><div class="kz-side-label">Snapshot</div>Built {self.built_at:%d %b %Y, %H:%M}<br>
  Templates only; every number comes from the tool service.
  <div class="kz-side-label">Data</div>Synthetic demo brand</div>
</aside>
<main class="kz-main">
<div class="kz-head"><span class="kz-kanji">{kanji}</span><h1>{esc(title)}</h1>{f'<p class="kz-note">{esc(note)}</p>' if note else ""}</div>
{body}
</main></body></html>"""
        (self.out / fname).write_text(doc, encoding="utf-8")

    # ---- pages ----------------------------------------------------------------------------------
    def build(self) -> None:
        if self.out.exists():
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True)
        shutil.copy(APP / "style.css", self.out / "style.css")
        shutil.copy(APP / "site.css", self.out / "site.css")
        shutil.copy(APP / "seal.svg", self.out / "seal.svg")
        orch = lambda: Orchestrator(self.wh, self.settings, self.profile, self.router)
        t = ToolService(self.wh, self.profile, "site_export")
        as_of = t.as_of()

        # weekly brief
        b = t.margin_bridge(as_of)
        fc = t.cash_forecast(as_of, 13, t.planned_purchases(as_of))
        plans = t.reorder_plan(as_of)
        kpis = [("Net revenue, 28 days", fmt_inr(b.output["net_revenue_curr"]), None),
                ("Contribution margin", f"{b.output['cm_pct_net_curr']:.1f}%", f"{b.output['delta_pp_total']:+.1f} pp vs prior 28 days"),
                ("Cash today", fmt_inr(fc.output["opening_balance"]), None),
                ("13-week low point", fmt_inr(fc.output["min_balance"]), None),
                ("SKUs at stock-out risk", str(sum(1 for p in plans if p.output["stockout_risk"] == "high")), None)]
        kpi_html = '<div class="kz-kpis">' + "".join(
            f'<div class="kz-kpi"><div class="kz-kpi-label">{esc(l)}</div><div class="kz-kpi-value">{esc(v)}</div>'
            + (f'<div class="kz-kpi-delta">{esc(d)}</div>' if d else "") + "</div>" for l, v, d in kpis) + "</div>"
        wk = orch().weekly_brief()
        summary = wk["markdown"].split("> ", 1)[1].split("\n", 1)[0] if "> " in wk["markdown"] else ""
        body = kpi_html + (f'<blockquote class="kz-summary">{esc(summary)}</blockquote>' if summary else "")
        body += '<div class="kz-section">Top five actions</div>' + "".join(self.card(f) for f in wk["top"])
        if wk["rest"]:
            body += (f'<details class="kz-more"><summary>Also worth knowing ({len(wk["rest"])})</summary>'
                     + "".join(self.card(f) for f in wk["rest"]) + "</details>")
        (self.out / f"brief_{as_of}.md").write_text(wk["markdown"], encoding="utf-8")
        body += f'<p class="kz-meta kz-gap"><a href="brief_{as_of}.md" download>Download this brief (Markdown)</a></p>'
        self.page("index.html", body, f"Week ending {as_of:%d %B %Y}")

        # ask: the five example questions answered at build time
        items = []
        for i, q in enumerate(EXAMPLES):
            res = orch().ask(q)
            answer = res["markdown"].split("**Supporting findings**")[0].split("\n", 2)[-1].strip()
            items.append(f'<details class="kz-q"{" open" if i == 0 else ""}><summary>{esc(q)}</summary>'
                         f'<blockquote class="kz-summary">{esc(answer)}</blockquote>'
                         + "".join(self.card(f) for f in res["findings"]) + "</details>")
        self.page("ask.html", "".join(items),
                  "The five example questions, answered by the agents when this snapshot was built. "
                  "Asking your own question needs the Python server (the Streamlit dashboard).")

        # alerts
        al = orch().check_alerts()
        th = self.profile.alert_thresholds
        body = (f'<p class="kz-meta">Thresholds: high stock-out risk or stock below reorder point · competitor price cut of '
                f'{th["competitor_price_cut_pct"]:.0f}% or more · runway under {th["runway_weeks"]:.0f} weeks</p>')
        body += "".join(self.card(f) for f in al["findings"]) or '<p class="kz-meta">No alerts.</p>'
        self.page("alerts.html", body)

        # reorder & cash
        order = {"high": 0, "medium": 1, "low": 2}
        df = pd.DataFrame([{"SKU": c.inputs["sku_id"], "Name": c.inputs["name"], "Risk": c.output["stockout_risk"],
                            "Cover (days)": c.output["days_of_cover"], "Daily demand": c.output["daily_demand"],
                            "On hand": c.output["on_hand"], "In transit": c.output["in_transit"],
                            "Lead time": c.output["lead_time_days"], "Order qty": c.output["order_qty"],
                            "Order by": c.output["order_by"]} for c in plans])
        df = df.assign(_r=df["Risk"].map(order)).sort_values(["_r", "Cover (days)"]).drop(columns="_r")
        ra = t.receivables_ageing(as_of)
        body = '<div class="kz-section">Reorder list</div>' + table(df)
        body += ('<div class="kz-section">13-week cash forecast</div>'
                 + line_chart(fc.output["week_starts"], fc.output["balances"], fc.output.get("buffer_target"))
                 + f'<p class="kz-meta">Formula: {esc(self.wh.scalar("SELECT formula FROM calculation WHERE calc_id = ?", [fc.calc_id]))}</p>')
        body += '<div class="kz-section">Receivables to chase</div>' + table(pd.DataFrame(ra.output["overdue_items"]))
        self.page("reorder.html", body)

        # data sources
        body = '<div class="kz-section">Freshness</div>' + table(freshness(self.wh, today=pd.Timestamp(as_of + timedelta(days=1))))
        body += '<div class="kz-section">Data-quality flags</div>' + table(
            self.wh.df('SELECT source_id, severity, "check", detail FROM dq_flag ORDER BY created_at DESC'))
        body += '<div class="kz-section">Source manifest</div>' + table(self.wh.df(
            "SELECT source_type, path, rows_loaded, status, data_start, data_end FROM source_manifest ORDER BY loaded_at"))
        body = body.replace(str(self.settings.data_dir), "data")
        self.page("sources.html", body, "Every file below went through the seven-step ingestion pipeline.")

        # sku mapping
        pending = skumap.unmapped(self.wh)
        body = ('<p class="kz-meta">Every channel SKU is mapped.</p>' if pending.empty else
                '<div class="kz-section">Waiting for confirmation</div>' + table(pending))
        body += '<div class="kz-section">All mappings</div>' + table(
            self.wh.df("SELECT channel, channel_sku, sku_id, method, confidence FROM sku_map ORDER BY channel, channel_sku"))
        self.page("skus.html", body, "Channel SKU codes matched to the master list.")

        # profile (read-only)
        p = self.profile
        rows = [("Brand", p.brand_name), ("Target contribution margin", f"{p.target_cm_pct:.0f}%"),
                ("Default supplier lead time", f"{p.default_lead_time_days} days"),
                ("Reorder review period", f"{p.review_period_days} days"), ("Service-level z", p.service_level_z),
                ("Competitors watched", ", ".join(p.competitors))] + [(k.replace("_", " ").capitalize(), v) for k, v in p.alert_thresholds.items()]
        self.page("profile.html", table(pd.DataFrame(rows, columns=["Setting", "Value"])),
                  "Read-only in this snapshot. Edit it in the dashboard.")

        # run log
        runs = self.wh.df("SELECT run_id, MIN(started_at) AS started, COUNT(*) AS steps FROM run_log "
                          "GROUP BY run_id ORDER BY started DESC")
        body = ""
        for r in runs.itertuples(index=False):
            steps = self.wh.df("SELECT step_no, agent, action, model_tier, duration_ms FROM run_log WHERE run_id = ? "
                               "ORDER BY step_no", [r.run_id])
            body += f'<details class="kz-q"><summary>{esc(r.run_id)} · {r.steps} steps</summary>{table(steps)}</details>'
        self.page("runlog.html", body, "Every agent step from the runs that built this snapshot.")
        self.wh.close()


def export_site(out: Path, data_dir: Path, end_date: date | None = None) -> Path:
    SiteBuilder(out, data_dir, end_date).build()
    return out
