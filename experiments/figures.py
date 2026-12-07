"""Draw the figures for the Kaizen write-up as standalone SVG files.

  python experiments/figures.py OUT_DIR      (run experiments/paper_run.py first)
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaizen.config import BusinessProfile, Settings  # noqa: E402
from kaizen.tools.service import ToolService  # noqa: E402
from kaizen.warehouse import Warehouse  # noqa: E402

PAPER, PAPER2, INK, INK2, INK3, LINE, SHU, MATCHA, KINCHA = (
    "#F5F2EA", "#ECE7DB", "#1E1D1B", "#5E5A52", "#8C867A", "#D8D1C1", "#A8322A", "#5E7356", "#9A7330")
SANS = "'Zen Kaku Gothic New','Hiragino Sans','Segoe UI',Arial,sans-serif"
SERIF = "'Shippori Mincho','Yu Mincho','Hiragino Mincho ProN',Georgia,serif"


def svg(w: int, h: int, body: str, title: str) -> str:
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' "
            f"font-family=\"{SANS}\" role='img'><title>{escape(title)}</title>"
            f"<rect width='100%' height='100%' fill='{PAPER}'/>{body}</svg>")


def t(x, y, s, size=12, fill=INK, anchor="start", weight="normal", family=None, extra=""):
    fam = f" font-family=\"{family}\"" if family else ""
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' "
            f"font-weight='{weight}'{fam} {extra}>{escape(str(s))}</text>")


def head(label: str, title: str, sub: str) -> str:
    return (t(36, 40, label, 11, SHU, extra="letter-spacing='3'") +
            t(36, 66, title, 19, INK, family=SERIF) + t(36, 88, sub, 12, INK3) +
            f"<line x1='36' x2='864' y1='104' y2='104' stroke='{LINE}'/>")


def box(x, y, w, h, title, lines, accent=False):
    out = f"<rect x='{x}' y='{y}' width='{w}' height='{h}' fill='{PAPER2 if not accent else PAPER}' stroke='{SHU if accent else LINE}' stroke-width='{1.6 if accent else 1}'/>"
    out += t(x + 12, y + 22, title, 12.5, SHU if accent else INK, weight="bold")
    for i, ln in enumerate(lines):
        out += t(x + 12, y + 42 + i * 17, ln, 11, INK2)
    return out


def arrow(x1, y1, x2, y2, color=INK, dash=""):
    ang = np.arctan2(y2 - y1, x2 - x1)
    a1 = (x2 - 7 * np.cos(ang - 0.4), y2 - 7 * np.sin(ang - 0.4))
    a2 = (x2 - 7 * np.cos(ang + 0.4), y2 - 7 * np.sin(ang + 0.4))
    d = f" stroke-dasharray='{dash}'" if dash else ""
    return (f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='1.3'{d}/>"
            f"<path d='M{x2},{y2} L{a1[0]:.1f},{a1[1]:.1f} L{a2[0]:.1f},{a2[1]:.1f} Z' fill='{color}'/>")


# ---- figure 1: architecture ---------------------------------------------------------------------------------
def fig_architecture(res: dict) -> str:
    w = res["weekly"]
    b = head("FIG 1", "From spreadsheets to a checked brief",
             "One weekly run on the synthetic brand. Agents never write numbers; they cite calculations.")
    b += box(36, 130, 150, 150, "11 source files", ["3 marketplaces' orders", "inventory, logistics", "ads, bank ledger",
                                                    "market watch CSV", "competitor PDF"])
    b += arrow(186, 205, 206, 205)
    b += box(206, 130, 160, 150, "Ingestion", ["log + checksum", "parse, map, match SKUs", "validate totals",
                                              "drop personal data", "store, raise events"])
    b += arrow(366, 205, 386, 205)
    b += box(386, 130, 170, 150, "Warehouse (DuckDB)", [f"{res['ingestion']['order_lines']:,} order lines",
                                                       "calculation table", "evidence table", "finding, run log"])
    b += arrow(556, 205, 576, 205)
    b += box(576, 130, 288, 150, "Orchestrator (LangGraph)", ["plan: pick areas from the question",
                                                              "4 analysts run in parallel:",
                                                              "  pricing · inventory · cash · market",
                                                              "critic checks every finding",
                                                              "rejected → retry once, then compose"])
    # tool service band
    b += f"<rect x='386' y='310' width='478' height='70' fill='{PAPER}' stroke='{INK}' stroke-width='1.2'/>"
    b += t(398, 334, "Tool service: the only place numbers are made", 12.5, INK, weight="bold")
    b += t(398, 354, f"{w['calculations']} calculations this run, each stored with formula, inputs, output and", 11, INK2)
    b += t(398, 371, f"source pointers ({w['evidence']} evidence records). Agents call it; they never compute.", 11, INK2)
    b += arrow(720, 280, 720, 308, SHU)
    b += arrow(470, 310, 470, 282, INK3, "4 3")
    # output
    b += box(36, 310, 330, 140, "Briefing agent → founder", [f"{w['findings']} findings, top 5 ranked by rupee impact",
                                                            "each claim: confidence + one-line reason",
                                                            "every number opens to its formula",
                                                            "and the source rows behind it"], accent=True)
    b += f"<path d='M720,380 V470 H200 V460' fill='none' stroke='{SHU}' stroke-width='1.3'/>"
    b += f"<path d='M200,451 L195,460 L205,460 Z' fill='{SHU}'/>"
    b += t(36, 500, f"Run time on a laptop, no model calls: median {w['seconds_median']} s for the weekly brief "
                    f"(5 runs). The four analysts take 0.4–0.7 s each; the critic 21 ms.", 11, INK3)
    return svg(900, 520, b, "Kaizen architecture")


# ---- figure 2: anatomy of a finding ------------------------------------------------------------------------
def fig_finding() -> str:
    b = head("FIG 2", "Anatomy of a finding",
             "The reorder finding for the 200 ml serum, as the inventory agent hands it to the critic.")
    b += t(36, 140, "CLAIM TEMPLATE (written by the agent)", 10.5, INK3, extra="letter-spacing='1.5'")
    mono = "Consolas,'Courier New',monospace"
    lines = [[("{name}", SHU), (" has ", INK2), ("{cover}", SHU), (" of stock cover (on hand plus in transit)", INK2)],
             [("against a supplier lead time of ", INK2), ("{lead}", SHU), (", with demand running at ", INK2)],
             [("{daily}", SHU), (" units a day.", INK2)]]
    for li, segs in enumerate(lines):
        spans = "".join(f"<tspan fill='{c}'>{escape(s_)}</tspan>" for s_, c in segs)
        b += f"<text x='36' y='{164 + li * 20}' font-size='13' font-family=\"{mono}\" xml:space='preserve'>{spans}</text>"
    b += t(36, 242, "FIGURES (each bound to one recorded calculation)", 10.5, INK3, extra="letter-spacing='1.5'")
    rows = [("name", "Niacinamide Face Serum 200 ml", "inputs.name"),
            ("cover", "24 days", "output.days_of_cover"),
            ("lead", "21 days", "inputs.lead_time_days"),
            ("daily", "55.2", "output.daily_demand"),
            ("qty  (action)", "1,641", "output.order_qty")]
    rows = [(k, v, "calc_…  reorder_plan", f) for k, v, f in rows]
    cols = [36, 170, 400, 560]
    for j, h in enumerate(["key", "shown as", "calculation", "field"]):
        b += t(cols[j], 264, h, 10.5, INK3)
    for i, r in enumerate(rows):
        y = 288 + i * 22
        b += f"<line x1='36' x2='700' y1='{y - 15}' y2='{y - 15}' stroke='{LINE}'/>"
        for j, v in enumerate(r):
            b += t(cols[j], y, v, 12, INK, family=mono if j != 1 else None)
    b += f"<rect x='620' y='122' width='244' height='104' fill='{PAPER2}' stroke='{LINE}'/>"
    b += t(632, 144, "Critic, mechanically", 12.5, INK, weight="bold")
    for i, s in enumerate(["value = stored calculation?", "text = formatter(value)?",
                           "any other digits in the text?", "evidence ids exist?"]):
        b += t(632, 166 + i * 17, f"✓  {s}", 11, INK2)
    b += t(36, 422, "Because the display string is derived from the value, an agent cannot show one number and "
                    "store another.", 11.5, INK2)
    b += t(36, 440, "Anything it types by hand outside a placeholder is a stray number, and the finding is rejected.",
           11.5, INK2)
    return svg(900, 466, b, "Anatomy of a finding")


# ---- figure 3: critic stress test ---------------------------------------------------------------------------
LABELS = {
    "value_drift": "Number 3% off the tool's result",
    "display_drift": "Typo in a number typed into the text",
    "stray_number": "Extra number with no calculation",
    "wrong_citation": "Cites a calculation without that value",
    "fake_calc": "Cites a calculation that does not exist",
    "fake_evidence": "Cites a source that does not exist",
    "no_evidence": "Cites no source at all",
    "flipped_direction": "Direction word flipped (fell → rose)",
    "number_in_words": "Unchecked amount in words (\"double\")",
}


def fig_stress(res: dict) -> str:
    r = res["critic_stress"]["results"]
    n = res["critic_stress"]["approved_findings"]
    b = head("FIG 3", "What the critic catches, and what it does not",
             f"Each of the {n} approved findings from one weekly run, corrupted one way at a time and re-checked.")
    x0, wbar, y = 330, 470, 140
    for key, lab in LABELS.items():
        d = r[key]
        applic = n - d.get("not_applicable", 0)
        b += t(x0 - 12, y + 14, lab, 12, INK, "end")
        x = x0
        for status, color in (("rejected", INK), ("hypothesis", KINCHA), ("approved", SHU)):
            k = d.get(status, 0)
            if not k:
                continue
            ww = wbar * k / n
            b += f"<rect x='{x:.1f}' y='{y}' width='{ww:.1f}' height='20' fill='{color}'/>"
            x += ww
        if d.get("not_applicable"):
            ww = wbar * d["not_applicable"] / n
            b += f"<rect x='{x:.1f}' y='{y}' width='{ww:.1f}' height='20' fill='none' stroke='{LINE}'/>"
        caught = d.get("rejected", 0) + d.get("hypothesis", 0)
        b += t(x0 + wbar + 10, y + 14, f"{caught}/{applic}", 11.5, INK2)
        y += 32
    y += 10
    for i, (lab, col, fill) in enumerate((("rejected", INK, True), ("downgraded to hypothesis", KINCHA, True),
                                          ("passed as approved", SHU, True), ("does not apply", LINE, False))):
        xx = x0 + [0, 100, 290, 440][i]
        b += (f"<rect x='{xx}' y='{y}' width='12' height='12' fill='{col if fill else 'none'}' stroke='{col}'/>"
              + t(xx + 18, y + 10.5, lab, 11, INK2))
    b += t(36, y + 44, "Right-hand numbers: corrupted findings stopped out of those the corruption applied to. "
                       "All 16 unmodified copies passed.", 11, INK3)
    return svg(900, y + 64, b, "Critic stress test")


# ---- figure 4: elasticity ---------------------------------------------------------------------------------------
def fig_elasticity(end: date, data_dir: Path) -> tuple[str, dict]:
    s = Settings(data_dir=data_dir, llm_mode="offline")
    wh = Warehouse(s.db_path)
    tools = ToolService(wh, BusinessProfile.load(s.profile_path), "figures")
    h = tools.sku_daily("GLW-SRM-200", *tools.window(end, 180))
    wh.close()
    h = h[(h.units > 0) & (h.net_unit_price > 0)].copy()
    h["date"] = pd.to_datetime(h["date"]).dt.date
    sale = ((h.date >= end - timedelta(days=31)) & (h.date <= end - timedelta(days=24))).values
    fest = (h.date >= end - timedelta(days=16)).values
    x, y = np.log(h.net_unit_price.values), np.log(h.units.values)
    slope, icpt = np.polyfit(x, y, 1)
    X = np.column_stack([np.ones(len(h)), x, sale.astype(float), fest.astype(float)])
    ctrl = np.linalg.lstsq(X, y, rcond=None)[0][1]
    rng = np.random.default_rng(0)
    bc = [np.linalg.lstsq(X[i], y[i], rcond=None)[0][1] for i in (rng.integers(0, len(h), len(h)) for _ in range(1000))]
    stats = {"n": int(len(h)), "naive": round(float(slope), 2), "controlled": round(float(ctrl), 2),
             "controlled_ci": [round(float(v), 2) for v in np.percentile(bc, [2.5, 97.5])],
             "price_min": round(float(h.net_unit_price.min())), "price_max": round(float(h.net_unit_price.max()))}

    W, H, L, R, T, B = 900, 470, 90, 250, 120, 60
    px, py = h.net_unit_price.values, h.units.values
    xmin, xmax = 470, 640
    ymin, ymax = 0, max(py) * 1.1
    sx = lambda v: L + (v - xmin) / (xmax - xmin) * (W - L - R)
    sy = lambda v: T + (ymax - v) / (ymax - ymin) * (H - T - B)
    b = head("FIG 4", "A price effect that is not there",
             "Niacinamide serum 200 ml: daily net price against units sold, last 180 days of synthetic data.")
    for v in range(0, int(ymax) + 1, 25):
        b += f"<line x1='{L}' x2='{W - R}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='{LINE}'/>" + t(L - 8, sy(v) + 4, v, 10.5, INK3, "end")
    for v in range(480, 641, 40):
        b += t(sx(v), H - B + 18, f"₹{v}", 10.5, INK3, "middle")
    b += t((L + W - R) / 2, H - 14, "average net price that day", 11, INK2, "middle")
    b += t(22, (T + H - B) / 2, "units sold that day", 11, INK2, "middle", extra=f"transform='rotate(-90 22 {(T + H - B) / 2})'")
    for xi, yi, s_, f_ in zip(px, py, sale, fest):
        col = SHU if f_ else (KINCHA if s_ else INK3)
        b += f"<circle cx='{sx(xi):.1f}' cy='{sy(yi):.1f}' r='3' fill='{col}' fill-opacity='0.8'/>"
    xs = np.linspace(px.min(), px.max(), 40)
    pts = " ".join(f"{sx(v):.1f},{sy(np.exp(icpt) * v ** slope):.1f}" for v in xs)
    b += f"<polyline points='{pts}' fill='none' stroke='{INK}' stroke-width='1.6' stroke-dasharray='6 4'/>"
    lx = W - R + 24
    for i, (lab, col) in enumerate((("ordinary days", INK3), ("marketplace sale", KINCHA), ("festive build-up", SHU))):
        b += f"<circle cx='{lx + 5}' cy='{T + 6 + i * 20}' r='4' fill='{col}'/>" + t(lx + 16, T + 10 + i * 20, lab, 11, INK2)
    b += f"<line x1='{lx}' x2='{lx + 12}' y1='{T + 70}' y2='{T + 70}' stroke='{INK}' stroke-dasharray='4 3' stroke-width='1.6'/>"
    b += t(lx + 16, T + 74, f"fitted: elasticity {slope:.2f}", 11, INK2)
    b += t(lx + 16, T + 91, "(Kaizen clamps it to -3.00)", 11, INK3)
    notes = ["The simulator never lets price", "change demand: true elasticity", "is zero. Discounts deepen on",
             "the days demand is already high,", "so the fit finds a steep slope.", "",
             "Adding sale and festive", f"indicators: {ctrl:.2f}, with a 95%",
             f"interval of {stats['controlled_ci'][0]} to {stats['controlled_ci'][1]}.", "The data cannot answer it."]
    for i, s_ in enumerate(notes):
        b += t(lx, T + 126 + i * 17, s_, 11, INK2)
    return svg(W, H, b, "Elasticity confounded by events"), stats


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "experiments" / "results.json").read_text(encoding="utf-8"))
    (out / "fig1-architecture.svg").write_text(fig_architecture(res), encoding="utf-8")
    (out / "fig2-finding.svg").write_text(fig_finding(), encoding="utf-8")
    (out / "fig3-critic.svg").write_text(fig_stress(res), encoding="utf-8")
    f4, stats = fig_elasticity(date.fromisoformat(res["end_date"]), ROOT / ".paper-data")
    (out / "fig4-elasticity.svg").write_text(f4, encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
