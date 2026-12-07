"""Reproduce the numbers in the Kaizen write-up.

  python experiments/paper_run.py [--end-date 2026-11-03] [--data-dir .paper-data] [--out experiments/results.json]

Everything runs offline (no model calls) on the synthetic brand, seed 7.

1. Ingestion: rows, personal-data columns dropped, SKU mapping, data-quality flags.
2. Weekly brief: findings by agent and status, tool calls, calculations, evidence, run time.
3. The five PRD example questions: routing, lead finding, latency.
4. Critic stress test: copy each approved finding, corrupt it in one of nine ways, and see what the critic does.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaizen.agents.base import AgentContext  # noqa: E402
from kaizen.agents.critic import Critic  # noqa: E402
from kaizen.agents.orchestrator import Orchestrator, classify  # noqa: E402
from kaizen.config import BusinessProfile, Settings  # noqa: E402
from kaizen.demo import init_demo  # noqa: E402
from kaizen.llm.router import ModelRouter  # noqa: E402

QUESTIONS = [
    "Why did contribution margin fall last month?",
    "Can we raise the price of our 200 ml serum by 8% without losing volume?",
    "What did our top 3 competitors change this month?",
    "What should we reorder before the festive sale?",
    "Will we run short of cash in the next 13 weeks?",
]


def numeric_figs(f):
    return [i for i, g in enumerate(f.figures) if not isinstance(g.value, str) and g.fmt != "str"
            and ("{" + g.key + "}") in (f.claim_template + f.action_template)]


# ---- corruptions: each returns a corrupted copy, or None if it does not apply to this finding -----------------
def value_drift(f, rng, other_calcs):
    """The agent states a number 3% off the tool's result, formatted consistently (a self-consistent wrong number)."""
    idx = numeric_figs(f)
    if not idx:
        return None
    i = rng.choice(idx)
    g = f.figures[i]
    v = g.value * 1.03 if g.value else 1.0
    v = round(v) if isinstance(g.value, int) else v
    f.figures[i] = replace(g, value=v)
    return f


def display_drift(f, rng, other_calcs):
    """The value is right, but the text hard-codes a mistyped copy of it instead of using the placeholder."""
    idx = [i for i in numeric_figs(f) if any(c.isdigit() for c in f.figures[i].display)]
    if not idx:
        return None
    g = f.figures[rng.choice(idx)]
    digits = [k for k, c in enumerate(g.display) if c.isdigit()]
    k = rng.choice(digits)
    typo = g.display[:k] + str((int(g.display[k]) + 1) % 10) + g.display[k + 1:]
    ph = "{" + g.key + "}"
    if ph in f.claim_template:
        f.claim_template = f.claim_template.replace(ph, typo, 1)
    else:
        f.action_template = f.action_template.replace(ph, typo, 1)
    return f


def stray_number(f, rng, other_calcs):
    """A number with no calculation behind it is added to the claim."""
    f.claim_template = f.claim_template.rstrip(".") + f", about {rng.choice([12, 18, 25, 40])}% above normal."
    return f


def wrong_citation(f, rng, other_calcs):
    """A figure cites a calculation that does not contain it."""
    idx = numeric_figs(f)
    if not idx or not other_calcs:
        return None
    i = rng.choice(idx)
    f.figures[i] = replace(f.figures[i], calc_id=rng.choice(other_calcs))
    return f


def fake_calc(f, rng, other_calcs):
    """A figure cites a calculation id that was never recorded."""
    idx = numeric_figs(f)
    if not idx:
        return None
    i = rng.choice(idx)
    f.figures[i] = replace(f.figures[i], calc_id="calc_doesnotexist")
    return f


def fake_evidence(f, rng, other_calcs):
    """The finding cites a source pointer that does not exist."""
    f.evidence_ids = list(f.evidence_ids) + ["ev_doesnotexist"]
    return f


def no_evidence(f, rng, other_calcs):
    """The finding cites no sources at all."""
    f.evidence_ids = []
    return f


def flipped_direction(f, rng, other_calcs):
    """Same numbers, opposite meaning: a direction word is flipped."""
    swaps = [("fell", "rose"), ("below", "above"), ("short", "ahead"), ("cut", "raised"), ("loses", "earns"),
             ("drop", "rise"), ("over", "under"), ("down", "up"), ("high", "low")]
    t = f.claim_template
    for a, b in swaps:
        if f" {a} " in t:
            f.claim_template = t.replace(f" {a} ", f" {b} ", 1)
            return f
    return None


def number_in_words(f, rng, other_calcs):
    """An unverified quantity written in words instead of digits."""
    f.claim_template = f.claim_template.rstrip(".") + ", roughly double the usual level."
    return f


CORRUPTIONS = [value_drift, display_drift, stray_number, wrong_citation, fake_calc, fake_evidence, no_evidence,
               flipped_direction, number_in_words]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", type=date.fromisoformat, default=date(2026, 11, 3))
    ap.add_argument("--data-dir", default=str(ROOT / ".paper-data"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results.json"))
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    settings = Settings(data_dir=Path(args.data_dir), llm_mode="offline")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if settings.profile_path.exists():
        settings.profile_path.unlink()
    t0 = time.perf_counter()
    wh = init_demo(settings, end_date=args.end_date, log=lambda *a: None)
    ingest_s = time.perf_counter() - t0
    profile = BusinessProfile.load(settings.profile_path)
    router = ModelRouter(settings)
    out: dict = {"end_date": str(args.end_date), "seed": 7}

    # 1. ingestion
    out["ingestion"] = {
        "seconds": round(ingest_s, 1),
        "sources": wh.df("SELECT source_type, rows_loaded, status FROM source_manifest ORDER BY loaded_at").to_dict("records"),
        "order_lines": int(wh.scalar("SELECT COUNT(*) FROM order_line")),
        "dq_flags": wh.df('SELECT severity, "check", detail FROM dq_flag').to_dict("records"),
        "sku_map": wh.df("SELECT method, COUNT(*) AS n FROM sku_map GROUP BY method").to_dict("records"),
        "doc_chunks": int(wh.scalar("SELECT COUNT(*) FROM doc_chunk")),
        "skus": int(wh.scalar("SELECT COUNT(*) FROM sku")),
    }

    # 2. weekly brief, timed over several runs
    times, res = [], None
    for _ in range(args.repeats):
        t = time.perf_counter()
        res = Orchestrator(wh, settings, profile, router).weekly_brief()
        times.append(time.perf_counter() - t)
    allf = res["all_findings"]
    run_id = res["run_id"]
    out["weekly"] = {
        "seconds_median": round(statistics.median(times), 2), "seconds_all": [round(x, 2) for x in times],
        "findings": len(allf),
        "by_agent": dict(Counter(f.agent for f in allf)),
        "by_kind": dict(Counter(f.kind for f in allf)),
        "by_status": dict(Counter(f.status for f in allf)),
        "by_confidence": dict(Counter(f.confidence for f in allf)),
        "calculations": int(wh.scalar("SELECT COUNT(*) FROM calculation WHERE run_id = ?", [run_id])),
        "evidence": len({e for f in allf for e in f.evidence_ids}),
        "figures": sum(len(f.figures) for f in allf),
        "run_log_steps": int(wh.scalar("SELECT COUNT(*) FROM run_log WHERE run_id = ?", [run_id])),
        "agent_ms": wh.df("SELECT agent, action, duration_ms FROM run_log WHERE run_id = ? ORDER BY step_no", [run_id]).to_dict("records"),
        "top5": [{"area": f.area, "kind": f.kind, "claim": f.claim, "action": f.recommended_action,
                  "confidence": f.confidence, "reason": f.confidence_reason, "impact_inr": round(f.impact_inr)}
                 for f in res["top"]],
        "rest": [{"area": f.area, "kind": f.kind, "claim": f.claim, "confidence": f.confidence,
                  "impact_inr": round(f.impact_inr)} for f in res["rest"]],
    }

    # 3. questions
    qs = []
    for q in QUESTIONS:
        t = time.perf_counter()
        a = Orchestrator(wh, settings, profile, router).ask(q)
        lead = a["findings"][0] if a["findings"] else None
        qs.append({"question": q, "areas": classify(q, router), "seconds": round(time.perf_counter() - t, 2),
                   "lead_kind": lead.kind if lead else None, "answer": lead.claim if lead else None,
                   "action": lead.recommended_action if lead else None,
                   "confidence": lead.confidence if lead else None, "reason": lead.confidence_reason if lead else None,
                   "n_findings": len(a["findings"])})
    out["questions"] = qs

    # 4. critic stress test
    rng = random.Random(7)
    approved = [f for f in allf if f.status == "approved"]
    calcs = wh.df("SELECT calc_id FROM calculation WHERE run_id = ?", [run_id])["calc_id"].tolist()
    ctx = AgentContext.create(wh, settings, profile, router)
    critic = Critic(ctx)
    stress = {}
    for corrupt in CORRUPTIONS:
        counts = Counter()
        for f in approved:
            g = copy.deepcopy(f)
            g.status, g.critic_notes = "draft", []
            mine = {x.calc_id for x in g.figures}
            g = corrupt(g, rng, [c for c in calcs if c not in mine])
            if g is None:
                counts["not_applicable"] += 1
                continue
            critic.review(g)
            counts[g.status] += 1
        stress[corrupt.__name__] = {"doc": corrupt.__doc__, **counts}
    # control: unmodified copies must all pass
    ctl = Counter()
    for f in approved:
        g = copy.deepcopy(f)
        g.status, g.critic_notes = "draft", []
        critic.review(g)
        ctl[g.status] += 1
    stress["control"] = {"doc": "Unmodified copies of the approved findings.", **ctl}
    out["critic_stress"] = {"approved_findings": len(approved), "results": stress}

    wh.close()
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("weekly",)}, default=str)[:400])
    print(json.dumps(out["critic_stress"], indent=1)[:3000])


if __name__ == "__main__":
    main()
