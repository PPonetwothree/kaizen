"""Command line entry point.

  python -m kaizen init-demo [--end-date YYYY-MM-DD]   generate the synthetic brand and ingest it
  python -m kaizen ingest FILE [FILE ...]              run files through the ingestion pipeline
  python -m kaizen brief                               Flow B: weekly brief
  python -m kaizen ask "question"                      Flow A: question
  python -m kaizen alerts                              Flow C: proactive alerts
  python -m kaizen status                              data freshness, quality flags, model routing
  python -m kaizen export [--out site]                 build the static, read-only site (for Netlify)
  python -m kaizen schedule                            run the weekly brief every Sunday 23:00 (APScheduler if installed)
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timedelta

from .config import Settings


def _console_utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _console_utf8()
    p = argparse.ArgumentParser(prog="kaizen", description="Multi-agent decision copilot for D2C brands")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("init-demo")
    d.add_argument("--end-date", type=date.fromisoformat, default=None)
    i = sub.add_parser("ingest")
    i.add_argument("files", nargs="+")
    sub.add_parser("brief")
    a = sub.add_parser("ask")
    a.add_argument("question")
    sub.add_parser("alerts")
    sub.add_parser("status")
    sub.add_parser("schedule")
    e = sub.add_parser("export")
    e.add_argument("--out", default="site")
    e.add_argument("--data-dir", default=".site-data")
    e.add_argument("--end-date", type=date.fromisoformat, default=None)
    args = p.parse_args(argv)
    settings = Settings()

    if args.cmd == "init-demo":
        from .demo import init_demo
        init_demo(settings, end_date=args.end_date).close()
        print(f"Warehouse ready at {settings.db_path}")
        return 0

    if args.cmd == "export":
        from pathlib import Path
        from .export import export_site
        out = export_site(Path(args.out).resolve(), Path(args.data_dir).resolve(), args.end_date)
        print(f"Static site written to {out}")
        return 0

    from .demo import ensure_demo
    wh = ensure_demo(settings)

    if args.cmd == "ingest":
        from .ingestion import IngestionPipeline
        pipe = IngestionPipeline(wh, settings.data_dir / "uploads")
        for f in args.files:
            r = pipe.ingest_file(f)
            print(f"{f}: {r.source_type} via {r.agent} -> {r.status} {r.rows}")
            for fl in r.flags:
                print(f"   [{fl['severity']}] {fl['check']}: {fl['detail']}")
        return 0

    if args.cmd == "status":
        import pandas as pd
        from .ingestion.pipeline import freshness
        from .llm.router import ModelRouter, month_spend
        print(freshness(wh).to_string(index=False))
        print(wh.df('SELECT severity, "check", detail FROM dq_flag').to_string(index=False))
        print(ModelRouter(settings, month_spend(wh)).status())
        return 0

    from .agents.orchestrator import Orchestrator
    t0 = time.perf_counter()
    if args.cmd == "brief":
        res = Orchestrator(wh, settings).weekly_brief()
    elif args.cmd == "ask":
        res = Orchestrator(wh, settings).ask(args.question)
    elif args.cmd == "alerts":
        res = Orchestrator(wh, settings).check_alerts()
    elif args.cmd == "schedule":
        return _schedule(settings)
    else:  # pragma: no cover
        p.error("unknown command")
    print(res["markdown"])
    print(f"\n[run {res['run_id']} · {time.perf_counter() - t0:.1f} s · saved to {settings.reports_dir}]")
    return 0


def _schedule(settings: Settings) -> int:
    from .agents.orchestrator import Orchestrator
    from .demo import ensure_demo

    def job():
        wh = ensure_demo(settings)
        res = Orchestrator(wh, settings).weekly_brief()
        print(f"[{datetime.now():%Y-%m-%d %H:%M}] weekly brief {res['brief_id']} written")
        Orchestrator(wh, settings).check_alerts()
        wh.close()

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler  # type: ignore
        s = BlockingScheduler()
        s.add_job(job, "cron", day_of_week="sun", hour=23, minute=0)
        print("Scheduled: weekly brief every Sunday 23:00 (Ctrl+C to stop)")
        s.start()
    except ImportError:
        print("APScheduler not installed; falling back to a simple loop (or use cron / Task Scheduler with `brief`).")
        while True:
            now = datetime.now()
            nxt = (now + timedelta(days=(6 - now.weekday()) % 7)).replace(hour=23, minute=0, second=0, microsecond=0)
            if nxt <= now:
                nxt += timedelta(days=7)
            time.sleep((nxt - now).total_seconds())
            job()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
