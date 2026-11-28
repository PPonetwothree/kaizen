"""Bootstrap the demo: generate the synthetic brand, ingest every file through the real pipeline."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from .config import BusinessProfile, Settings
from .data.synthetic import generate
from .ingestion import IngestionPipeline
from .ingestion import skumap
from .warehouse import Warehouse

LOAD_ORDER = ["sku_master", "shopify_orders", "amazon_orders", "flipkart_orders", "inventory", "logistics",
              "meta_ads", "google_ads", "bank_ledger", "market_watch", "competitor_pdf"]


def open_warehouse(settings: Settings | None = None) -> Warehouse:
    settings = settings or Settings()
    return Warehouse(settings.db_path)


def init_demo(settings: Settings | None = None, end_date: date | None = None, reset: bool = True,
              accept_suggestions: bool = True, log=print) -> Warehouse:
    settings = settings or Settings()
    if reset and settings.db_path.exists():
        settings.db_path.unlink()
        wal = settings.db_path.with_suffix(".duckdb.wal")
        if wal.exists():
            wal.unlink()
    sample_dir = settings.data_dir / "sample"
    log(f"Generating SYNTHETIC brand data in {sample_dir} ...")
    paths = generate(sample_dir, end_date=end_date)
    wh = Warehouse(settings.db_path)
    BusinessProfile().save(settings.profile_path) if not settings.profile_path.exists() else None
    pipe = IngestionPipeline(wh, settings.data_dir / "uploads")
    for name in LOAD_ORDER:
        res = pipe.ingest_file(paths[name], rights_note="SYNTHETIC demo data")
        warn = sum(1 for f in res.flags if f["severity"] != "info")
        log(f"  {res.agent:22s} {res.source_type:16s} {res.status:8s} rows={sum(res.rows.values()):>6}  "
            f"flags={warn}" + (f"  redacted={res.redacted_columns}" if res.redacted_columns else ""))
    if accept_suggestions:
        pending = skumap.unmapped(wh)
        for r in pending.itertuples(index=False):
            if r.suggested_sku_id:
                n = skumap.set_mapping(wh, r.channel, r.channel_sku, r.suggested_sku_id)
                log(f"  SKU mapping confirmed (demo auto-accept): {r.channel}:{r.channel_sku} -> {r.suggested_sku_id} ({n} rows)")
    return wh


def ensure_demo(settings: Settings | None = None) -> Warehouse:
    settings = settings or Settings()
    if not Path(settings.db_path).exists():
        return init_demo(settings, log=lambda *_: None)
    return Warehouse(settings.db_path)
