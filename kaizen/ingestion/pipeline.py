"""Ingestion pipeline — the same seven steps for every source (PRD: Data ingestion).

1 manifest -> 2 parse -> 3 map + SKU reconcile -> 4 validate -> 5 redact -> 6 store -> 7 change event.
Four ingestion agents share it: internal data, structured data, document, web & news.
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..warehouse.db import Warehouse, dumps, new_id
from . import documents, redact, skumap
from .templates import Mapped, detect

AGENT_NAMES = {"internal": "Internal data agent", "structured": "Structured data agent",
               "document": "Document agent", "web_news": "Web and news agent"}

NATURAL_KEYS = {
    "order_line": ["order_id", "line_no"], "shipment": ["order_id"], "return_line": ["order_id", "sku_id"],
    "inventory_snapshot": ["date", "sku_id", "location"], "ad_spend": ["date", "platform", "campaign"],
    "cash_txn": ["txn_id"], "market_event": ["event_id"], "sku": ["sku_id"],
}
DAILY_TABLES = {"order_line", "inventory_snapshot", "ad_spend"}


@dataclass
class IngestResult:
    source_id: str
    path: str
    source_type: str
    agent: str
    status: str
    rows: dict[str, int] = field(default_factory=dict)
    flags: list[dict] = field(default_factory=list)
    redacted_columns: list[str] = field(default_factory=list)


class IngestionPipeline:
    def __init__(self, wh: Warehouse, uploads_dir: str | Path):
        self.wh = wh
        self.uploads = Path(uploads_dir)
        self.uploads.mkdir(parents=True, exist_ok=True)

    # ---- helpers --------------------------------------------------------------
    def _flag(self, source_id: str, severity: str, check: str, detail: str, flags: list[dict]) -> None:
        f = {"flag_id": new_id("dq"), "source_id": source_id, "severity": severity, "check": check,
             "detail": detail, "created_at": datetime.now()}
        self.wh.insert_row("dq_flag", f)
        flags.append(f)

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        if path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path, dtype=str)
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    # ---- main entry -------------------------------------------------------------
    def ingest_file(self, path: str | Path, owner: str = "founder", rights_note: str = "Brand's own data") -> IngestResult:
        path = Path(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        dup = self.wh.scalar("SELECT source_id FROM source_manifest WHERE sha256 = ? AND status = 'loaded'", [sha])
        if dup:
            return IngestResult(dup, str(path), "duplicate", "-", "skipped_duplicate")

        source_id = new_id("src")
        original = self.uploads / f"{source_id}{path.suffix.lower()}"
        shutil.copy2(path, original)                       # keep the original so any number can be re-checked
        flags: list[dict] = []

        if path.suffix.lower() == ".pdf":
            return self._ingest_pdf(path, original, source_id, sha, owner, rights_note)

        raw = self._read(path)
        tmpl = detect(list(raw.columns))
        if tmpl is None:
            self._flag(source_id, "error", "detect", f"Unrecognised columns: {list(raw.columns)[:8]}", flags)
            self._manifest(source_id, path, original, "unknown", owner, rights_note, sha, 0, "failed", None, None)
            return IngestResult(source_id, str(path), "unknown", "-", "failed", flags=flags)

        # Step 5 happens before mapping too: PII columns never reach the warehouse.
        raw, dropped = redact.drop_pii(raw, keep=tmpl.signature)
        mapped: Mapped = tmpl.mapper(raw)
        for note in mapped.notes or []:
            self._flag(source_id, "info", "assumption", note, flags)

        # Step 3b: SKU reconciliation for order sources
        if "order_line" in mapped.tables and mapped.channel:
            ol = mapped.tables["order_line"]
            mapping = skumap.reconcile(self.wh, mapped.channel, ol["channel_sku"].dropna().unique().tolist())
            ol["sku_id"] = ol["channel_sku"].map(mapping)
            missing = ol[ol["sku_id"].isna()]
            if not missing.empty:
                self._flag(source_id, "warning", "sku_mapping",
                           f"{missing['channel_sku'].nunique()} {mapped.channel} SKU(s) unmapped "
                           f"({len(missing)} rows): {', '.join(sorted(missing['channel_sku'].unique())[:5])}", flags)

        # Step 4: validation
        if mapped.raw_total is not None and mapped.mapped_total is not None:
            if abs(mapped.raw_total - mapped.mapped_total) > max(1.0, abs(mapped.raw_total) * 1e-6):
                self._flag(source_id, "error", "totals",
                           f"Mapped total {mapped.mapped_total:.2f} != source total {mapped.raw_total:.2f}", flags)
        for table, frame in mapped.tables.items():
            self._validate(source_id, table, frame, flags)
        if any(f["severity"] == "error" for f in flags):
            self._manifest(source_id, path, original, tmpl.name, owner, rights_note, sha, 0, "failed", None, None)
            return IngestResult(source_id, str(path), tmpl.name, AGENT_NAMES[tmpl.agent], "failed", flags=flags,
                                redacted_columns=dropped)

        # Step 5b: redact free text that will be stored
        for frame in mapped.tables.values():
            for col in ("detail", "reason", "counterparty"):
                if col in frame.columns:
                    frame[col] = frame[col].astype(str).map(lambda t: redact.redact_text(t)[0])

        if "market_event" in mapped.tables:
            self._tag_market(mapped.tables["market_event"])

        # Step 6: store (dedupe on natural key against what is already loaded)
        rows: dict[str, int] = {}
        dmin = dmax = None
        for table, frame in mapped.tables.items():
            frame = frame.copy()
            if table != "sku":
                frame["source_id"] = source_id
            frame = frame.drop_duplicates(subset=[k for k in NATURAL_KEYS.get(table, []) if k in frame.columns] or None)
            if table == "sku":
                self.wh.execute("DELETE FROM sku WHERE sku_id IN (SELECT UNNEST(?))", [frame["sku_id"].tolist()])
            if table == "market_event":
                frame["event_id"] = [f"{source_id}_{e}" for e in frame["event_id"]]
            rows[table] = self.wh.insert_df(table, frame)
            if "date" in frame.columns and frame["date"].notna().any():
                lo, hi = min(frame["date"].dropna()), max(frame["date"].dropna())
                dmin = lo if dmin is None else min(dmin, lo)
                dmax = hi if dmax is None else max(dmax, hi)
        self._manifest(source_id, path, original, tmpl.name, owner, rights_note, sha, sum(rows.values()), "loaded", dmin, dmax)

        # Step 7: change event for the orchestrator
        self.wh.insert_row("change_event", {
            "event_id": new_id("chg"), "type": "new_data",
            "detail": dumps({"source_id": source_id, "source_type": tmpl.name, "rows": rows, "data_end": dmax}),
            "created_at": datetime.now(), "processed": False,
        })
        return IngestResult(source_id, str(path), tmpl.name, AGENT_NAMES[tmpl.agent], "loaded", rows, flags, dropped)

    # ---- steps ------------------------------------------------------------------
    def _validate(self, source_id: str, table: str, frame: pd.DataFrame, flags: list[dict]) -> None:
        if frame.empty:
            return
        key = [k for k in NATURAL_KEYS.get(table, []) if k in frame.columns]
        if key:
            d = int(frame.duplicated(subset=key).sum())
            if d:
                self._flag(source_id, "warning", "duplicates", f"{table}: {d} duplicate rows on {key} dropped", flags)
        if "date" in frame.columns:
            bad = int(frame["date"].isna().sum())
            if bad:
                self._flag(source_id, "error" if bad > 0.05 * len(frame) else "warning", "types",
                           f"{table}: {bad} rows with unparseable dates", flags)
            dates = frame["date"].dropna()
            if table in DAILY_TABLES and not dates.empty:
                days = pd.date_range(min(dates), max(dates), freq="D").date
                gaps = sorted(set(days) - set(dates))
                if gaps:
                    self._flag(source_id, "warning", "missing_days",
                               f"{table}: {len(gaps)} day(s) with no rows, e.g. {gaps[0]}", flags)
        for col in ("qty", "on_hand"):
            if col in frame.columns:
                neg = int((pd.to_numeric(frame[col], errors="coerce") < 0).sum())
                if neg:
                    self._flag(source_id, "warning", "negative_values", f"{table}.{col}: {neg} negative values", flags)
        for col in ("gross_price", "spend", "amount", "ship_cost", "cogs"):
            if col in frame.columns:
                nulls = int(pd.to_numeric(frame[col], errors="coerce").isna().sum())
                if nulls:
                    self._flag(source_id, "error" if nulls > 0.05 * len(frame) else "warning", "types",
                               f"{table}.{col}: {nulls} missing or non-numeric values", flags)

    def _tag_market(self, frame: pd.DataFrame) -> None:
        """Web & news agent tagging (rules; a local model can refine relevance/sentiment)."""
        skus = set(self.wh.df("SELECT sku_id FROM sku")["sku_id"])
        rel, sent = [], []
        for r in frame.itertuples(index=False):
            score = 0.4
            if r.our_sku_id in skus:
                score = 1.0
            elif r.type == "policy":
                score = 0.7
            rel.append(score)
            text = f"{r.type} {r.detail}".lower()
            if r.type == "launch" or (r.type == "price" and (r.price_new or 0) < (r.price_old or 0)) or "cut" in text:
                sent.append("threat")
            elif "raise" in text and r.type == "price":
                sent.append("opportunity")
            else:
                sent.append("neutral")
        frame["relevance"] = rel
        frame["sentiment"] = sent

    def _ingest_pdf(self, path, original, source_id, sha, owner, rights_note) -> IngestResult:
        flags: list[dict] = []
        chunks = documents.pdf_chunks(path)
        if not chunks:
            self._flag(source_id, "error", "parse", "No extractable text (scanned PDF? OCR is a later phase)", flags)
            self._manifest(source_id, path, original, "pdf", owner, rights_note, sha, 0, "failed", None, None)
            return IngestResult(source_id, str(path), "pdf", AGENT_NAMES["document"], "failed", flags=flags)
        n_red = 0
        for c in chunks:
            c["text"], n = redact.redact_text(c["text"])
            n_red += n
        if n_red:
            self._flag(source_id, "info", "redaction", f"{n_red} personal-data tokens redacted", flags)
        embs = documents.embed([c["text"] for c in chunks])
        doc_id = path.stem
        frame = pd.DataFrame([{"chunk_id": f"{source_id}_c{i:03d}", "doc_id": doc_id, "page": c["page"],
                               "section": c["section"], "text": c["text"], "embedding": e, "source_id": source_id}
                              for i, (c, e) in enumerate(zip(chunks, embs))])
        n = self.wh.insert_df("doc_chunk", frame)
        self._manifest(source_id, path, original, "pdf", owner, rights_note, sha, n, "loaded", None, None)
        self.wh.insert_row("change_event", {"event_id": new_id("chg"), "type": "new_data",
                                            "detail": dumps({"source_id": source_id, "source_type": "pdf", "chunks": n}),
                                            "created_at": datetime.now(), "processed": False})
        return IngestResult(source_id, str(path), "pdf", AGENT_NAMES["document"], "loaded", {"doc_chunk": n}, flags)

    def _manifest(self, source_id, path, original, stype, owner, rights, sha, rows, status, dmin, dmax) -> None:
        self.wh.insert_row("source_manifest", {
            "source_id": source_id, "path": str(path), "original_copy": str(original), "source_type": stype,
            "owner": owner, "rights_note": rights, "sha256": sha, "rows_loaded": rows, "status": status,
            "data_start": dmin, "data_end": dmax, "loaded_at": datetime.now(),
        })


def freshness(wh: Warehouse, today=None) -> pd.DataFrame:
    """Freshness per source type (FR-03): hours since the latest data point."""
    today = pd.Timestamp(today or datetime.now())
    df = wh.df("""SELECT source_type, MAX(data_end) AS data_end, MAX(loaded_at) AS loaded_at, SUM(rows_loaded) AS rows
                  FROM source_manifest WHERE status = 'loaded' GROUP BY source_type ORDER BY source_type""")
    if df.empty:
        return df
    sla = {"shopify_orders": 24, "amazon_orders": 24, "flipkart_orders": 24, "meta_ads": 24, "google_ads": 24,
           "inventory": 24, "logistics": 48, "bank_ledger": 24 * 7, "market_watch": 24 * 7}
    ages, status = [], []
    for r in df.itertuples(index=False):
        if pd.isna(r.data_end):
            ages.append(None); status.append("n/a"); continue
        age = (today.normalize() - pd.Timestamp(r.data_end)).total_seconds() / 3600 - 24  # data for day D is complete at D+1
        age = max(age, 0.0)
        ages.append(round(age, 0))
        limit = sla.get(r.source_type)
        status.append("fresh" if limit is None or age <= limit else "stale")
    df["age_hours"] = ages
    df["freshness"] = status
    return df
