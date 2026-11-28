"""Thin DuckDB wrapper: one shared store for structured rows, evidence, calculations and findings."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd

SCHEMA = Path(__file__).with_name("schema.sql")

# Tables and columns that evidence pointers may reference (allowlist; evidence SQL is never free-form).
EVIDENCE_TABLES = {
    "order_line": {"order_id", "date", "channel", "sku_id", "status", "source_id"},
    "shipment": {"order_id", "date", "channel", "sku_id", "status", "source_id"},
    "return_line": {"order_id", "date", "sku_id", "type", "source_id"},
    "inventory_snapshot": {"date", "sku_id", "location", "source_id"},
    "ad_spend": {"date", "platform", "campaign", "sku_id", "source_id"},
    "cash_txn": {"date", "due_date", "type", "counterparty", "status", "source_id"},
    "market_event": {"event_id", "date", "competitor", "type", "our_sku_id", "source_id"},
    "sku": {"sku_id"},
}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _json_default(o: Any):
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dumps(o: Any) -> str:
    return json.dumps(o, default=_json_default, ensure_ascii=False)


class Warehouse:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(self.path)
        self._lock = threading.RLock()
        self.init_schema()

    # ---- basics -------------------------------------------------------------
    def init_schema(self) -> None:
        with self._lock:
            self.con.execute(SCHEMA.read_text(encoding="utf-8"))

    def cursor(self) -> duckdb.DuckDBPyConnection:
        return self.con.cursor()

    def df(self, sql: str, params: Iterable[Any] | None = None) -> pd.DataFrame:
        with self._lock:
            cur = self.con.cursor()
            try:
                return cur.execute(sql, list(params or [])).df()
            finally:
                cur.close()

    def scalar(self, sql: str, params: Iterable[Any] | None = None) -> Any:
        with self._lock:
            row = self.con.execute(sql, list(params or [])).fetchone()
        return row[0] if row else None

    def execute(self, sql: str, params: Iterable[Any] | None = None) -> None:
        with self._lock:
            self.con.execute(sql, list(params or []))

    def insert_df(self, table: str, frame: pd.DataFrame) -> int:
        if frame.empty:
            return 0
        cols = self.df(f"SELECT * FROM {table} LIMIT 0").columns.tolist()
        frame = frame.reindex(columns=cols)
        with self._lock:
            self.con.register("_incoming", frame)
            try:
                quoted = ", ".join(f'"{c}"' for c in cols)
                self.con.execute(f"INSERT INTO {table} ({quoted}) SELECT {quoted} FROM _incoming")
            finally:
                self.con.unregister("_incoming")
        return len(frame)

    def insert_row(self, table: str, row: dict[str, Any]) -> None:
        cols = list(row)
        quoted = ", ".join(f'"{c}"' for c in cols)
        marks = ", ".join("?" for _ in cols)
        self.execute(f"INSERT INTO {table} ({quoted}) VALUES ({marks})", [row[c] for c in cols])

    def table_count(self, table: str) -> int:
        return int(self.scalar(f"SELECT COUNT(*) FROM {table}"))

    def close(self) -> None:
        self.con.close()

    # ---- evidence -----------------------------------------------------------
    def add_evidence(self, kind: str, ref: dict[str, Any], description: str) -> str:
        if kind == "rows":
            table = ref.get("table")
            allowed = EVIDENCE_TABLES.get(table)
            if allowed is None:
                raise ValueError(f"evidence table not allowed: {table}")
            bad = set(ref.get("filters", {})) - allowed - {"date_from", "date_to"}
            if bad:
                raise ValueError(f"evidence filter columns not allowed: {bad}")
        evidence_id = new_id("ev")
        self.insert_row("evidence", {
            "evidence_id": evidence_id, "kind": kind, "ref": dumps(ref),
            "description": description, "created_at": datetime.now(),
        })
        return evidence_id

    def evidence_rows(self, evidence_id: str, limit: int = 200) -> tuple[dict, pd.DataFrame]:
        """Resolve an evidence pointer back to the source rows / chunk it refers to."""
        rec = self.df("SELECT * FROM evidence WHERE evidence_id = ?", [evidence_id])
        if rec.empty:
            raise KeyError(evidence_id)
        meta = rec.iloc[0].to_dict()
        ref = json.loads(meta["ref"])
        if meta["kind"] == "rows":
            table = ref["table"]
            clauses, params = [], []
            for col, val in ref.get("filters", {}).items():
                if col == "date_from":
                    clauses.append('"date" >= ?'); params.append(val)
                elif col == "date_to":
                    clauses.append('"date" <= ?'); params.append(val)
                elif isinstance(val, list):
                    clauses.append(f'"{col}" IN ({", ".join("?" for _ in val)})'); params.extend(val)
                else:
                    clauses.append(f'"{col}" = ?'); params.append(val)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            return meta, self.df(f"SELECT * FROM {table}{where} LIMIT {int(limit)}", params)
        if meta["kind"] == "doc":
            return meta, self.df(
                "SELECT doc_id, page, section, text FROM doc_chunk WHERE chunk_id = ?", [ref.get("chunk_id")]
            )
        return meta, pd.DataFrame([ref])
