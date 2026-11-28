"""SKU reconciliation across channels (FR-02)."""
from __future__ import annotations

import difflib
import re

import pandas as pd

from ..warehouse.db import Warehouse

CHANNEL_PREFIXES = ("amz", "fk", "flp", "shp", "shop", "az")
AUTO_ACCEPT = 0.88


def normalize(code: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(code).lower())
    for p in CHANNEL_PREFIXES:
        if s.startswith(p) and len(s) > len(p) + 3:
            s = s[len(p):]
            break
    return s


def best_match(channel_sku: str, skus: pd.DataFrame) -> tuple[str | None, float, str]:
    """Return (sku_id, confidence, method)."""
    ids = skus["sku_id"].tolist()
    if channel_sku in ids:
        return channel_sku, 1.0, "exact"
    n = normalize(channel_sku)
    for sid in ids:
        if normalize(sid) == n:
            return sid, 0.97, "normalized"
    best, score = None, 0.0
    for sid, name in zip(skus["sku_id"], skus["name"]):
        s = max(difflib.SequenceMatcher(None, n, normalize(sid)).ratio(),
                difflib.SequenceMatcher(None, n, re.sub(r"[^a-z0-9]", "", str(name).lower())).ratio())
        if s > score:
            best, score = sid, s
    return best, round(score, 2), "fuzzy"


def reconcile(wh: Warehouse, channel: str, channel_skus: list[str]) -> dict[str, str | None]:
    """Map channel SKUs to master sku_ids, persisting decisions in sku_map. Returns {channel_sku: sku_id|None}."""
    skus = wh.df("SELECT sku_id, name FROM sku")
    existing = wh.df("SELECT channel_sku, sku_id FROM sku_map WHERE channel = ?", [channel])
    known = dict(zip(existing["channel_sku"], existing["sku_id"]))
    out: dict[str, str | None] = {}
    for cs in sorted(set(channel_skus)):
        if cs in known:
            out[cs] = known[cs] if pd.notna(known[cs]) else None
            continue
        if skus.empty:
            sid, conf, method = None, 0.0, "unmapped"
        else:
            sid, conf, method = best_match(cs, skus)
        accepted = sid if conf >= AUTO_ACCEPT else None
        wh.insert_row("sku_map", {
            "channel": channel, "channel_sku": cs, "sku_id": accepted,
            "method": method if accepted else "unmapped", "confidence": conf, "suggested_sku_id": sid,
        })
        out[cs] = accepted
    return out


def set_mapping(wh: Warehouse, channel: str, channel_sku: str, sku_id: str) -> int:
    """Founder confirms a mapping on the SKU-mapping screen; back-fills already loaded rows."""
    wh.execute("UPDATE sku_map SET sku_id = ?, method = 'manual', confidence = 1.0 WHERE channel = ? AND channel_sku = ?",
               [sku_id, channel, channel_sku])
    n = int(wh.scalar("SELECT COUNT(*) FROM order_line WHERE channel = ? AND channel_sku = ?", [channel, channel_sku]))
    wh.execute("UPDATE order_line SET sku_id = ? WHERE channel = ? AND channel_sku = ?", [sku_id, channel, channel_sku])
    return n


def unmapped(wh: Warehouse) -> pd.DataFrame:
    return wh.df("""
        SELECT m.channel, m.channel_sku, m.suggested_sku_id, m.confidence,
               (SELECT COUNT(*) FROM order_line o WHERE o.channel = m.channel AND o.channel_sku = m.channel_sku) AS rows
        FROM sku_map m WHERE m.sku_id IS NULL ORDER BY rows DESC
    """)
