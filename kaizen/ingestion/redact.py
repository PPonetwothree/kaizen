"""Personal-data redaction (runs before anything is stored for cloud use; DPDP Act 2023: collect only what is needed).

Deterministic rules first. An optional local-model pass can catch names in free text; raw text is never
sent to a cloud model.
"""
from __future__ import annotations

import re

import pandas as pd

PII_COLUMN_PATTERNS = [
    r"\bname\b", r"phone", r"mobile", r"e-?mail", r"address", r"\bcity\b", r"pincode|zip|postal",
    r"customer", r"buyer", r"billing", r"shipping (name|address|city|phone)",
]
KEEP_COLUMNS = {"lineitem name", "product_name", "campaign name", "product"}

PATTERNS = {
    "PHONE": re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
}


def pii_columns(columns: list[str], keep: tuple[str, ...] = ()) -> list[str]:
    keep_lc = KEEP_COLUMNS | {k.lower() for k in keep}
    out = []
    for c in columns:
        lc = c.lower().strip()
        if lc in keep_lc:
            continue
        if any(re.search(p, lc) for p in PII_COLUMN_PATTERNS):
            out.append(c)
    return out


def drop_pii(frame: pd.DataFrame, keep: tuple[str, ...] = ()) -> tuple[pd.DataFrame, list[str]]:
    """Drop personal-data columns. `keep` = columns a template needs (e.g. Shopify's order "Name")."""
    cols = pii_columns(list(frame.columns), keep)
    return frame.drop(columns=cols), cols


def redact_text(text: str) -> tuple[str, int]:
    count = 0
    for label, pat in PATTERNS.items():
        text, n = pat.subn(f"[{label}]", text)
        count += n
    return text, count
