"""Source templates: detect a file's type from its header and map it to the canonical schema.

Each mapper returns {table: canonical DataFrame} plus the raw amount total it should reconcile to.
Add a new export format by adding one Template.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


def _date(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    s = series.astype(str).str.slice(0, 10) if not dayfirst else series.astype(str)
    return pd.to_datetime(s, dayfirst=dayfirst, errors="coerce").dt.date


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r"[₹,\s]", "", regex=True).replace({"": np.nan, "nan": np.nan}),
                         errors="coerce")


@dataclass
class Mapped:
    tables: dict[str, pd.DataFrame]
    raw_total: float | None = None       # sum of the money column in the source file
    mapped_total: float | None = None    # same sum after mapping (must match)
    channel: str | None = None           # for SKU reconciliation
    notes: list[str] | None = None


@dataclass
class Template:
    name: str
    agent: str                    # which ingestion agent owns it
    signature: tuple[str, ...]    # columns that must all be present (case-insensitive)
    mapper: Callable[[pd.DataFrame], Mapped]


def _rows(df: pd.DataFrame) -> pd.Series:
    return pd.Series(range(2, len(df) + 2), index=df.index)   # 1-based + header line


def map_sku_master(df: pd.DataFrame) -> Mapped:
    out = pd.DataFrame({
        "sku_id": df["sku_id"].astype(str).str.strip(), "name": df["product_name"], "category": df.get("category"),
        "cogs": _num(df["cogs"]), "pack_size": df.get("pack_size"), "mrp": _num(df["mrp"]),
    })
    return Mapped({"sku": out})


def map_shopify(df: pd.DataFrame) -> Mapped:
    qty = _num(df["Lineitem quantity"]).astype("Int64")
    price = _num(df["Lineitem price"])
    gross = price * qty.astype(float)
    disc = _num(df["Discount Amount"]).fillna(0)
    out = pd.DataFrame({
        "order_id": df["Name"].astype(str), "line_no": df.groupby("Name").cumcount() + 1,
        "date": _date(df["Created at"]), "channel": "shopify", "channel_sku": df["Lineitem sku"].astype(str),
        "qty": qty, "gross_price": gross.round(2), "discount": disc,
        "fees": ((gross - disc) * 0.024).round(2), "status": df["Financial Status"], "source_row": _rows(df),
    })
    return Mapped({"order_line": out}, raw_total=float(gross.sum()), mapped_total=float(out["gross_price"].sum()),
                  channel="shopify", notes=["Shopify payment-gateway fee assumed at 2.4% of net (no fee column in export)"])


def map_amazon(df: pd.DataFrame) -> Mapped:
    gross = _num(df["item-price"])
    out = pd.DataFrame({
        "order_id": df["amazon-order-id"].astype(str), "line_no": df.groupby("amazon-order-id").cumcount() + 1,
        "date": _date(df["purchase-date"]), "channel": "amazon", "channel_sku": df["sku"].astype(str),
        "qty": _num(df["quantity"]).astype("Int64"), "gross_price": gross,
        "discount": _num(df["item-promotion-discount"]).fillna(0), "fees": _num(df["commission-fee"]).fillna(0),
        "status": df["order-status"], "source_row": _rows(df),
    })
    return Mapped({"order_line": out}, raw_total=float(gross.sum()), mapped_total=float(out["gross_price"].sum()), channel="amazon")


def map_flipkart(df: pd.DataFrame) -> Mapped:
    gross = _num(df["Selling Price"])
    out = pd.DataFrame({
        "order_id": df["Order Id"].astype(str), "line_no": df.groupby("Order Id").cumcount() + 1,
        "date": _date(df["Order Date"], dayfirst=True), "channel": "flipkart", "channel_sku": df["SKU"].astype(str),
        "qty": _num(df["Quantity"]).astype("Int64"), "gross_price": gross, "discount": _num(df["Discount"]).fillna(0),
        "fees": _num(df["Marketplace Fee"]).fillna(0), "status": df["Order Status"], "source_row": _rows(df),
    })
    return Mapped({"order_line": out}, raw_total=float(gross.sum()), mapped_total=float(out["gross_price"].sum()), channel="flipkart")


def map_logistics(df: pd.DataFrame) -> Mapped:
    status = df["Status"].astype(str).str.lower()
    rows = _rows(df)
    ship = pd.DataFrame({
        "order_id": df["Order ID"].astype(str), "channel": df["Channel"].astype(str).str.lower(),
        "sku_id": df["SKU"].astype(str), "date": _date(df["Ship Date"]), "status": status,
        "ship_cost": _num(df["Freight Charge"]).fillna(0), "source_row": rows,
    })
    mask = status.isin(["rto", "returned"])
    ret = pd.DataFrame({
        "order_id": df.loc[mask, "Order ID"].astype(str), "sku_id": df.loc[mask, "SKU"].astype(str),
        "date": _date(df.loc[mask, "Ship Date"]),
        "type": np.where(status[mask] == "rto", "RTO", "customer"), "reason": df.loc[mask, "Return Reason"],
        "cost": _num(df.loc[mask, "Return Cost"]).fillna(0), "source_row": rows[mask],
    })
    raw = float(_num(df["Freight Charge"]).fillna(0).sum())
    return Mapped({"shipment": ship, "return_line": ret}, raw_total=raw, mapped_total=float(ship["ship_cost"].sum()))


def map_inventory(df: pd.DataFrame) -> Mapped:
    out = pd.DataFrame({
        "date": _date(df["Date"]), "sku_id": df["SKU Code"].astype(str), "location": df["Warehouse"],
        "on_hand": _num(df["On Hand"]).astype("Int64"), "in_transit": _num(df["In Transit"]).fillna(0).astype("Int64"),
        "lead_time_days": _num(df["Lead Time (days)"]).astype("Int64"), "source_row": _rows(df),
    })
    return Mapped({"inventory_snapshot": out})


def _campaign_sku(name: pd.Series) -> pd.Series:
    first = name.astype(str).str.split("|").str[0].str.strip()
    return first.where(first.str.match(r"^[A-Z]{2,}-[A-Z0-9]+-[A-Z0-9]+$"), None)


def map_meta(df: pd.DataFrame) -> Mapped:
    spend = _num(df["Amount spent (INR)"])
    out = pd.DataFrame({
        "date": _date(df["Day"]), "platform": "meta", "campaign": df["Campaign name"], "sku_id": _campaign_sku(df["Campaign name"]),
        "spend": spend, "impressions": _num(df["Impressions"]).astype("Int64"), "clicks": _num(df["Link clicks"]).astype("Int64"),
        "conversions": _num(df["Purchases"]).astype("Int64"), "source_row": _rows(df),
    })
    return Mapped({"ad_spend": out}, raw_total=float(spend.sum()), mapped_total=float(out["spend"].sum()))


def map_google(df: pd.DataFrame) -> Mapped:
    spend = _num(df["Cost"])
    out = pd.DataFrame({
        "date": _date(df["Day"]), "platform": "google", "campaign": df["Campaign"], "sku_id": _campaign_sku(df["Campaign"]),
        "spend": spend, "impressions": _num(df["Impr."]).astype("Int64"), "clicks": _num(df["Clicks"]).astype("Int64"),
        "conversions": _num(df["Conversions"]).astype("Int64"), "source_row": _rows(df),
    })
    return Mapped({"ad_spend": out}, raw_total=float(spend.sum()), mapped_total=float(out["spend"].sum()))


CASH_RULES = [
    (r"opening", "opening_balance"), (r"salar", "salary"), (r"rent", "rent"), (r"\bemi\b|loan", "emi"),
    (r"gst|tax", "gst"), (r"ads|meta|google", "ads"), (r"shiprocket|logistic|courier|delhivery", "logistics"),
    (r"supplier|vendor|purchase", "supplier"), (r"amazon|flipkart|shopify|cod|settlement|remittance", "settlement"),
]


def classify_cash(party: str, vtype: str) -> str:
    text = f"{vtype} {party}".lower()
    for pat, label in CASH_RULES:
        if re.search(pat, text):
            return label
    return "other"


def map_bank_ledger(df: pd.DataFrame) -> Mapped:
    amount = _num(df["Amount"])
    out = pd.DataFrame({
        "txn_id": df["Voucher No"].astype(str), "date": _date(df["Date"]),
        "type": [classify_cash(p, v) for p, v in zip(df["Party"].astype(str), df["Voucher Type"].astype(str))],
        "counterparty": df["Party"], "amount": amount, "due_date": _date(df["Due Date"]),
        "status": df["Status"].astype(str).str.lower(), "source_row": _rows(df),
    })
    return Mapped({"cash_txn": out}, raw_total=float(amount.sum()), mapped_total=float(out["amount"].sum()))


def map_market_watch(df: pd.DataFrame) -> Mapped:
    out = pd.DataFrame({
        "event_id": [f"mkt_{i:04d}" for i in range(len(df))], "date": _date(df["date"]),
        "competitor": df["competitor"], "type": df["type"].astype(str).str.lower(), "product": df["product"].fillna(""),
        "our_sku_id": df["comparable_sku"].fillna("").replace("", None), "detail": df["detail"],
        "price_old": _num(df["price_old"]), "price_new": _num(df["price_new"]), "url": df["url"], "source_row": _rows(df),
    })
    return Mapped({"market_event": out})


TEMPLATES = [
    Template("sku_master", "internal", ("sku_id", "product_name", "cogs", "mrp"), map_sku_master),
    Template("shopify_orders", "internal", ("Name", "Created at", "Lineitem sku", "Lineitem quantity"), map_shopify),
    Template("amazon_orders", "internal", ("amazon-order-id", "purchase-date", "sku", "item-price"), map_amazon),
    Template("flipkart_orders", "internal", ("Order Id", "Order Date", "SKU", "Selling Price"), map_flipkart),
    Template("inventory", "internal", ("Date", "SKU Code", "On Hand"), map_inventory),
    Template("logistics", "structured", ("AWB", "Order ID", "Status", "Freight Charge"), map_logistics),
    Template("meta_ads", "structured", ("Day", "Campaign name", "Amount spent (INR)"), map_meta),
    Template("google_ads", "structured", ("Day", "Campaign", "Cost", "Impr."), map_google),
    Template("bank_ledger", "structured", ("Voucher No", "Date", "Voucher Type", "Party", "Amount"), map_bank_ledger),
    Template("market_watch", "web_news", ("date", "competitor", "type", "detail", "url"), map_market_watch),
]


def detect(columns: list[str]) -> Template | None:
    cols = {c.strip().lower() for c in columns}
    best = None
    for t in TEMPLATES:
        if all(s.lower() in cols for s in t.signature):
            if best is None or len(t.signature) > len(best.signature):
                best = t
    return best
