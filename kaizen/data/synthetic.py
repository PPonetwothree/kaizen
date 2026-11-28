"""Synthetic D2C brand generator (SYNTHETIC DATA — state this in any submission).

Writes raw source files in the formats a real brand would export (Shopify, Amazon, Flipkart, shipping
aggregator, inventory sheet, Meta / Google Ads, Tally-style bank ledger, a market watchlist and a
competitor report PDF). The ingestion pipeline then loads them like real uploads.

Built-in stories the agents should find:
  * GLW-SRM-200 (hero serum) missed a reorder -> stock-out risk before Diwali.
  * GLW-GFT-BOX (festive gift box) demand surges past stock.
  * GLW-UND-015 (under-eye cream) is over-stocked -> dead stock tying up cash.
  * GLW-SHT-MSK on Flipkart: heavy discount + high RTO -> negative contribution margin.
  * Last 4 weeks: deeper festive discounts and costlier Meta CPMs -> contribution margin fell.
  * DermaLeaf cut its comparable 200 ml serum price by ~15%.
  * One Flipkart settlement is overdue -> receivable to chase.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SkuSpec:
    sku_id: str
    name: str
    pack: str
    cogs: float
    mrp: float
    base_daily: float
    lead_time: int
    init_cover_days: int
    festive_mult: float = 1.6
    amazon_sku: str = ""
    flipkart_sku: str = ""


SKUS = [
    SkuSpec("GLW-SRM-200", "Niacinamide Face Serum 200 ml", "200 ml", 210, 699, 34, 21, 55, 1.5, "AMZ-GLWSRM200", "FK_GLW_SRM_200"),
    SkuSpec("GLW-SRM-030", "Vitamin C Serum 30 ml", "30 ml", 140, 549, 26, 21, 50, 1.5, "AMZ-GLWSRM030", "FK_GLW_SRM_030"),
    SkuSpec("GLW-SUN-050", "Sunscreen SPF 50 50 g", "50 g", 120, 449, 40, 18, 45, 1.2, "AMZ-GLWSUN050", "FK_GLW_SUN_050"),
    SkuSpec("GLW-MST-100", "Ceramide Moisturiser 100 g", "100 g", 150, 499, 22, 21, 50, 1.4, "AMZ-GLWMST100", "FK_GLW_MST_100"),
    SkuSpec("GLW-FWS-150", "Gentle Face Wash 150 ml", "150 ml", 70, 299, 36, 14, 40, 1.2, "AMZ-GLWFWS150", "FK_GLW_FWS_150"),
    SkuSpec("GLW-LIP-010", "Tinted Lip Balm 10 g", "10 g", 45, 249, 20, 14, 45, 1.8, "AMZ-GLWLIP010", "FK_GLW_LIP_010"),
    SkuSpec("GLW-HRO-200", "Onion Hair Oil 200 ml", "200 ml", 95, 399, 25, 14, 45, 1.2, "AMZ-GLWHRO200", "FK_GLW_HRO_200"),
    SkuSpec("GLW-SHM-250", "Keratin Shampoo 250 ml", "250 ml", 110, 449, 16, 18, 45, 1.2, "AMZ-GLWSHM250", "FK_GLW_SHM_250"),
    SkuSpec("GLW-UND-015", "Under-eye Cream 15 g", "15 g", 130, 599, 7, 25, 460, 1.1, "AMZ-GLWUND015", "FK_GLW_UND_015"),
    SkuSpec("GLW-BDL-500", "Body Lotion 500 ml", "500 ml", 160, 549, 12, 18, 45, 1.3, "AMZ-GLWBDL500", "FK_GLW_BDL_500"),
    SkuSpec("GLW-GFT-BOX", "Festive Glow Gift Box", "box", 520, 1499, 5, 30, 75, 4.0, "AMZ-GLWGFTBOX", "FK_GLW_GIFT_BOX_FESTIVE"),
    SkuSpec("GLW-SHT-MSK", "Sheet Mask Pack of 5", "5 pcs", 90, 349, 12, 14, 45, 1.3, "AMZ-GLWSHTMSK", "FK_SHEETMASK_5PK"),
]

CHANNEL_SHARE = {"shopify": 0.35, "amazon": 0.40, "flipkart": 0.25}
PRICE_FACTOR = {"shopify": 1.00, "amazon": 0.97, "flipkart": 0.95}
FEE_RATE = {"shopify": 0.024, "amazon": 0.18, "flipkart": 0.16}
FREIGHT = {"shopify": 62.0, "amazon": 48.0, "flipkart": 52.0}
RTO_RATE = {"shopify": 0.11, "amazon": 0.03, "flipkart": 0.08}
RETURN_RATE = 0.03
RETURN_REASONS = ["Damaged in transit", "Did not suit skin", "Wrong item", "Quality not as expected", "Leakage"]
FIRST = ["Aarav", "Ananya", "Vihaan", "Diya", "Kabir", "Isha", "Arjun", "Meera", "Rohan", "Sara", "Neha", "Kunal"]
LAST = ["Sharma", "Iyer", "Patel", "Reddy", "Khan", "Das", "Mehta", "Nair", "Gupta", "Singh"]
CITIES = ["Mumbai", "Bengaluru", "Delhi", "Pune", "Hyderabad", "Chennai", "Kolkata", "Jaipur", "Lucknow", "Kochi"]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate(out_dir: str | Path, end_date: date | None = None, days: int = 182, seed: int = 7) -> dict[str, Path]:
    """Generate all synthetic source files into out_dir. Returns {name: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    end = end_date or (date.today() - timedelta(days=1))
    start = end - timedelta(days=days - 1)
    sale_start, sale_end = end - timedelta(days=31), end - timedelta(days=24)   # marketplace mega-sale
    festive_start = end - timedelta(days=16)                                     # Diwali build-up
    diwali = end + timedelta(days=5)

    def season(d: date, spec: SkuSpec, channel: str) -> tuple[float, float]:
        """Return (demand multiplier, discount rate) for a day / SKU / channel."""
        mult = 1.0 + 0.0012 * (d - start).days            # steady growth
        if d.weekday() >= 5:
            mult *= 1.12
        if d.month == 7:
            mult *= 0.9                                    # monsoon dip
        disc = {"shopify": 0.10, "amazon": 0.08, "flipkart": 0.12}[channel]
        if sale_start <= d <= sale_end and channel != "shopify":
            mult *= 2.1
            disc = 0.30
        if d >= festive_start:
            ramp = min(1.0, (d - festive_start).days / max(1, (diwali - festive_start).days))
            mult *= 1.0 + (spec.festive_mult - 1.0) * ramp
            disc = max(disc, 0.20 if channel == "shopify" else 0.18)
        if spec.sku_id == "GLW-SHT-MSK" and channel == "flipkart":
            disc = max(disc, 0.35)
        return mult, disc

    # ---------------- simulate inventory + orders ----------------
    on_hand = {s.sku_id: int(s.base_daily * s.init_cover_days) for s in SKUS}
    pipeline: dict[str, list[tuple[date, int]]] = {s.sku_id: [] for s in SKUS}
    po_log: list[dict] = []
    inv_rows, shop_rows, amz_rows, fk_rows, log_rows = [], [], [], [], []
    order_ledger: list[dict] = []   # for settlements
    order_seq = {"shopify": 100000, "amazon": 0, "flipkart": 0}

    d = start
    while d <= end:
        for s in SKUS:
            arrived = [q for (a, q) in pipeline[s.sku_id] if a <= d]
            pipeline[s.sku_id] = [(a, q) for (a, q) in pipeline[s.sku_id] if a > d]
            on_hand[s.sku_id] += sum(arrived)

            demand = {}
            disc_rate = {}
            for ch, share in CHANNEL_SHARE.items():
                mult, disc = season(d, s, ch)
                demand[ch] = int(rng.poisson(s.base_daily * share * mult))
                disc_rate[ch] = disc
            total = sum(demand.values())
            sellable = min(total, on_hand[s.sku_id])
            if total > 0 and sellable < total:
                ratio = sellable / total
                demand = {ch: int(math.floor(q * ratio)) for ch, q in demand.items()}
            on_hand[s.sku_id] -= sum(demand.values())

            # reorder policy (with the deliberate misses)
            in_transit = sum(q for _, q in pipeline[s.sku_id])
            expected = s.base_daily
            missed = s.sku_id == "GLW-SRM-200" and d >= end - timedelta(days=34)
            if s.sku_id == "GLW-UND-015":
                missed = True
            if not missed and on_hand[s.sku_id] + in_transit < expected * (s.lead_time + 10):
                qty = int(expected * (s.lead_time + 45))
                arrival = d + timedelta(days=s.lead_time)
                pipeline[s.sku_id].append((arrival, qty))
                po_log.append({"sku_id": s.sku_id, "ordered": d, "arrival": arrival, "qty": qty, "cogs": s.cogs})

            inv_rows.append({
                "Date": d.isoformat(), "SKU Code": s.sku_id, "Warehouse": "Bhiwandi WH",
                "On Hand": on_hand[s.sku_id], "In Transit": sum(q for _, q in pipeline[s.sku_id]),
                "Lead Time (days)": s.lead_time,
            })

            for ch, units in demand.items():
                remaining = units
                while remaining > 0:
                    qty = 2 if (remaining >= 2 and rng.random() < 0.18) else 1
                    remaining -= qty
                    unit_price = round(s.mrp * PRICE_FACTOR[ch], 2)
                    gross = round(unit_price * qty, 2)
                    discount = round(gross * disc_rate[ch], 2)
                    net = gross - discount
                    fee_rate = FEE_RATE[ch] + (0.04 if (ch == "flipkart" and s.sku_id == "GLW-SHT-MSK") else 0.0)
                    fee = round(net * fee_rate, 2)
                    rto_p = RTO_RATE[ch] * (3.0 if (ch == "flipkart" and s.sku_id == "GLW-SHT-MSK") else 1.0)
                    ret_p = RETURN_RATE * (2.0 if s.sku_id == "GLW-UND-015" else 1.0)
                    r = rng.random()
                    status = "rto" if r < rto_p else ("returned" if r < rto_p + ret_p else "delivered")
                    if d > end - timedelta(days=3) and status == "delivered":
                        status = "in_transit"
                    order_seq[ch] += 1
                    if ch == "shopify":
                        oid = f"#{order_seq[ch]}"
                        shop_rows.append({
                            "Name": oid, "Created at": f"{d.isoformat()} 1{rng.integers(0, 10)}:2{rng.integers(0, 10)}:00 +0530",
                            "Lineitem sku": s.sku_id, "Lineitem name": s.name, "Lineitem quantity": qty,
                            "Lineitem price": unit_price, "Discount Amount": discount,
                            "Financial Status": "pending" if rng.random() < 0.45 else "paid",
                            "Billing Name": f"{FIRST[rng.integers(0, len(FIRST))]} {LAST[rng.integers(0, len(LAST))]}",
                            "Billing Phone": f"+91 9{rng.integers(100000000, 999999999)}",
                            "Shipping Address1": f"{rng.integers(1, 400)}, {['MG Road', 'Link Road', 'Park Street', 'Anna Salai'][rng.integers(0, 4)]}",
                            "Shipping City": CITIES[rng.integers(0, len(CITIES))],
                        })
                    elif ch == "amazon":
                        oid = f"408-{order_seq[ch]:07d}-{rng.integers(1000000, 9999999)}"
                        amz_rows.append({
                            "amazon-order-id": oid, "purchase-date": f"{d.isoformat()}T10:00:00+05:30",
                            "sku": s.amazon_sku, "quantity": qty, "item-price": gross,
                            "item-promotion-discount": discount,
                            "order-status": "Shipped", "commission-fee": fee,
                        })
                    else:
                        oid = f"OD{3300000000 + order_seq[ch]}"
                        fk_rows.append({
                            "Order Id": oid, "Order Date": d.strftime("%d-%m-%Y"), "SKU": s.flipkart_sku,
                            "Quantity": qty, "Selling Price": gross, "Discount": discount,
                            "Order Status": "Delivered" if status == "delivered" else "Shipped",
                            "Marketplace Fee": fee,
                        })
                    freight = round(FREIGHT[ch] * (1 + 0.15 * (qty - 1)), 2)
                    ret_cost = 0.0
                    reason = ""
                    if status == "rto":
                        ret_cost, reason = round(freight * 0.6, 2), "RTO - customer unavailable / refused COD"
                    elif status == "returned":
                        ret_cost = round(freight + 0.3 * s.cogs * qty, 2)
                        reason = RETURN_REASONS[rng.integers(0, len(RETURN_REASONS))]
                    log_rows.append({
                        "AWB": f"AWB{rng.integers(10**9, 10**10 - 1)}", "Order ID": oid, "Channel": ch.title(),
                        "SKU": s.sku_id, "Ship Date": d.isoformat(), "Status": status.upper(),
                        "Freight Charge": freight, "Return Reason": reason, "Return Cost": ret_cost,
                    })
                    order_ledger.append({"channel": ch, "date": d, "net": net, "fee": fee, "status": status})
        d += timedelta(days=1)

    # ---------------- ads ----------------
    meta_rows, google_rows = [], []
    hero = ["GLW-SRM-200", "GLW-SRM-030", "GLW-SUN-050", "GLW-MST-100", "GLW-HRO-200", "GLW-SHT-MSK"]
    ad_ledger: list[tuple[date, float]] = []
    d = start
    while d <= end:
        recent = d >= end - timedelta(days=27)
        festive = d >= festive_start
        for platform, budget, cpm, ctr, cvr in (("meta", 9000.0, 180.0, 0.011, 0.028), ("google", 5000.0, 95.0, 0.032, 0.035)):
            day_budget = budget * (1.45 if recent else 1.0) * (1.2 if festive else 1.0)
            if platform == "meta" and recent:
                cpm *= 1.35           # costlier Meta auctions in the festive season
            campaigns = [(f"{sku} | Prospecting", sku, 0.13) for sku in hero] + [("Brand | Always-on", "", 0.22)]
            for name, sku, w in campaigns:
                spend = round(day_budget * w * rng.uniform(0.85, 1.15), 2)
                impressions = int(spend / cpm * 1000)
                clicks = int(impressions * ctr * rng.uniform(0.8, 1.2))
                conv = int(rng.binomial(max(clicks, 0), cvr))
                if platform == "meta":
                    meta_rows.append({"Day": d.isoformat(), "Campaign name": name, "Amount spent (INR)": spend,
                                      "Impressions": impressions, "Link clicks": clicks, "Purchases": conv})
                else:
                    google_rows.append({"Day": d.isoformat(), "Campaign": name, "Cost": spend, "Impr.": impressions,
                                        "Clicks": clicks, "Conversions": conv})
                ad_ledger.append((d, spend))
        d += timedelta(days=1)

    # ---------------- cash ledger ----------------
    cash: list[dict] = []
    vno = [0]

    def txn(dt: date, vtype: str, party: str, amount: float, due: date | None = None, status: str = "paid"):
        vno[0] += 1
        cash.append({"Voucher No": f"V{vno[0]:05d}", "Date": dt.isoformat(), "Voucher Type": vtype, "Party": party,
                     "Amount": round(amount, 2), "Due Date": (due or dt).isoformat(), "Status": status})

    txn(start, "Opening Balance", "HDFC Current A/c", 1_500_000)
    # Shopify: T+2 daily payouts
    by_day: dict[tuple[str, date], float] = {}
    for o in order_ledger:
        if o["status"] in ("delivered", "in_transit"):
            key = (o["channel"], o["date"])
            by_day[key] = by_day.get(key, 0.0) + o["net"] - o["fee"]
    for (ch, dt), amt in sorted(by_day.items(), key=lambda kv: kv[0][1]):
        if ch != "shopify":
            continue
        pay = dt + timedelta(days=2)
        txn(pay if pay <= end else dt, "Receipt", "Shopify Payments / COD remittance", amt, pay, "paid" if pay <= end else "pending")
    # Marketplaces: cycle settlements with lag
    for ch, cycle, lag, party in (("amazon", 7, 14, "Amazon Seller Services"), ("flipkart", 10, 15, "Flipkart Internet Pvt Ltd")):
        w0 = start
        while w0 <= end:
            w1 = min(end, w0 + timedelta(days=cycle - 1))
            amt = sum(v for (c, dt), v in by_day.items() if c == ch and w0 <= dt <= w1)
            pay = w1 + timedelta(days=lag)
            overdue = ch == "flipkart" and end - timedelta(days=45) <= w1 <= end - timedelta(days=36)
            if pay <= end and not overdue:
                txn(pay, "Receipt", party, amt, pay, "paid")
            else:
                txn(w1, "Receipt", party, amt, pay, "pending")
            w0 = w1 + timedelta(days=1)
    # Supplier POs: payable 30 days after arrival
    for po in po_log:
        due = po["arrival"] + timedelta(days=30)
        amount = -po["qty"] * po["cogs"]
        if due <= end:
            txn(due, "Payment", f"Supplier ({po['sku_id']})", amount, due, "paid")
        else:
            txn(min(po["arrival"], end), "Payment", f"Supplier ({po['sku_id']})", amount, due, "pending")
    # Fixed costs, ads, logistics, GST
    d = start
    month_rev: dict[tuple[int, int], float] = {}
    for o in order_ledger:
        k = (o["date"].year, o["date"].month)
        month_rev[k] = month_rev.get(k, 0.0) + o["net"]
    while d <= end:
        if d.day == 1:
            txn(d, "Payment", "Salaries", -650_000)
        if d.day == 5:
            txn(d, "Payment", "Warehouse rent - Bhiwandi", -180_000)
        if d.day == 10:
            txn(d, "Payment", "Working-capital loan EMI", -120_000)
        if d.day == 20:
            prev = (d.replace(day=1) - timedelta(days=1))
            txn(d, "Payment", "GST payable", -0.04 * month_rev.get((prev.year, prev.month), 0.0))
        if d.weekday() == 0 and d > start:
            spend = sum(a for (dt, a) in ad_ledger if d - timedelta(days=7) <= dt < d)
            txn(d, "Payment", "Meta / Google Ads", -spend)
        if d.weekday() == 4 and d > start:
            freight = sum(r["Freight Charge"] + r["Return Cost"] for r in log_rows
                          if d - timedelta(days=7) <= date.fromisoformat(r["Ship Date"]) < d)
            txn(d, "Payment", "Shiprocket (logistics)", -freight)
        d += timedelta(days=1)

    # ---------------- market watchlist ----------------
    def ago(n: int) -> str:
        return (end - timedelta(days=n)).isoformat()
    market = [
        {"date": ago(58), "competitor": "SkinVeda", "type": "price", "product": "Matte Sunscreen SPF 50 50 g", "comparable_sku": "GLW-SUN-050",
         "detail": "List price change on own store", "price_old": 499, "price_new": 469, "url": "https://example.com/skinveda/sunscreen"},
        {"date": ago(42), "competitor": "Industry", "type": "policy", "product": "", "comparable_sku": "",
         "detail": "SYNTHETIC: GST Council notice proposes rate rationalisation for cosmetics from next quarter",
         "price_old": "", "price_new": "", "url": "https://example.com/gst-notice"},
        {"date": ago(22), "competitor": "SkinVeda", "type": "launch", "product": "SPF 50 Gel Sunscreen 50 g", "comparable_sku": "GLW-SUN-050",
         "detail": "New launch at Rs 399 on Amazon and Nykaa", "price_old": "", "price_new": 399, "url": "https://example.com/skinveda/gel-spf"},
        {"date": ago(14), "competitor": "PureRoot", "type": "price", "product": "Onion Hair Oil 200 ml", "comparable_sku": "GLW-HRO-200",
         "detail": "Price cut on Amazon listing", "price_old": 425, "price_new": 399, "url": "https://example.com/pureroot/onion-oil"},
        {"date": ago(7), "competitor": "DermaLeaf", "type": "price", "product": "10% Niacinamide Serum 200 ml", "comparable_sku": "GLW-SRM-200",
         "detail": "Festive price cut on own store and Amazon", "price_old": 649, "price_new": 549, "url": "https://example.com/dermaleaf/niacinamide"},
        {"date": ago(4), "competitor": "DermaLeaf", "type": "news", "product": "", "comparable_sku": "",
         "detail": "SYNTHETIC: DermaLeaf raises Series B to expand quick-commerce distribution", "price_old": "", "price_new": "",
         "url": "https://example.com/news/dermaleaf-series-b"},
    ]

    paths = {
        "sku_master": out / "sku_master.csv",
        "shopify_orders": out / "shopify_orders.csv",
        "amazon_orders": out / "amazon_orders.csv",
        "flipkart_orders": out / "flipkart_orders.csv",
        "logistics": out / "logistics_report.csv",
        "inventory": out / "inventory_sheet.csv",
        "meta_ads": out / "meta_ads.csv",
        "google_ads": out / "google_ads.csv",
        "bank_ledger": out / "bank_ledger.csv",
        "market_watch": out / "market_watch.csv",
        "competitor_pdf": out / "dermaleaf_annual_report_SYNTHETIC.pdf",
    }
    _write_csv(paths["sku_master"], [
        {"sku_id": s.sku_id, "product_name": s.name, "category": "beauty_personal_care", "cogs": s.cogs, "pack_size": s.pack, "mrp": s.mrp}
        for s in SKUS
    ])
    _write_csv(paths["shopify_orders"], shop_rows)
    _write_csv(paths["amazon_orders"], amz_rows)
    _write_csv(paths["flipkart_orders"], fk_rows)
    _write_csv(paths["logistics"], log_rows)
    _write_csv(paths["inventory"], inv_rows)
    _write_csv(paths["meta_ads"], meta_rows)
    _write_csv(paths["google_ads"], google_rows)
    _write_csv(paths["bank_ledger"], cash)
    _write_csv(paths["market_watch"], market)
    _write_competitor_pdf(paths["competitor_pdf"])
    return paths


def _write_competitor_pdf(path: Path) -> None:
    import fitz  # PyMuPDF

    pages = [
        "DermaLeaf Skincare Pvt Ltd - Annual Report FY2025-26\nSYNTHETIC DEMO DOCUMENT - not a real company filing.\n\n"
        "Company overview\nDermaLeaf is a digital-first skincare brand selling on its own store, Amazon, Flipkart and Nykaa. "
        "Revenue from operations for FY2025-26 was Rs 182 crore, up 41% year on year. The hero category is active-ingredient "
        "serums, which contributed 46% of revenue.",
        "Pricing and promotions strategy\nManagement intends to use sharper festive pricing on hero serums to gain market share "
        "during the October-November festive season, funded by a gross margin of 61%. The company expects marketplace "
        "advertising costs to rise and plans to shift spend to quick-commerce platforms.\n\n"
        "Risks\nRising customer acquisition costs on Meta, higher return-to-origin rates on cash-on-delivery orders, and "
        "possible GST rate changes for cosmetics.",
        "Channel mix and distribution\nMarketplaces contributed 55% of FY2025-26 revenue, own store 30% and quick commerce 15%. "
        "DermaLeaf plans to enter 1,200 offline doors in FY2026-27 and expand quick-commerce dark-store coverage to 40 cities.",
    ]
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(56, 56, 540, 790), text, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


if __name__ == "__main__":  # pragma: no cover
    import sys
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample")
    for k, p in generate(target).items():
        print(f"{k:16s} {p}")
