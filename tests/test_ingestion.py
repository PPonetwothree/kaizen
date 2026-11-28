import pandas as pd

from kaizen.ingestion import IngestionPipeline, redact, skumap
from kaizen.ingestion.templates import classify_cash, detect


def test_pii_never_reaches_warehouse(wh):
    cols = wh.df("SELECT * FROM order_line LIMIT 0").columns.str.lower().tolist()
    assert not any("phone" in c or "billing" in c or "address" in c for c in cols)
    sample = " ".join(wh.df("SELECT * FROM order_line LIMIT 500").astype(str).values.ravel())
    assert "+91" not in sample


def test_redact_text():
    text, n = redact.redact_text("Call Ravi on +91 9876543210 or ravi@example.com, PAN ABCDE1234F")
    assert n == 3 and "9876543210" not in text and "@" not in text


def test_drop_pii_keeps_template_columns():
    df = pd.DataFrame(columns=["Name", "Billing Name", "Billing Phone", "Shipping City", "Lineitem name"])
    out, dropped = redact.drop_pii(df, keep=("Name",))
    assert list(out.columns) == ["Name", "Lineitem name"]
    assert set(dropped) == {"Billing Name", "Billing Phone", "Shipping City"}


def test_detect_templates():
    assert detect(["amazon-order-id", "purchase-date", "sku", "item-price", "quantity"]).name == "amazon_orders"
    assert detect(["Day", "Campaign", "Cost", "Impr.", "Clicks"]).name == "google_ads"
    assert detect(["foo", "bar"]) is None


def test_cash_classification():
    assert classify_cash("Shopify Payments / COD remittance", "Receipt") == "settlement"
    assert classify_cash("Working-capital loan EMI", "Payment") == "emi"
    assert classify_cash("Warehouse rent - Bhiwandi", "Payment") == "rent"


def test_sku_reconciliation(wh):
    m = wh.df("SELECT * FROM sku_map")
    amazon = m[m["channel"] == "amazon"]
    assert (amazon["method"] == "normalized").all()
    assert wh.scalar("SELECT COUNT(*) FROM order_line WHERE sku_id IS NULL") == 0   # suggestions accepted in demo
    assert skumap.normalize("AMZ-GLWSRM200") == skumap.normalize("GLW-SRM-200")


def test_reingest_is_idempotent(wh, settings):
    pipe = IngestionPipeline(wh, settings.data_dir / "uploads")
    before = wh.table_count("order_line")
    r = pipe.ingest_file(settings.data_dir / "sample" / "amazon_orders.csv")
    assert r.status == "skipped_duplicate"
    assert wh.table_count("order_line") == before


def test_bad_totals_fail_loudly(wh, settings, tmp_path):
    bad = tmp_path / "meta_bad.csv"
    pd.DataFrame({"Day": ["2026-11-01", "not a date", "x", "y"], "Campaign name": ["a"] * 4,
                  "Amount spent (INR)": ["10", "abc", "def", "ghi"], "Impressions": [1] * 4, "Link clicks": [1] * 4,
                  "Purchases": [0] * 4}).to_csv(bad, index=False)
    r = IngestionPipeline(wh, settings.data_dir / "uploads").ingest_file(bad)
    assert r.status == "failed"
    assert any(f["severity"] == "error" for f in r.flags)


def test_pdf_chunks_have_pages(wh):
    pages = wh.df("SELECT DISTINCT page FROM doc_chunk ORDER BY page")["page"].tolist()
    assert pages == [1, 2, 3]
