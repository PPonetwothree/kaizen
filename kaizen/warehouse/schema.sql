-- Kaizen canonical schema (DuckDB). Every fact row keeps source_id + source_row for traceability.

CREATE TABLE IF NOT EXISTS source_manifest (
    source_id    VARCHAR PRIMARY KEY,
    path         VARCHAR,
    original_copy VARCHAR,
    source_type  VARCHAR,
    owner        VARCHAR,
    rights_note  VARCHAR,
    sha256       VARCHAR,
    rows_loaded  INTEGER,
    status       VARCHAR,          -- loaded | failed | skipped_duplicate
    data_start   DATE,
    data_end     DATE,
    loaded_at    TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sku (
    sku_id    VARCHAR PRIMARY KEY,
    name      VARCHAR,
    category  VARCHAR,
    cogs      DOUBLE,
    pack_size VARCHAR,
    mrp       DOUBLE
);

CREATE TABLE IF NOT EXISTS sku_map (
    channel     VARCHAR,
    channel_sku VARCHAR,
    sku_id      VARCHAR,           -- NULL while unmapped
    method      VARCHAR,           -- exact | normalized | fuzzy | manual | unmapped
    confidence  DOUBLE,
    suggested_sku_id VARCHAR,      -- best guess shown on the mapping screen
    PRIMARY KEY (channel, channel_sku)
);

CREATE TABLE IF NOT EXISTS order_line (
    order_id      VARCHAR,
    line_no       INTEGER,
    date          DATE,
    channel       VARCHAR,
    channel_sku   VARCHAR,
    sku_id        VARCHAR,
    qty           INTEGER,
    gross_price   DOUBLE,          -- line gross amount in INR (unit selling price x qty)
    discount      DOUBLE,          -- line discount amount in INR
    fees          DOUBLE,          -- marketplace commission / payment gateway fees in INR
    status        VARCHAR,
    source_id     VARCHAR,
    source_row    INTEGER
);

CREATE TABLE IF NOT EXISTS shipment (
    order_id   VARCHAR,
    channel    VARCHAR,
    sku_id     VARCHAR,
    date       DATE,
    status     VARCHAR,            -- delivered | rto | returned | in_transit
    ship_cost  DOUBLE,
    source_id  VARCHAR,
    source_row INTEGER
);

CREATE TABLE IF NOT EXISTS return_line (
    order_id   VARCHAR,
    sku_id     VARCHAR,
    date       DATE,
    type       VARCHAR,            -- RTO | customer
    reason     VARCHAR,
    cost       DOUBLE,             -- reverse logistics + write-off in INR
    source_id  VARCHAR,
    source_row INTEGER
);

CREATE TABLE IF NOT EXISTS inventory_snapshot (
    date           DATE,
    sku_id         VARCHAR,
    location       VARCHAR,
    on_hand        INTEGER,
    in_transit     INTEGER,
    lead_time_days INTEGER,
    source_id      VARCHAR,
    source_row     INTEGER
);

CREATE TABLE IF NOT EXISTS ad_spend (
    date        DATE,
    platform    VARCHAR,
    campaign    VARCHAR,
    sku_id      VARCHAR,           -- NULL for brand-level campaigns (allocated by revenue share)
    spend       DOUBLE,
    impressions BIGINT,
    clicks      BIGINT,
    conversions INTEGER,
    source_id   VARCHAR,
    source_row  INTEGER
);

CREATE TABLE IF NOT EXISTS cash_txn (
    txn_id       VARCHAR,
    date         DATE,
    type         VARCHAR,          -- opening_balance | settlement | supplier | salary | rent | emi | ads | logistics | gst | other
    counterparty VARCHAR,
    amount       DOUBLE,           -- +inflow / -outflow, INR
    due_date     DATE,
    status       VARCHAR,          -- paid | pending
    source_id    VARCHAR,
    source_row   INTEGER
);

CREATE TABLE IF NOT EXISTS market_event (
    event_id   VARCHAR,
    date       DATE,
    competitor VARCHAR,
    type       VARCHAR,            -- price | launch | policy | news
    product    VARCHAR,
    our_sku_id VARCHAR,            -- comparable SKU of ours, if any
    detail     VARCHAR,
    price_old  DOUBLE,
    price_new  DOUBLE,
    url        VARCHAR,
    relevance  DOUBLE,
    sentiment  VARCHAR,
    source_id  VARCHAR,
    source_row INTEGER
);

CREATE TABLE IF NOT EXISTS doc_chunk (
    chunk_id  VARCHAR PRIMARY KEY,
    doc_id    VARCHAR,
    page      INTEGER,
    section   VARCHAR,
    text      VARCHAR,
    embedding FLOAT[],
    source_id VARCHAR
);

CREATE TABLE IF NOT EXISTS dq_flag (
    flag_id    VARCHAR,
    source_id  VARCHAR,
    severity   VARCHAR,            -- info | warning | error
    "check"    VARCHAR,
    detail     VARCHAR,
    created_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS change_event (
    event_id   VARCHAR,
    type       VARCHAR,            -- new_data | anomaly
    detail     VARCHAR,            -- JSON
    created_at TIMESTAMP,
    processed  BOOLEAN DEFAULT FALSE
);

-- Evidence: a pointer to source rows, a document page, or a URL.
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id VARCHAR PRIMARY KEY,
    kind        VARCHAR,           -- rows | doc | url
    ref         VARCHAR,           -- JSON: {table, filters} | {doc_id, page, chunk_id} | {url}
    description VARCHAR,
    created_at  TIMESTAMP
);

-- Every number shown to a user comes from one of these tool calls (FR-09).
CREATE TABLE IF NOT EXISTS calculation (
    calc_id      VARCHAR PRIMARY KEY,
    run_id       VARCHAR,
    tool         VARCHAR,
    formula      VARCHAR,
    inputs       VARCHAR,          -- JSON
    output       VARCHAR,          -- JSON
    evidence_ids VARCHAR,          -- JSON list
    created_at   TIMESTAMP
);

CREATE TABLE IF NOT EXISTS finding (
    finding_id         VARCHAR PRIMARY KEY,
    run_id             VARCHAR,
    agent              VARCHAR,
    area               VARCHAR,
    kind               VARCHAR,
    claim              VARCHAR,
    figures            VARCHAR,    -- JSON list of {key, value, display, fmt, calc_id, field}
    evidence_ids       VARCHAR,    -- JSON list
    calculation_ids    VARCHAR,    -- JSON list
    confidence         VARCHAR,    -- high | medium | low
    confidence_reason  VARCHAR,
    recommended_action VARCHAR,
    owner              VARCHAR,
    impact_inr         DOUBLE,
    status             VARCHAR,    -- draft | approved | hypothesis | rejected
    critic_notes       VARCHAR,
    created_at         TIMESTAMP
);

CREATE TABLE IF NOT EXISTS recommendation (
    rec_id     VARCHAR PRIMARY KEY,
    finding_id VARCHAR,
    action     VARCHAR,
    owner      VARCHAR,
    due        DATE,
    outcome    VARCHAR,            -- open | done | dismissed
    reason     VARCHAR,
    updated_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS run_log (
    run_id      VARCHAR,
    step_no     INTEGER,
    agent       VARCHAR,
    action      VARCHAR,
    inputs      VARCHAR,           -- JSON
    tools       VARCHAR,           -- JSON list of calc ids / tool names
    outputs     VARCHAR,           -- JSON
    model_tier  VARCHAR,           -- tools | local | cloud | template
    tokens_in   INTEGER,
    tokens_out  INTEGER,
    cost_inr    DOUBLE,
    started_at  TIMESTAMP,
    duration_ms INTEGER
);

CREATE TABLE IF NOT EXISTS brief (
    brief_id   VARCHAR PRIMARY KEY,
    run_id     VARCHAR,
    kind       VARCHAR,            -- weekly | answer | alert
    as_of      DATE,
    title      VARCHAR,
    markdown   VARCHAR,
    payload    VARCHAR,            -- JSON (finding ids, question, etc.)
    created_at TIMESTAMP
);
