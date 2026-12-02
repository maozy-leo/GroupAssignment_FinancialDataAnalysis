CREATE TABLE IF NOT EXISTS data_snapshots (
    snapshot_id VARCHAR PRIMARY KEY,
    data_kind VARCHAR NOT NULL CHECK (data_kind IN ('market', 'simulated')),
    transform_version VARCHAR NOT NULL,
    source_checksums JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS instruments (
    snapshot_id VARCHAR NOT NULL,
    instrument_id VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    asset_class VARCHAR NOT NULL,
    price_basis VARCHAR NOT NULL,
    native_frequency VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    PRIMARY KEY (snapshot_id, instrument_id)
);

CREATE TABLE IF NOT EXISTS market_bars (
    snapshot_id VARCHAR NOT NULL,
    instrument_id VARCHAR NOT NULL,
    frequency VARCHAR NOT NULL CHECK (frequency IN ('daily', 'weekly')),
    bar_date DATE NOT NULL,
    available_at TIMESTAMP NOT NULL,
    close DOUBLE NOT NULL CHECK (isfinite(close) AND close > 0),
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    volume DOUBLE,
    amount DOUBLE,
    PRIMARY KEY (snapshot_id, instrument_id, frequency, bar_date)
);

CREATE TABLE IF NOT EXISTS yield_observations (
    snapshot_id VARCHAR NOT NULL,
    curve_id VARCHAR NOT NULL,
    tenor_years DOUBLE NOT NULL CHECK (tenor_years > 0),
    observation_date DATE NOT NULL,
    available_at TIMESTAMP NOT NULL,
    yield_decimal DOUBLE NOT NULL CHECK (isfinite(yield_decimal)),
    PRIMARY KEY (snapshot_id, curve_id, tenor_years, observation_date)
);

CREATE TABLE IF NOT EXISTS ingestion_audit (
    snapshot_id VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    raw_rows BIGINT NOT NULL,
    accepted_rows BIGINT NOT NULL,
    duplicate_rows BIGINT NOT NULL,
    missing_rows BIGINT NOT NULL,
    first_date DATE NOT NULL,
    last_date DATE NOT NULL,
    quality_details JSON NOT NULL,
    PRIMARY KEY (snapshot_id, source_id)
);
