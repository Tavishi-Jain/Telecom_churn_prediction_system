-- IBM Telco base-sample warehouse schema.
-- This is intentionally additive and does not modify or redefine legacy tables.

CREATE SCHEMA IF NOT EXISTS ibm_telco;

CREATE TABLE IF NOT EXISTS ibm_telco.customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    gender VARCHAR(20) NOT NULL,
    senior_citizen VARCHAR(3) NOT NULL,
    partner VARCHAR(3) NOT NULL,
    dependents VARCHAR(3) NOT NULL,
    phone_service VARCHAR(3) NOT NULL,
    multiple_lines VARCHAR(20) NOT NULL,
    internet_service VARCHAR(20) NOT NULL,
    online_security VARCHAR(20) NOT NULL,
    online_backup VARCHAR(20) NOT NULL,
    device_protection VARCHAR(20) NOT NULL,
    tech_support VARCHAR(20) NOT NULL,
    streaming_tv VARCHAR(20) NOT NULL,
    streaming_movies VARCHAR(20) NOT NULL,
    contract VARCHAR(20) NOT NULL,
    paperless_billing VARCHAR(3) NOT NULL,
    payment_method VARCHAR(30) NOT NULL,
    tenure_months INTEGER NOT NULL CHECK (tenure_months >= 0),
    monthly_charges NUMERIC(10,2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges NUMERIC(12,2) NOT NULL CHECK (total_charges >= 0),
    churn_value SMALLINT NOT NULL CHECK (churn_value IN (0, 1)),
    source_sha256 CHAR(64) NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ibm_telco_contract
    ON ibm_telco.customers(contract);
CREATE INDEX IF NOT EXISTS idx_ibm_telco_churn
    ON ibm_telco.customers(churn_value);
