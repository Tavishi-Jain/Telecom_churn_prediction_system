# ETL and PostgreSQL Status

## Legacy components

The existing ETL and SQL scripts were designed for a 14-column synthetic-style schema:

- `customer_id`
- `telecom_partner`
- `age`
- `state`
- `city`
- `pincode`
- `date_of_registration`
- `num_dependents`
- `estimated_salary`
- `calls_made`
- `sms_sent`
- `data_used`
- `churn`

Those fields are not present in the IBM workbook in the same form.

## IBM integration

Added:

- `etl/etl/ibm_adapter.py`
- `sql_script/04_ibm_telco_schema.sql`

The adapter validates and normalizes the canonical IBM fields. The SQL file is additive and creates a smaller `ibm_telco` customer table without inventing unavailable mappings.

## Not executed

The following remain unverified in this environment:

- PostgreSQL server availability
- `psql`
- complete ETL load
- transaction rollback
- reconciliation against PostgreSQL
- SCD behavior for IBM customers
- Dockerized PostgreSQL integration

Docker Compose configuration is valid, but the Docker daemon was unavailable, so no database container was started.

Do not claim PostgreSQL integration until this check is executed against a disposable database.
