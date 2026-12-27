# Data Provenance

## Source

- **Dataset:** IBM Telco Customer Churn base sample
- **Published source:** <https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113>
- **Workbook:** `data/Telco_customer_churn.xlsx`
- **CSV conversion:** `data/Telco_customer_churn.csv`
- **Sample shape:** 7,043 customers, 33 workbook columns

The workbook contains a direct label:

- `Churn Label`: `Yes` or `No`
- `Churn Value`: `1` for a customer who left the company that quarter, `0` for a customer who remained

The source page describes the observation as a fiscal quarter and defines `Churn Label` and `Churn Value` directly. An observation period and exact forecast horizon are not provided, so this project must not claim a 30-day or future-period prediction.

## License and redistribution

- The IBM Community source provides a public sample dataset for analysis.
- The attached IBM code-pattern repository uses the Apache License 2.0: <https://github.com/IBM-Labs/telco-customer-churn-on-icp4d>
- Apache licensing for that repository does not by itself establish a separate license for every sample-data record. Before commercial redistribution, confirm the IBM sample-data terms.
- This repository is for a technical portfolio and demonstration, not a claim that the rows represent a specific live operator or subscriber population.
