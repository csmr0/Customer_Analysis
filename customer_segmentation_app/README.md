# Customer Segmentation and Anomaly Detection Dashboard

This Streamlit application analyses a compatible e-commerce transaction CSV. It validates and cleans the data, aggregates transactions into customer profiles, applies PCA, creates K-Means customer segments, compares Isolation Forest and Local Outlier Factor anomalies, analyses a new customer profile, and exports the results.

## Required CSV columns

```text
order_id, order_date, customer_id, product_category, region, quantity,
unit_price, discount, payment_method, delivery_days, customer_rating, revenue
```

Each row must represent one unique order. Discounts must be decimals between 0 and 1, and ratings must be between 1 and 5.

## Installation

Open Anaconda Prompt or a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
```

## Start the application

```bash
streamlit run app.py
```

The application opens in the browser. Upload `customer_analysis.csv` and use the tabs to inspect the data, PCA, clusters, anomalies, new-customer analysis, and downloads.

## Saved outputs

Select **Save processed data and fitted models locally** in the Download tab. The application creates:

```text
data/
  processed_customer_results.csv

models/
  preprocessor.joblib
  pca_selected.joblib
  pca_2d.joblib
  kmeans.joblib
  isolation_forest.joblib
  lof_novelty.joblib
  metadata.joblib
```

## Important interpretation notes

- Cluster names are interpretations based on available attributes.
- The supplied synthetic dataset contains future-dated sequential transactions. Date-derived features are excluded from modelling.
- Anomalies are unusual records requiring investigation, not automatic evidence of fraud or misconduct.

