# 📡 Telco Customer Churn Dashboard

Interactive Streamlit dashboard for the IBM Telco Customer Churn analysis (7,043 customers, 21 columns). It turns the notebook's EDA, hypothesis tests, K-Means segmentation and churn models into one explorable app.

## Features

| Section | What you get |
|---|---|
| **Overview** | KPI cards, churn / contract / internet / tenure charts, preprocessing summary |
| **EDA** | Numeric and categorical churn patterns, tenure lifecycle, correlation, two-way heat-map explorer |
| **Statistical Analysis** | Chi-square + Cramér's V, Mann-Whitney U + Cliff's delta, Bonferroni-adjusted significance |
| **Customer Segmentation** | K-Means (k = 5), cluster profiles, PCA map, churn and lost-revenue share per segment |
| **Churn Prediction** | 5 models compared, confusion matrix, ROC, feature importance, live single-customer predictor |
| **Business Insights** | Key findings, segment priority map, recommendations, limitations |

Sidebar filters (contract, internet service, senior citizen, tenure) apply to Overview and EDA.

## Method summary

- **Preprocessing:** blank `TotalCharges` (11 new customers, tenure = 0) set to 0; `customerID` dropped; `SeniorCitizen` recoded to Yes/No. Scaling and one-hot encoding live inside model pipelines (no leakage).
- **Segmentation:** K-Means on standardised behavioural and profile features; k chosen by best silhouette (k = 5, 0.251).
- **Models:** Logistic Regression, KNN, Decision Tree, Random Forest, Naive Bayes. Stratified 80/20 split, `random_state = 42`, hyper-parameters tuned with 5-fold CV on ROC-AUC. Best by CV: Random Forest (test ROC-AUC 0.844, F1 0.625).
- **Note:** results are associations, not causal effects; metrics come from a single test split at threshold 0.5.

## Tech stack

Python · Streamlit · pandas · NumPy · SciPy · scikit-learn · Plotly

## Deploy (optional)

Push the repo to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) with `app.py` as the main file.
