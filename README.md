# # Telecom Customer Churn Prediction
Machine model trained on IBM Customer Churn data 

An end-to-end analysis of the IBM Telco customer dataset: who churns, why, and how accurately machine learning can predict it. The project covers data cleaning, 27 charts, feature engineering, class-imbalance handling, seven models, tuning, threshold selection, and model interpretation (odds ratios, permutation importance, SHAP).

**Main file:** [`IBM_Customer_Churn_Prediction_Full.ipynb`](IBM_Customer_Churn_Prediction_Full.ipynb). GitHub renders it with all outputs, so every chart is visible directly in the notebook without running any code.

## Questions answered

1. What are the key factors influencing churn?
2. How do gender, contract type, payment method and other variables correlate with churn?
3. Can machine-learning models accurately predict churn from the available features?

## Dataset

IBM Telco Customer Churn sample data: **7,043 customers, 33 columns**, one row per customer, with a `Churn Value` target (26.5% churned). It covers demographics, subscribed services, contract and billing details, and location.

The file used is `Telco_customer_churn.xlsx`. Original source: IBM sample data, also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (an older 21-column CSV version). 

## Key findings

### What drives churn

| Factor | Churn rate |
|---|---|
| Month-to-month contract | **42.7%** (vs 11.3% one-year, 2.8% two-year) |
| Fibre-optic internet | **41.9%** (vs 19.0% DSL, 7.4% no internet) |
| No Online Security / no Tech Support | **~42%** (vs ~15% with them) |
| Electronic check payment | **45.3%** (vs 15-19% for other methods) |
| Has dependents | 6.5% (vs 32.6% without) |
| Tenure | churners: median 10 months; stayers: median 38 months |
| **Riskiest segment:** month-to-month + fibre + first 6 months | **74%** |

Gender has **no meaningful link** to churn (female 26.9% vs male 26.2%, p = 0.49). Phone service and multiple lines also show almost no effect.

Customers who left most often cited a competitor's offer, speed, data or devices (33%), product or network quality (23%), and support attitude or expertise (20%). Price and charges came fourth (13%).

### Can ML predict churn?

Yes, usefully but not perfectly. Results on a held-out test set of 1,409 customers (selected model: soft-voting ensemble, chosen on cross-validation only):

| Metric | Result |
|---|---|
| ROC-AUC | **0.858** |
| PR-AUC | **0.676** (no-skill baseline: 0.265) |
| Recall | **72.5%** (271 of 374 churners caught) |
| Precision | **57.4%** |
| F1 | 0.641 |
| Accuracy | 78.4% (vs 73.5% for "everyone stays") |

- The **top 20%** of customers by predicted risk contain **51%** of all churners; the top 30% contain 68%.
- The highest-risk decile churns at **77%**, 2.9x the average.
- Cross-validated AUC (0.865) and test AUC (0.858) agree, so the model is not overfitting.
- All tuned models score between 0.853 and 0.860 test ROC-AUC. Plain logistic regression is nearly as good as the ensemble, so the limit comes from the data rather than the algorithm.

## Method

1. **Data quality:** 11 blank `Total Charges` values (all customers with 0 months of tenure) filled with 0. `Churn Reason` is only recorded for customers who left.
2. **Leakage removed:** `Churn Reason`, `Churn Score` and `CLTV` were excluded. `Churn Score` alone reaches 0.94 AUC because IBM computed it with knowledge of churn.
3. **Exploratory analysis:** churn rates by every attribute, interaction heatmaps, churn reasons, geography, chi-square / Cramér's V tests and correlations.
4. **Feature engineering:** 18 new features, including service counts, contract and payment flags, average historical spend, charge gap, `fiber_no_support` and interaction flags.
5. **Imbalance handling:** four strategies (none, class weights, SMOTE, random undersampling) compared across seven models using 5-fold stratified cross-validation, with resampling inside each fold.
6. **Models:** Logistic Regression, KNN, Decision Tree, Random Forest, HistGradientBoosting, XGBoost, LightGBM, then a tuned soft-voting ensemble.
7. **Threshold tuning:** the decision threshold is chosen on out-of-fold training predictions, not on the test set.
8. **Interpretation:** odds ratios, permutation importance, SHAP, a depth-3 decision tree and risk-segment tables.

Imbalance handling changed how many churners the models caught (average recall: none 55%, SMOTE 66%, class weights 78%, undersampling 81%) but barely changed how well they ranked customers by risk (ROC-AUC about 0.85-0.86 throughout).

## Repository contents

```
.
├── IBM_Customer_Churn_Prediction_Full.ipynb   # full analysis with outputs and charts
├── Telco_customer_churn.xlsx                  # dataset
├── churn_risk_scores.csv                      # out-of-fold risk score per customer
├── requirements.txt
└── README.md
```

`churn_risk_scores.csv` contains a churn probability, predicted class and risk tier (Low / Medium / High) for every customer. Scores are out-of-fold, so each customer is scored by a model that never saw them.

## How to run

```bash
git clone https://github.com/<ledumjephthah-hue>/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
jupyter notebook IBM_Customer_Churn_Prediction_Full.ipynb
```

A full run takes about 5 minutes on a single CPU core. Heavy results are cached in `.cache/`, so re-runs are quick. Set `FORCE_RECOMPUTE = True` in the setup cell to recompute everything. Running the notebook also creates a `charts/` folder with every chart saved as a PNG.

## Recommendations from the analysis

1. Move month-to-month customers, especially new fibre customers, onto 1- or 2-year plans.
2. Bundle Online Security and Tech Support with fibre plans or offer them as a free trial. Customers who have them churn about a third as often.
3. Encourage automatic payment. Electronic-check customers churn about 2.7x as often as other payment methods overall, and about 1.6x as often within the month-to-month group.
4. Contact the highest-risk 20-30% of customers first, using the risk-score file.
5. Investigate the fibre experience (speed, reliability, competitor offers).

## Limitations

- This is IBM's fictional sample data from a single snapshot. Any real deployment would need validation on live data and monitoring for drift.
- The findings show association, not cause. Retention actions should be A/B tested.
- Class-weighted models give inflated probabilities. Use them to rank customers and apply thresholds, not to read as literal percentages.
- At the chosen threshold, roughly 4 in 10 flagged customers would not have churned and about 28% of churners are missed. The right cut-off depends on the real cost of a retention offer versus a lost customer.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, matplotlib, seaborn, SciPy.
