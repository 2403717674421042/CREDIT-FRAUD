# Credit Risk and Loan Default Prediction

**CreditGuard – AI Powered Credit Risk Analytics** is a complete, end-to-end Data Science, Machine Learning, and Flask Web Application that estimates loan default probability, categorizes borrower risk into configurable tiers (**Low / Medium / High Risk**), and provides local, non-causal prediction explanations using SHAP and Logistic Regression log-odds.

> **Experimental Disclaimer:** All predictions, probabilities, risk tiers, and feature attributions produced by this system are **experimental decision-support outputs** trained on historical public data. They are **not** actual lending decisions, credit scores, or financial advice.

---

## 1. Project Overview

Retail lenders must evaluate borrower creditworthiness accurately while managing class imbalance (far fewer defaults than repaid loans). **CreditGuard** delivers:

- A leak-free **scikit-learn + imbalanced-learn** preprocessing and **SMOTE** training pipeline.
- Hyperparameter-tuned comparison between **Logistic Regression** and **Random Forest Classifier** using 5-fold stratified cross-validation.
- A full **Exploratory Data Analysis (EDA)** Jupyter Notebook with observations below every chart.
- A responsive, dark-navy **Flask + Bootstrap 5 + Chart.js** web dashboard connected directly to real dataset statistics and saved Joblib models.
- Individual prediction explainability via **SHAP TreeExplainer** (Random Forest) and exact log-odds contributions (Logistic Regression).

## 2. Problem Statement

Loan default prediction is a high-stakes binary classification task (`0 = No Default`, `1 = Default`) with notable class imbalance (**21.87% default** vs. **78.13% non-default** after cleaning). Relying on accuracy alone is misleading; models must be evaluated on **ROC-AUC**, **Precision-Recall AUC (PR-AUC)**, **minority-class Recall**, **Precision**, and **F1-Score**.

## 3. Objectives

1. Clean and inspect a real-world public credit risk dataset while preventing data leakage.
2. Address training class imbalance with **SMOTE** strictly inside cross-validation training folds.
3. Train, tune, and compare **Logistic Regression** and **Random Forest Classifier**.
4. Classify borrowers into configurable **Low**, **Medium**, and **High Risk** tiers with clear review recommendations.
5. Deploy models behind a validated, error-resilient **Flask** web application and JSON API.

## 4. Technologies Used

- **Programming:** Python 3.10+ (tested on Python 3.13)
- **Data Processing:** Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, imbalanced-learn (`SMOTE`), Joblib, SHAP
- **Visualization:** Matplotlib, Seaborn, Plotly, Chart.js
- **Backend:** Flask, Werkzeug
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons
- **Testing & Notebooks:** Pytest, Jupyter Notebook

## 5. Dataset Source and Description

- **Dataset:** Public Credit Risk Dataset (`credit_risk_dataset.csv`)
- **Kaggle Reference:** <https://www.kaggle.com/datasets/laotse/credit-risk-dataset>
- **Direct Raw CSV Mirror:** `https://raw.githubusercontent.com/PhilChodrow/ml-notes/main/data/credit-risk/credit_risk_dataset.csv`
- **Synthetic Data?** **No** — real public dataset included in `dataset/raw/credit_risk_dataset.csv`.

If you ever need to re-download the dataset manually, save `credit_risk_dataset.csv` inside `dataset/raw/`.

| Feature | Type | Description |
| :--- | :--- | :--- |
| `person_age` | Numeric | Borrower age in years |
| `person_income` | Numeric | Annual income (USD) |
| `person_home_ownership` | Categorical | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | Numeric | Employment length in years (895 missing values) |
| `loan_intent` | Categorical | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` |
| `loan_grade` | Categorical | Credit risk grade (`A` to `G`) |
| `loan_amnt` | Numeric | Loan amount requested (USD) |
| `loan_int_rate` | Numeric | Annual interest rate % (3,116 missing values) |
| `loan_percent_income` | Numeric | Loan-to-income ratio (`loan_amnt / person_income`) |
| `cb_person_default_on_file` | Categorical | Historical default flag (`Y` / `N`) |
| `cb_person_cred_hist_length` | Numeric | Credit history length in years |
| `loan_status` | **Target** | `0 = No Default`, `1 = Default` |

**Cleaning Summary (Executed):**
- Raw dataset: **32,581 rows × 12 columns** (4,011 missing cells, 165 exact duplicates)
- Duplicates removed: **165**
- Physically impossible outliers removed (`person_age > 100` or `person_emp_length > 60`): **7**
- Final cleaned dataset: **32,409 rows** (`25,927` train / `6,482` stratified held-out test)

## 6. Project Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>(32,581 rows)"] --> B["Cleaning &amp; Schema Inspection<br/>(src/preprocessing.py)"]
    B --> C["Stratified 80/20 Split"]
    C --> D["ImbPipeline<br/>(Impute + Scale + OneHot + SMOTE)"]
    D --> E["5-Fold CV Tuning<br/>LR &amp; Random Forest"]
    E --> F["Evaluation &amp; Plots<br/>(src/evaluation.py)"]
    E --> G["Joblib Artifacts<br/>(models/*.pkl)"]
    G --> H["Flask Web App &amp; API<br/>(app.py)"]
    H --> I["Dashboard + Risk Predictor<br/>+ SHAP Explanations"]
```

## 7. Folder Structure

```text
Credit-Risk-and-Loan-Default-Prediction/
├── dataset/
│   ├── raw/
│   │   └── credit_risk_dataset.csv
│   └── processed/
│       ├── credit_risk_processed.csv
│       ├── train_split.csv
│       └── test_split.csv
├── notebooks/
│   └── credit_risk_analysis.ipynb
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── preprocessor.pkl
│   ├── scaler.pkl
│   └── model_metadata.json
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── dashboard.js
│   └── images/
│       ├── confusion_matrices.png
│       ├── roc_curve.png
│       ├── precision_recall_curve.png
│       ├── model_comparison.png
│       └── feature_importance.png
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── prediction.html
│   ├── about.html
│   └── error.html
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluation.py
│   └── prediction.py
├── tests/
│   └── test_app.py
├── screenshots/
│   └── README.md
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## 8. Installation Instructions (Windows / VS Code)

1. Open the project folder in **VS Code** and open a terminal (`Ctrl + \``).
2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the virtual environment:

```bash
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## 9. Execution Commands

Train models and generate evaluation artifacts:

```bash
python src/train.py
```

Run the automated test suite:

```bash
pytest -v
```

Run the Flask web application:

```bash
python app.py
```

Open in your browser:

```text
http://127.0.0.1:5000
```

## 10. Model Training Procedure

Both algorithms are trained inside `imblearn.pipeline.Pipeline` to guarantee zero data leakage:

1. **Numeric pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`
2. **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
3. **Class imbalance:** `SMOTE(random_state=42)` applied **only on training folds** (minority ratio = `0.2187`).
4. **Cross-validation:** 5-fold `StratifiedKFold` optimizing `roc_auc`:
   - **Logistic Regression (`GridSearchCV`):** best params `C=5.0`, `solver='liblinear'` (CV ROC-AUC = `0.8698`).
   - **Random Forest Classifier (`RandomizedSearchCV`, 12 candidates):** best params `n_estimators=350`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=4`, `max_features='sqrt'` (CV ROC-AUC = `0.9277`).
5. **Final selection:** **Random Forest Classifier** selected based on superior ROC-AUC (`0.9343`) and overall precision-recall balance.

## 11. Model Evaluation Metrics (Actual Held-Out Test Set: 6,482 Records)

| Model | Accuracy | Precision | Recall (Default) | F1-Score | ROC-AUC | PR-AUC | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8058 | 0.5389 | **0.7764** | 0.6362 | 0.8710 | 0.7098 | 0.8698 |
| **Random Forest (Selected)** | **0.9281** | **0.9139** | 0.7412 | **0.8185** | **0.9343** | **0.8877** | **0.9277** |

**Confusion Matrices (Threshold = 0.50):**
- **Logistic Regression:** `TN = 4,122`, `FP = 942`, `FN = 317`, `TP = 1,101`
- **Random Forest:** `TN = 4,965`, `FP = 99`, `FN = 367`, `TP = 1,051`

**Key Insight:** Random Forest dramatically cuts false positives (`99` vs. `942`) and achieves much higher ROC-AUC (`0.9343` vs. `0.8710`) and PR-AUC (`0.8877` vs. `0.7098`). Logistic Regression captures slightly higher raw default-class recall (`0.7764` vs. `0.7412`) at the cost of substantially more false alarms.

### Top Predictive Features (Random Forest Grouped Importance — Non-Causal)
1. **Loan-to-Income Ratio** (`0.2000`)
2. **Loan Grade** (`0.1472`)
3. **Annual Income** (`0.1359`)
4. **Interest Rate** (`0.1182`)
5. **Home Ownership** (`0.1057`)
6. **Loan Intent** (`0.0863`)

## 12. Configurable Risk Thresholds

Defined in `src/config.py` (`RISK_THRESHOLDS`). These are **experimental decision-support cutoffs**, not universal regulatory lending standards:

- **Low Risk:** Predicted probability `< 30%`
- **Medium Risk:** `30% ≤` Predicted probability `< 60%`
- **High Risk:** Predicted probability `≥ 60%`

On the 6,482 unseen test records scored by the selected Random Forest model:
- **Low Risk:** 4,619 records
- **Medium Risk:** 815 records
- **High Risk:** 1,048 records

## 13. Dashboard Features

- **Home (`/`):** Project overview, pipeline architecture, live champion model snapshot, and disclaimer.
- **Analytics Dashboard (`/dashboard`):** Dynamic KPIs and 6 interactive Chart.js charts powered by `/api/dashboard` (Default vs. Non-Default, Risk Tier Distribution, Loan Amount, Income, Loan Purpose vs. Default Rate, Model Comparison, and Grouped Feature Importance) plus embedded diagnostic evaluation plots.
- **Loan Default Prediction (`/predict`):** Validated 10-field borrower form with live Loan-to-Income preview, model selector, probability gauge, configurable risk tier, **SHAP / log-odds individual explanation bars**, and review checklist.
- **About Project (`/about`):** Problem statement, dataset details, algorithm descriptions, limitations, and technology stack.
- **JSON API:** `GET /api/health`, `GET /api/dashboard`, and `POST /api/predict`.

## 14. Evaluation Charts & Visualizations

| Confusion Matrices | ROC Curve |
| :---: | :---: |
| ![Confusion Matrices](static/images/confusion_matrices.png) | ![ROC Curve](static/images/roc_curve.png) |

| Precision-Recall Curve | Model Comparison |
| :---: | :---: |
| ![Precision-Recall Curve](static/images/precision_recall_curve.png) | ![Model Comparison](static/images/model_comparison.png) |

| Top 15 Feature Importances (Non-Causal) |
| :---: |
| ![Feature Importance](static/images/feature_importance.png) |

Live browser UI screenshots can be saved to `screenshots/` after running `python app.py`.

## 15. Future Enhancements

- Add gradient boosting models (**XGBoost**, **LightGBM**, **CatBoost**) and probability calibration (`CalibratedClassifierCV`).
- Introduce interactive threshold tuning slider on the dashboard to explore Precision–Recall cost trade-offs.
- Add fairness/disparate-impact auditing and drift monitoring.
- Containerize with Docker and add GitHub Actions CI for automated pytest checks.

## 16. Limitations

- Historical public data lacks macroeconomic context, repayment timing, and borrower-level temporal splits.
- Feature importance and SHAP values capture predictive association, **not causality**.
- Risk cutoffs (`30%` / `60%`) are illustrative defaults and must be tuned to business loss matrices before real use.
- Not compliant with lending regulations or fair-credit auditing requirements out of the box.

## 17. GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: CreditGuard ML Credit Risk & Loan Default Prediction"
git branch -M main
git remote add origin https://github.com/<your-username>/Credit-Risk-and-Loan-Default-Prediction.git
git push -u origin main
```

## 18. License & Author

- **License:** MIT License (see [LICENSE](LICENSE)).
- **Author:** CreditGuard Project Team / Portfolio Developer — replace with your name, GitHub profile, and contact links before publishing.
