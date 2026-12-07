# Assignment 15: Loan Default Prediction

**Student:** Tuzinde Mundende
**Program:** Willis College
**Notebook:** `Assignment15_Loan_Default_Prediction.ipynb` (Google Colab)

## Project overview

A financial institution wants to know which borrowers are likely to default. This project:

1. Explores and cleans the course `bank-loan.csv` dataset (summary statistics, distributions, correlations, box plots).
2. Engineers five new features that describe debt burden and stability.
3. Trains a **Random Forest** classifier (with a logistic regression baseline) and evaluates it with accuracy, a confusion matrix, a classification report and ROC AUC.
4. Explains the model with **feature importance**, **permutation importance** and **SHAP** (global summary and one local waterfall).
5. Checks **fairness** across age groups and education levels with Fairlearn.
6. Scores the 150 new applicants in the file into Low, Medium and High risk bands.

## Dataset

`bank-loan.csv` (IBM SPSS "bankloan" sample data, provided by the course). 850 rows, 9 columns.

| Column | Meaning |
|---|---|
| age | Age in years |
| ed | Education level (1 = did not finish high school ... 5 = post-graduate) |
| employ | Years with current employer |
| address | Years at current address |
| income | Household income ($000s) |
| debtinc | Debt-to-income ratio (%) |
| creddebt | Credit card debt ($000s) |
| othdebt | Other debt ($000s) |
| default | 1 = defaulted, 0 = repaid, blank = new applicant |

- 700 rows have a known outcome (183 defaults, 26.1%). The other **150 rows are new applicants** with no outcome. They are kept aside and scored at the end.
- No feature has missing values. A median imputer is still in the pipeline so new data with gaps will not break the model.
- `ed` is one-hot encoded and all numeric features are standardized (StandardScaler).

## Feature engineering

| New feature | Formula | Why |
|---|---|---|
| total_debt | creddebt + othdebt | Total amount owed |
| credit_debt_share | creddebt / total_debt | Credit card debt is costly and a common warning sign |
| income_to_debt | income / total_debt | How many times income covers debt (ability to repay) |
| employ_ratio | employ / (age - 15) | Job stability relative to working life, so young borrowers are not judged only on raw years |
| address_ratio | address / (age - 15) | Residential stability relative to age |

`employ_ratio` and `income_to_debt` were among the four most important features.

## Results (test set, 175 borrowers)

| Model | Accuracy | Precision (default) | Recall (default) | F1 | ROC AUC |
|---|---|---|---|---|---|
| Random Forest | 0.754 | 0.52 | 0.72 | 0.61 | 0.840 |
| Logistic Regression | 0.760 | 0.53 | 0.76 | 0.63 | 0.855 |

Both models use `class_weight="balanced"` so they catch most defaulters (recall 0.72 to 0.76) instead of predicting "repaid" for everyone. On this small dataset, the simpler logistic regression performed slightly better, which is reported honestly.

**Main drivers of default (permutation importance and SHAP):** high debt-to-income ratio, low income compared with debt, short time with the current employer and high credit card debt.

**Fairness:** the dataset has no gender column, so the model was compared across age groups and education levels. Recall was similar across age groups (0.70 to 0.73), and borrowers under 30 were flagged more often mainly because they really default more (41% vs 19 to 24%). The bigger gaps were by education: the model caught 83% of defaulters with a degree but only 63% of those with high school, and wrongly flagged 36% of good borrowers with some college compared with 19% of those without high school. Some groups are small (14 to 25 people), so these gaps need checking on more data.

**New applicants:** 78 Low risk, 42 Medium risk, 30 High risk.

## How to run

1. Open `Assignment15_Loan_Default_Prediction.ipynb` in Google Colab (use the **Open in Colab** badge at the top of the notebook).
2. Click **Runtime > Run all**. A normal CPU runtime is enough; it finishes in about a minute.
3. The notebook installs `fairlearn` and `shap` if needed and loads `bank-loan.csv` directly from this repository. Charts and CSV results are saved to an `outputs/` folder.

To run locally:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn shap fairlearn
jupyter notebook Assignment15_Loan_Default_Prediction.ipynb
```

## Repository contents

| File | Description |
|---|---|
| `Assignment15_Loan_Default_Prediction.ipynb` | All code with outputs (Tasks 1 to 4) |
| `bank-loan.csv` | Dataset |
| `README.md` | This file |
