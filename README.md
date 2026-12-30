# Credit Risk Modeling: Predicting Loan Defaults

## Project Overview

This project develops a machine learning model to estimate the probability that a borrower will default on a loan. Using borrower demographics, financial characteristics, and loan application information, the project applies logistic regression to identify patterns associated with credit risk.

The goal is to demonstrate a practical credit risk modeling workflow, including exploratory data analysis, data cleaning, feature preprocessing, model development, probability calibration, and model evaluation.

## Dataset

The project uses the [Credit Risk Dataset from Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset).

- **Observations:** 32,581 loan records
- **Features:** Borrower demographics, income, employment history, loan purpose, and credit history
- **Target variable:** `loan_status`
  - `0` = Non-default
  - `1` = Default
- **Overall default rate:** 21.82%

The original dataset is not included in this repository. Users can download it through Kaggle.

## Methodology

### 1. Exploratory Data Analysis
- Examined borrower and loan characteristics.
- Investigated missing values and extreme observations.
- Compared default rates across borrower and loan categories.
- Identified patterns associated with higher default risk.

### 2. Data Cleaning and Preprocessing
- Treated implausible ages above 100 as missing.
- Treated employment lengths above 50 years as missing.
- Retained unusually high income observations rather than automatically removing potentially valid borrowers.
- Used median imputation for numerical variables and most-frequent imputation for categorical variables.
- Standardized numerical features and one-hot encoded categorical features.

### 3. Model Development
- Developed a logistic regression classifier.
- Applied class weighting to address the imbalance between default and non-default observations.
- Used a stratified 80/20 training and testing split.
- Applied five-fold sigmoid probability calibration using `CalibratedClassifierCV`.

The primary model uses application-time borrower and loan characteristics. Variables such as loan grade and interest rate were excluded because they may reflect prior underwriting decisions.

### 4. Model Evaluation
Model performance was evaluated using:

- ROC-AUC
- Gini coefficient
- Kolmogorov-Smirnov (KS) statistic
- Brier score
- Precision, recall, and F1-score
- Confusion matrix
- Risk decile analysis

## Results
## Final Model Results

The final model was evaluated on a held-out test set of 6,517 observations. The classification threshold of 0.38 was selected using a separate validation set to avoid selecting the threshold on the test data.

| Metric | Final Test Result |
|---|---:|
| Classification Threshold | 0.38 |
| ROC-AUC | 0.8070 |
| Gini Coefficient | 0.6139 |
| KS Statistic | 46.90% |
| Brier Score | 0.1242 |
| Accuracy | 82.74% |
| Default Precision | 62.64% |
| Default Recall | 51.76% |
| Default F1-Score | 0.5668 |

The model achieved an ROC-AUC of 0.8070, demonstrating good ability to distinguish between defaulting and non-defaulting borrowers. Its Brier score of 0.1242 measures the quality of its predicted probabilities.

At the selected 0.38 threshold, the model identified 51.76% of actual defaults, with a default precision of 62.64%.

## Model Visualizations

### ROC Curve
The ROC curve evaluates the model's ability to distinguish between borrowers who default and those who do not.

![ROC Curve](images/roc_curve.png)

### Confusion Matrix
The confusion matrix illustrates correct and incorrect classifications using a 0.35 probability threshold.

![Confusion Matrix](images/confusion_matrix.png)

### Probability Calibration
The calibration curve compares predicted default probabilities with observed default rates.

![Calibration Curve](images/calibration_curve.png)

### Risk Decile Analysis
Borrowers are divided into ten groups based on predicted risk, illustrating how observed default rates change across risk levels.

![Risk Deciles](images/risk_deciles.png)

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8070 |
| Gini Coefficient | 0.6139 |
| KS Statistic | 46.90% |
| Brier Score | 0.1242 |
| Accuracy | 81.89% |
| Default Precision | 59.06% |
| Default Recall | 55.49% |
| Default F1-Score | 0.5722 |

The classification metrics above use a probability threshold of 0.35. This threshold was explored on the test set, so these threshold-dependent results should be treated as exploratory rather than as an independent final validation.

### Risk Segmentation

The model divides borrowers into ten risk groups based on their predicted probability of default.

| Risk Decile | Actual Default Rate |
|---|---:|
| 1 – Lowest Risk | 2.30% |
| 2 | 6.29% |
| 3 | 9.52% |
| 4 | 11.35% |
| 5 | 10.74% |
| 6 | 14.75% |
| 7 | 18.56% |
| 8 | 25.19% |
| 9 | 42.02% |
| 10 – Highest Risk | 77.45% |

Borrowers in the highest-risk decile had an observed default rate approximately **33.7 times** that of borrowers in the lowest-risk decile.

This demonstrates the model's ability to distinguish between lower-risk and higher-risk borrowers.

## Repository Structure

```text
credit-risk-model/
├── data/
├── images/
├── models/
│   └── credit_risk_calibrated_model.pkl
├── notebooks/
│   └── 01_Credit_Risk_Exploratory_Analysis.ipynb
├── outputs/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Download the dataset from Kaggle and place the CSV file in the `data/` directory.
5. Open the notebook:

```bash
jupyter notebook
```

6. Run `notebooks/01_Credit_Risk_Exploratory_Analysis.ipynb`.

## Limitations and Future Improvements

- Select the classification threshold using a separate validation process and evaluate it once on the held-out test set.
- Compare logistic regression with tree-based models such as Random Forest and XGBoost.
- Investigate feature importance and model interpretability.
- Evaluate model fairness across relevant borrower groups.
- Explore alternative calibration methods and additional performance metrics.
- Incorporate business costs associated with false positives and false negatives.

## Disclaimer

This project is for educational and portfolio purposes only. It is not intended for actual lending decisions or as a substitute for a production credit risk assessment system.