# Banking Account Fraud (BAF) Dataset

# > ⚠️ Dataset Access

The dataset used in this project comes from the **Bank Account Fraud (BAF) Dataset Suite**, 
released for the NeurIPS 2022 competition. Due to its size (millions of records across multiple 
variants), the dataset is **not included in this repository**. 

To work with the data, please download it directly from Kaggle:

🔗 [Bank Account Fraud Dataset (NeurIPS 2022) on Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

or

```
import kagglehub

# Download latest version
path = kagglehub.dataset_download("sgpjesus/bank-account-fraud-dataset-neurips-2022")

print("Path to dataset files:", path)
```
Once downloaded, place the files in a local `data/` directory (or update the paths in the notebooks 
accordingly).

## Context
- Real-world banking account applications dataset (1M instances, 30 variables)
- Objective: Fraud detection in account opening applications
- High-risk domain where false positives lead to rejected legitimate customers and false negatives result in economic losses
- Data spans 8 months with distribution shifts over time

## Dataset Characteristics

### Size and Structure
- 1 million instances with 30 features plus target variable
- Features include applicant information, behavioral metrics, and device data
- Target variable: `fraud_bool` (binary classification)

### Class Imbalance
- Extreme imbalance: fraud rate between 0.8% - 1.5% overall
- Fraud rate varies by month, showing temporal patterns
- Fraud rate increases with age (from ~0.5% for 20s to ~5.3% for 90s)
- Highest income decile (0.9) shows significantly higher fraud rate (~2.2%)

### Temporal Aspects
- Data spans 8 months (0-7) with distribution shifts
- Recommended temporal split: train on months 0-5, test on months 6-7
- Feature distributions and fraud patterns change over time

### Protected Attributes
- Age (`customer_age`): Rounded to decade, ranges from 10s to 90s
- Income (`income`): Presented in decile form [0.1, 0.9]
- Employment status (`employment_status`): 7 anonymized categories

### Feature Types
- **Categorical features (5)**: payment_type, employment_status, housing_status, source, device_os
- **Binary features (7)**: fraud_bool, email_is_free, phone_home_valid, phone_mobile_valid, has_other_cards, foreign_request, keep_alive_session
- **Numeric features (18)**: Various metrics including velocity features, risk scores, etc.

### Missing Values
- Several features use sentinel values (-1) to represent missing data
- `intended_balcon_amount` has ~74% missing values
- Missing values themselves may be predictive signals

### Fairness Considerations
- Significant disparities in fraud rates across protected groups:
  - Age groups: Older applicants have up to 10× higher fraud rates than younger ones
  - Income levels: Highest decile has 2× higher fraud rate than average
  - Employment status: Some categories (e.g., CC) have 2.5× higher fraud rates
- Dataset exhibits different prevalence of fraud between demographic groups
- Disparities in feature separability between groups
- Bias shifts over time (distribution shift)

### Feature Correlations
- Strongest numeric correlations:
  - credit_risk_score ↔ proposed_credit_limit (0.61)
  - velocity_24h ↔ velocity_4w (0.54)
  - velocity_6h ↔ velocity_24h (0.46)
- Categorical features with strong fraud signals:
  - housing_status: Category BA has 3.4× higher fraud rate
  - device_os: Windows users have 2.2× higher fraud risk
  - employment_status: Category CC shows 2.2× higher fraud rate

### Outlier Characteristics
- Several features have heavy-tailed distributions
- Most outliers represent valid signals rather than errors
- Different handling recommended for tree-based vs. linear models:
  - Tree-based models: Keep raw values, leverage natural distributions
  - Linear/neural models: Apply transformations (log, winsorization) to stabilize distributions

## Modeling Implications
- Complex modeling required due to extreme class imbalance and temporal dynamics
- Need to evaluate both performance metrics and fairness metrics
- Recommended metrics: AUC, PR-AUC, TPR@5%FPR (accuracy would be misleading)
- Dataset designed as a stress test for ML in realistic scenarios with fairness considerations
- Privacy guaranteed: Data is synthetic (generated with GAN + Laplacian noise)