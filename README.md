# Bank Account Fraud Detection

## Project Overview
This repository contains a comprehensive analysis and implementation of machine learning models for bank account fraud detection using the Bank Account Fraud (BAF) dataset suite. The project addresses the critical challenge of detecting fraudulent bank account applications in a highly imbalanced, biased, and temporally evolving environment.

## Problem Statement
Machine Learning research typically relies on public datasets to evaluate new techniques. However, most of these resources focus on "popular" areas like computer vision or natural language processing, neglecting tabular data despite its critical role in high-risk sectors like finance. In a scenario as critical as bank fraud detection, where an incorrect decision can result in significant financial losses or unjust exclusion of individuals from basic services, this gap becomes particularly problematic.

To address this gap, the Bank Account Fraud (BAF) suite was created - a collection of synthetic but realistic datasets that allow for model evaluation under scenarios of extreme imbalance, bias, and temporal changes in distributions.

## Dataset Description
The BAF dataset consists of 30+ features representing properties of bank account applications, including:

- **Demographic information**: Age, income, employment status, housing status
- **Application details**: Payment type, credit risk score, proposed credit limit
- **Behavioral metrics**: Session length, device information, email properties
- **Temporal features**: Days since request, velocity metrics

Key characteristics of the dataset:
- Extreme class imbalance (~1% fraud rate)
- Protected attributes that may introduce bias (age, income, employment status)
- Temporal drift in data distributions across months
- Missing values represented by sentinel values (-1)

## Methodology

### Data Exploration
- Comprehensive exploratory data analysis to understand feature distributions
- Analysis of class imbalance and its variation across different demographic groups
- Correlation analysis to identify relationships between features
- Outlier detection and handling strategies

### Preprocessing
- Handling missing values by replacing sentinel values with NaN
- Feature type conversion (categorical, binary, ordinal)
- Temporal train/validation/test split (months 0-4 for training, 5 for validation, 6-7 for testing)
- Ordinal encoding for categorical features

### Model Training and Evaluation
Multiple machine learning models were implemented and evaluated:

1. **LightGBM**: Gradient boosting framework optimized for handling categorical features and class imbalance
2. **Logistic Regression & SVM**: Linear models as baselines
3. **Isolation Forest**: Unsupervised anomaly detection approach
4. **Neural Networks**: Deep learning approach for fraud detection

Models were evaluated using metrics appropriate for imbalanced classification:
- ROC-AUC (Area Under the Receiver Operating Characteristic curve)
- PR-AUC (Area Under the Precision-Recall curve)
- Precision, Recall, and F1-score at various thresholds
- TPR@5%FPR (True Positive Rate at 5% False Positive Rate)

### Fairness Analysis
- Evaluation of model performance across different demographic groups
- Analysis of false positive and false negative rates by protected attributes
- Identification of potential biases in model predictions

## Models Implemented

### LightGBM
- Handles categorical features natively
- Addresses class imbalance through scale_pos_weight parameter
- Hyperparameter optimization using Optuna
- Best performance with ROC-AUC ~0.89 and PR-AUC ~0.19

### Logistic Regression & SVM
- Baseline linear models for comparison
- Feature scaling and transformation required
- Less effective than tree-based models but more interpretable

### Isolation Forest
- Unsupervised approach that doesn't require labeled data
- Identifies anomalies based on feature isolation
- Useful for detecting novel fraud patterns

### Neural Networks
- Deep learning approach with multiple hidden layers
- Requires careful handling of categorical features and class imbalance
- Competitive performance with proper architecture and training

## Results and Findings
- Tree-based models (particularly LightGBM) performed best for fraud detection
- Class imbalance is a significant challenge requiring specialized techniques
- Temporal drift affects model performance, necessitating regular retraining
- Trade-off between precision and recall is critical for practical deployment
- Fairness considerations are important as models may perform differently across demographic groups

## Usage Instructions
1. Data exploration: Run `data_exploration.ipynb` to understand the dataset
2. Preprocessing: Execute `Preprocesamiento.ipynb` to prepare data for modeling
3. Model training: Choose one of the model implementation notebooks:
   - `Models/LGBM/lgbm_fullds_train.ipynb`
   - `Models/LR_SVM/LR_SVM_FRAUD.ipynb`
   - `Models/Isolation_forest/isolation_forest.ipynb`
   - `Models/NN/RedesNeuronalesRetoFraude.ipynb`

## Future Steps

Despite the progress achieved with the BAF suite and the evaluated models, there is still room to advance the state of the art in fraud detection with ML. Key future challenges include:

- **Adaptation to dynamic and adversarial environments**  
  Fraudsters constantly evolve their strategies. Models must incorporate online learning, drift detection, and adversarial training to remain effective over time.  

- **Multidimensional fairness and fair evaluation**  
  Beyond age, future models should account for multiple sensitive attributes (income, gender, employment status, etc.), with metrics that measure fairness across recall, precision, and calibration.  

- **Robust privacy**  
  Current noise injection is insufficient. Future work should explore generative models with built-in differential privacy (e.g., DP-CTGAN, PATE-GAN) to balance privacy protection with predictive utility.  

- **Computational efficiency and scalability**  
  Neural networks are powerful but costly. New architectures should combine their flexibility with the efficiency of models like LightGBM to scale to millions of records in real-world settings.  

- **Explainability and user trust**  
  In banking, predictions must be interpretable. Integrating explainable AI will help regulators, customers, and auditors understand model decisions and reduce hidden bias risks.  

- **Integration with real processes and regulations**  
  Models must comply with strict legal frameworks (e.g., GDPR) and integrate seamlessly into existing decision pipelines without introducing bottlenecks or harming customer experience.
