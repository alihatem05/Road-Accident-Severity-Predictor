# Road Accident Severity Predictor

A machine learning project that predicts **road accident severity** from historical accident data. The target is a three-class classification problem:

* **0 — Slight**
* **1 — Serious**
* **2 — Fatal**

The project focuses on building a complete machine learning workflow, from data cleaning and domain-specific feature engineering to exploratory analysis, model comparison, evaluation, and model serialization.

## Project Overview

The dataset contains road accident and casualty information, including factors such as:

* Casualty characteristics
* Road class and road type
* Road surface conditions
* Weather conditions
* Lighting conditions
* Accident date and time
* Number of vehicles
* Other accident-related attributes

The project uses these attributes to identify patterns associated with accident severity and build predictive classification models.

## Pipeline

```text
Road Accidents.xlsx
        │
        ▼
Data Preprocessing
        │
        ├── Data profiling
        ├── Duplicate removal
        ├── Date/time validation
        ├── Time feature engineering
        ├── Daylight calculation
        ├── Domain feature engineering
        └── Target encoding
        │
        ▼
Processed Dataset
        │
        ├──────────────► Exploratory Data Analysis
        │
        ▼
Train / Test Split
        │
        ▼
Preprocessing Pipeline
        │
        ├── Missing-value imputation
        ├── Standardization
        └── One-hot encoding
        │
        ▼
SMOTE
        │
        ▼
Model Evaluation
        │
        ├── Logistic Regression
        ├── KNN
        ├── Decision Tree
        ├── Random Forest
        └── XGBoost
        │
        ▼
5-Fold Stratified Cross-Validation
        │
        ▼
Best Model
        │
        ├── Test-set evaluation
        ├── Confusion matrix
        ├── Feature importance
        ├── Error analysis
        └── Serialized model
```

## Data Preprocessing

`preprocess.py` prepares the raw Excel dataset for machine learning.

The preprocessing pipeline includes:

* Column-name normalization
* Dataset profiling and missing-value analysis
* Duplicate removal
* Accident date and time validation
* Extraction of hour, month, day of week, weekend status, and time period
* Calculation of daylight/darkness using the accident location and astronomical sunrise/sunset times
* Detection of adverse lighting, road, and weather conditions
* Creation of an aggregated `adverse_condition_score`
* Encoding accident severity as `0`, `1`, and `2`
* Ordinal encoding of road class
* Data-type optimization
* Creation of the final modeling dataset

The target distribution is highly imbalanced, particularly for fatal accidents, so class imbalance is explicitly considered during model training.

## Exploratory Data Analysis

`eda.py` generates visualizations for understanding the relationship between accident characteristics and severity.

The analysis includes:

* Severity distribution
* Numerical feature histograms
* Numerical feature distributions across severity classes
* Stacked categorical distributions
* Relationships involving:

  * Casualty age
  * Number of vehicles
  * Accident time
  * Adverse-condition score
  * Sex
  * Casualty type
  * Road class
  * Road type
  * Lighting
  * Weather
  * Road surface

Generated plots are saved under the `output/` directory.

## Machine Learning Models

`modeling.py` trains and evaluates five classification algorithms:

| Model               | Configuration                                     |
| ------------------- | ------------------------------------------------- |
| Logistic Regression | Balanced class weights                            |
| KNN                 | 15 nearest neighbors                              |
| Decision Tree       | Balanced class weights                            |
| Random Forest       | 300 trees with balanced class weights             |
| XGBoost             | 350 boosting trees with tuned learning parameters |

Each model is placed inside an `imblearn` pipeline containing preprocessing and **SMOTE** oversampling.

A `DummyClassifier` is also evaluated as a baseline to provide a reference point for the machine learning models.

## Model Evaluation

Models are evaluated using **5-fold stratified cross-validation**.

The main model-selection metric is **macro F1-score**, which gives equal importance to each severity class and is therefore more appropriate for the heavily imbalanced target.

Additional metrics include:

* Weighted F1-score
* Weighted one-vs-rest ROC AUC
* Test-set macro F1
* Test-set weighted F1
* Confusion matrix
* Classification report

The best-performing model according to cross-validation macro F1 is then retrained on the training data and evaluated on the held-out test set.

## Feature Importance

The project also analyzes which features contribute most to the selected model's predictions.

Feature importance is obtained using:

* Native model feature importance when available
* Absolute model coefficients for linear models
* Permutation importance using macro F1 when necessary

The top features are exported to CSV and visualized as a bar chart.

## Error Analysis

The final model evaluation includes an error-analysis report showing:

* Test macro F1
* Misclassification rate
* Most common true-versus-predicted class confusions
* Notes about the instability of metrics for the small fatal-accident class

This helps identify where the model has difficulty distinguishing between severity levels.

## Project Structure

```text
Road-Accident-Severity-Predictor/
│
├── ai/
│
├── Road Accidents.xlsx
├── weather_nominal.csv
│
├── preprocess.py
├── eda.py
├── modeling.py
│
└── output/
    ├── df_model.csv
    ├── df_full_enriched.csv
    ├── casualty_severity.png
    ├── hist_*.png
    ├── boxplot_*.png
    ├── stacked_*.png
    │
    └── model_artifacts/
        ├── best_model_*.joblib
        ├── cv_leaderboard.csv
        ├── metrics.json
        ├── feature_importance.csv
        ├── error_summary.md
        └── figures/
            ├── confusion_matrix.png
            └── feature_importance_top.png
```

## Requirements

Install the required Python packages with:

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn openpyxl astral pytz joblib
```

## Running the Project

### 1. Preprocess the dataset

```bash
python preprocess.py
```

This creates the processed datasets inside `output/`.

### 2. Run exploratory analysis

```bash
python eda.py
```

This generates the EDA visualizations inside `output/`.

### 3. Train and evaluate the models

```bash
python modeling.py
```

This performs cross-validation, selects the best model, evaluates it on the test set, generates analysis artifacts, and saves the trained model.

`modeling.py` expects `output/df_model.csv`, so `preprocess.py` should be run first.

## Technologies

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **imbalanced-learn**
* **XGBoost**
* **Matplotlib**
* **Seaborn**
* **Astral**
* **Joblib**

## Output

The project produces:

* Processed datasets
* Exploratory visualizations
* Cross-validation leaderboard
* Classification metrics
* Confusion matrix
* Feature-importance analysis
* Error-analysis report
* Serialized best-performing model

The trained pipeline is saved as a `.joblib` artifact, allowing the complete preprocessing and model pipeline to be reused later.

## Goal

The project demonstrates a complete tabular machine learning workflow for an imbalanced, multi-class prediction problem, with particular emphasis on **feature engineering, class imbalance handling, model comparison, and interpretable evaluation**.
