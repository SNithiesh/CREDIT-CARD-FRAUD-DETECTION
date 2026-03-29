# Credit Card Fraud Detection

A modular Python ML pipeline for binary classification of fraudulent credit card transactions. Trains and compares Logistic Regression, Decision Tree, and Random Forest classifiers with proper handling of severe class imbalance.

---

## Project Structure

```
TASK 2/
├── fraudTrain.csv               # Training data (1.29M transactions)
├── fraudTest.csv                # Test data (555K transactions)
├── main.py                      # CLI runner — executes the full pipeline & saves artifacts
├── dashboard.py                 # Streamlit Dashboard — high-end interactive UI
├── assets/
│   └── style.css                # 'Neural Night' premium styling
├── models/                      # Auto-generated model artifacts (ignored by git)
├── modules/
│   ├── data_loader.py           # Load and validate CSVs
│   ├── preprocessor.py          # Clean data, fix dtypes
│   ├── eda.py                   # Exploratory visualizations
│   ├── feature_engineer.py      # Feature creation, encoding, scaling
│   ├── model_trainer.py         # Train LR, Decision Tree, Random Forest
│   └── evaluator.py             # Metrics, confusion matrix, ROC curves
└── tests/                       # Unit tests
```

---

## Problem Statement

Credit card fraud is rare (~0.58% of transactions) but costly. Standard accuracy metrics are misleading — a model that predicts "not fraud" every time gets 99.4% accuracy but catches zero fraud. This pipeline uses `class_weight='balanced'` and evaluates models on Precision, Recall, F1, and ROC-AUC instead.

---

## Dataset

| Split | Rows | Fraud Rate |
|-------|------|------------|
| Train | 1,296,675 | 0.58% |
| Test  | 555,719   | 0.39% |

Features include: transaction amount, merchant category, customer location, merchant location, timestamp, customer demographics.

---

## Pipeline Steps

### 1. Data Loading (`data_loader.py`)
- Reads `fraudTrain.csv` and `fraudTest.csv`
- Validates all required columns are present
- Prints shape and fraud rate for each split

### 2. Preprocessing (`preprocessor.py`)
- Drops duplicate rows
- Validates no nulls in critical columns (`amt`, `is_fraud`, `trans_date_trans_time`)
- Casts `trans_date_trans_time` and `dob` to `datetime64`

### 3. Exploratory Data Analysis (`eda.py`)
Five independent visualizations:
- Class distribution (fraud vs legitimate)
- Transaction amount by class
- Fraud rate by merchant category
- Fraud rate by hour of day
- Fraud rate by gender

### 4. Feature Engineering (`feature_engineer.py`)
| Feature | Description |
|---------|-------------|
| `hour` | Hour of transaction (0–23) |
| `day_of_week` | Day of week (0=Mon, 6=Sun) |
| `month` | Month of transaction (1–12) |
| `age` | Customer age at transaction time |
| `geo_distance` | Euclidean distance between customer and merchant |
| `gender_enc` | Binary: F=0, M=1 |
| `category_enc` | Label-encoded merchant category |
| `state_enc` | Label-encoded customer state |

All PII columns (names, card numbers, addresses) are dropped before modeling.

### 5. Model Training (`model_trainer.py`)
All models use `class_weight='balanced'` to handle class imbalance.

| Model | Key Hyperparameters |
|-------|---------------------|
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Decision Tree | `max_depth=10`, `random_state=42` |
| Random Forest | `n_estimators=100`, `max_depth=15`, `n_jobs=-1` |

Note: Logistic Regression is trained on scaled features; tree models use unscaled features.

### 6. Evaluation (`evaluator.py`)
- Classification report (Precision, Recall, F1 per class)
- Confusion matrix
- ROC-AUC score
- ROC curves (all models overlaid)
- Feature importance chart (Random Forest)

---

## 🛡️ Neural Night Dashboard

The project now includes a **premium Streamlit dashboard** for a professional visual experience.

### Key Visual Features:
- **Neural Overview**: High-impact cards showing dataset and model statistics.
- **Model Benchmarking**: Interactive Plotly charts comparing performance across all algorithms.
- **Live Simulation**: A real-time fraud diagnosis tool for testing custom transaction inputs.
- **Premium Aesthetics**: Specifically designed "Neural Night" dark theme with glassmorphism effects.

---

## How to Run

### Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run the full pipeline (generates artifacts)
```bash
python main.py
```

### Run the Neural Night Dashboard
```bash
streamlit run dashboard.py
```

### Custom dataset paths
```bash
python main.py --train path/to/train.csv --test path/to/test.csv
```

### Run tests
```bash
pip install pytest
python -m pytest tests/ -v
```

---

## Key Findings

- **Random Forest** achieves the highest ROC-AUC (~0.95+), making it the best model for this task
- **Transaction amount** (`amt`) is the strongest fraud predictor
- **Geographic distance** between customer and merchant is a strong signal — large distances are suspicious
- **Hour of day** matters — late night / early morning transactions have higher fraud rates
- **Merchant category** is informative — online shopping and grocery categories show higher fraud rates

---

## Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
pytest
streamlit
plotly
joblib
```
