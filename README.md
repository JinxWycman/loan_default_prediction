# 🏦 Loan Default Prediction

A machine learning app that estimates the **risk that a borrower defaults on a loan**. It includes a **Streamlit** web app tailored to Kenyan borrowers (amounts in KSh or USD) and a **FastAPI** prediction API.

## Features

- **Streamlit app**: enter income, loan amount, credit score, debt-to-income ratio and work experience. It returns the default probability, a risk level and the key decision factors
- **Kenyan context**: KSh and USD input, typical Kenyan income and loan ranges, and local banking guidelines
- **FastAPI service**: a `/predict` endpoint returning prediction, probability, risk level and recommendation
- **Class imbalance handling** with SMOTE and balanced class weights
- **Model experiments**: Random Forest, XGBoost, LightGBM and CatBoost, tuned with Optuna and explained with SHAP

## Model

The production model (`improved_model.py`) is a **Random Forest classifier** trained on Lending Club loan data with five features:

| Feature | Column in data |
|---|---|
| Annual income | `revenue` |
| Debt-to-income ratio | `dti_n` |
| Loan amount | `loan_amnt` |
| FICO credit score | `fico_n` |
| Employment experience | `experience_c` |

Risk levels and recommendations from the API:

| Default probability | Risk level | Recommendation |
|---|---|---|
| below 0.3 | low | Approve |
| 0.3 to 0.6 | medium | Review further |
| 0.6 and above | high | Reject |

`src/model_training.py` holds the wider experiment pipeline (Random Forest, XGBoost, LightGBM, CatBoost, Optuna tuning, SHAP plots).

## Tech stack

| Area | Tools |
|---|---|
| App | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| ML | scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM, CatBoost, Optuna, SHAP |
| Data | pandas, NumPy, Matplotlib, Seaborn |

## Project structure

```
loan_default_prediction/
├── app/
│   ├── frontend.py           Streamlit app
│   └── main.py               FastAPI service
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py     multi-model training with Optuna and SHAP
│   ├── predict.py
│   └── utils.py
├── notebooks/                EDA, feature engineering, model experiments
├── improved_model.py         trains the Random Forest used by the apps
├── run_pipeline.py           runs the full training pipeline
├── config/requirements.txt
└── .devcontainer/            GitHub Codespaces setup (opens the Streamlit app)
```

## Getting started

### 1. Install

```bash
git clone https://github.com/JinxWycman/loan_default_prediction.git
cd loan_default_prediction

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r config/requirements.txt
```

### 2. Get the data and train

The dataset and trained model files are not stored in the repository. Download the Lending Club loan dataset and save it as:

```
data/raw/LC_loans_granting_model_dataset.csv
```

Then train the model:

```bash
python improved_model.py
```

This creates `models/improved_model.pkl` and `models/feature_info.pkl`.

### 3. Run the apps

```bash
# Streamlit app: http://localhost:8501
streamlit run app/frontend.py

# FastAPI service: http://localhost:8000/docs
uvicorn app.main:app --reload
```

### Example API request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"annual_inc": 60000, "loan_amnt": 10000, "fico_score": 700, "dti": 18.5, "experience": 5}'
```

```json
{"prediction": 0, "probability": 0.21, "risk_level": "low", "recommendation": "Approve"}
```

*(Example values only. Your output depends on the trained model.)*

## Disclaimer

This is a learning and portfolio project. Predictions are not financial advice and should not be the only basis for a lending decision.

## Author

[JinxWycman](https://github.com/JinxWycman)
