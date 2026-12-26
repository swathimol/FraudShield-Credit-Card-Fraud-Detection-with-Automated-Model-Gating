# Credit Card Fraud Detection System

Compares Logistic Regression, Random Forest, XGBoost and LightGBM with hyperparameter search,
MLflow tracking, SHAP, a promotion gate, FastAPI, Docker and GitHub Actions.

## Run (Python 3.12)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.data             # downloads real data from OpenML
    python train.py
    python evaluate.py
    python gate.py
    uvicorn app:app --reload       # open http://127.0.0.1:8000/docs

## Show the gate rejecting a weak model
    python train.py --weak
    python evaluate.py
    python gate.py                 # REJECTED

View experiments: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Limitations
- Random stratified split; the OpenML copy has no Time column, so no time-based testing.
- Error costs (100 per missed fraud, 5 per false alarm) are assumptions.
- V1-V28 are anonymised, so SHAP results have no business meaning.
- The gate reuses the test set, so repeated tuning against it would bias results.
- CI uses synthetic data.

## Results
Add your measured test metrics here.
