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


{
      "precision": 0.564625850340136,
         "recall": 0.8736842105263158,
      "f1": 0.6859504132231405,
      "pr_auc": 0.8532153838629766,
      "roc_auc": 0.9701319900517388,
      "cost": 1520
}
Top SHAP features: ['V14', 'V12', 'V3', 'V4', 'V10']

(.venv) C:\Users\acer\Downloads\fraud-detection-mlops\fraud-detection-mlops>python gate.py
PROMOTED to models/production



On a held-out test set, the Random Forest model caught 83 of 95 frauds (87% recall). About 56% of its alerts were real fraud, with 64 false alarms. It achieved a PR-AUC of 0.85, showing good performance on highly imbalanced data.

Metric	Value	In simple words
Recall	0.87	Caught 87 of every 100 frauds
Precision	0.56	About 56 of every 100 alerts were real fraud
F1	0.69	A balance of precision and recall
PR-AUC	0.85	How well it balances the two across all thresholds
ROC-AUC	0.97	How well it ranks fraud above normal payments
Cost	1520	12 missed frauds × 100, plus 64 false alarms × 5

<img width="764" height="406" alt="image" src="https://github.com/user-attachments/assets/bd56c426-4d9f-4400-8f03-fcb8d7e8b515" />

<img width="902" height="245" alt="image" src="https://github.com/user-attachments/assets/5adba31a-551c-40f1-9b5f-1a62db1ec0a7" />

<img width="910" height="373" alt="image" src="https://github.com/user-attachments/assets/e6e22cc3-1d95-4264-8e0c-3ee57036fcb4" />
<img width="913" height="376" alt="image" src="https://github.com/user-attachments/assets/652e7481-b8e4-4471-a971-e5135a140e38" />

