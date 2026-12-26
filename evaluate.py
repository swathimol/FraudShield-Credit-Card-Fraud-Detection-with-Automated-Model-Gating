import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap
from src.data import load_splits
from src.metrics import evaluate_scores

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/creditcard.csv")
    args = a.parse_args()
    d = Path("models/candidate")
    pipe = joblib.load(d / "model.joblib")
    meta = json.loads((d / "meta.json").read_text())
    X, y = load_splits(args.data)[2]
    m = evaluate_scores(y, pipe.predict_proba(X)[:, 1], meta["threshold"])
    (d / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    if meta["model"] in ("xgboost", "lightgbm", "random_forest"):
        Z = pipe[:-1].transform(X.head(200))
        v = np.asarray(shap.TreeExplainer(pipe[-1]).shap_values(Z))
        if v.ndim == 3:
            v = v[..., 1]
        names = list(X.columns) + ["log_amount"]
        imp = pd.Series(np.abs(v).mean(axis=0), index=names).sort_values(ascending=False)
        imp.to_csv(d / "shap_importance.csv", header=["mean_abs_shap"])
        print("Top SHAP features:", list(imp.head(5).index))

if __name__ == "__main__":
    main()
