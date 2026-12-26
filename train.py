import argparse, json
from pathlib import Path
import joblib, mlflow
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier
from src.data import load_splits
from src.features import add_features
from src.metrics import best_threshold, evaluate_scores

def candidates(ratio):
    return {
        "logistic": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                     {"model__C": [0.01, 0.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                          {"model__n_estimators": [100, 200], "model__max_depth": [6, 10, None]}),
        "xgboost": (XGBClassifier(eval_metric="aucpr", random_state=42),
                    {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 7],
                     "model__learning_rate": [0.03, 0.1], "model__scale_pos_weight": [1, ratio]}),
        "lightgbm": (LGBMClassifier(random_state=42, verbose=-1),
                     {"model__n_estimators": [100, 300], "model__num_leaves": [15, 31],
                      "model__learning_rate": [0.01, 0.05], "model__min_child_samples": [20, 100]}),
    }

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/creditcard.csv")
    a.add_argument("--iter", type=int, default=5)
    a.add_argument("--weak", action="store_true", help="degraded model to test the gate")
    args = a.parse_args()
    (Xtr, ytr), (Xv, yv), _ = load_splits(args.data)
    ratio = float((ytr == 0).sum() / (ytr == 1).sum())
    models = ({"dummy": (DummyClassifier(strategy="prior"), {})} if args.weak
              else candidates(ratio))
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("fraud-detection")
    best = None
    for name, (model, grid) in models.items():
        pipe = Pipeline([("features", FunctionTransformer(add_features)),
                         ("scale", StandardScaler()), ("model", model)])
        with mlflow.start_run(run_name=name):
            if grid:
                s = RandomizedSearchCV(pipe, grid, n_iter=args.iter, scoring="average_precision",
                                       cv=StratifiedKFold(3, shuffle=True, random_state=42),
                                       random_state=42, n_jobs=-1)
                s.fit(Xtr, ytr)
                pipe, params = s.best_estimator_, s.best_params_
            else:
                pipe.fit(Xtr, ytr)
                params = {}
            p = pipe.predict_proba(Xv)[:, 1]
            t = best_threshold(yv, p)
            m = evaluate_scores(yv, p, t)
            mlflow.log_params(params)
            mlflow.log_metrics(m)
        print(f"{name}: PR-AUC={m['pr_auc']:.3f} recall={m['recall']:.3f}")
        if best is None or m["pr_auc"] > best[0]:
            best = (m["pr_auc"], name, pipe, t)
    out = Path("models/candidate")
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best[2], out / "model.joblib")
    (out / "meta.json").write_text(json.dumps({"model": best[1], "threshold": best[3]}))
    print("Best:", best[1])

if __name__ == "__main__":
    main()
