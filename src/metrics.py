import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

FN_COST, FP_COST = 100, 5  # assumed costs: missed fraud vs false alarm

def evaluate_scores(y, p, threshold):
    y, pred = np.asarray(y), (p >= threshold).astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "cost": fn * FN_COST + fp * FP_COST}

def best_threshold(y, p):
    grid = np.linspace(0.01, 0.99, 99)
    return float(min(grid, key=lambda t: evaluate_scores(y, p, t)["cost"]))
