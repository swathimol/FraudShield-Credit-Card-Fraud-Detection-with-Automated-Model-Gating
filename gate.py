import argparse, json, shutil, sys
from pathlib import Path

def check(new, old, min_pr_auc, min_recall):
    reasons = []
    if new["pr_auc"] < min_pr_auc:
        reasons.append(f"PR-AUC {new['pr_auc']:.3f} below {min_pr_auc}")
    if new["recall"] < min_recall:
        reasons.append(f"recall {new['recall']:.3f} below {min_recall}")
    if old and new["pr_auc"] < old["pr_auc"] - 0.01:
        reasons.append("worse than production model")
    return reasons

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--min-pr-auc", type=float, default=0.75)
    a.add_argument("--min-recall", type=float, default=0.75)
    args = a.parse_args()
    cand, prod = Path("models/candidate"), Path("models/production")
    new = json.loads((cand / "metrics.json").read_text())
    f = prod / "metrics.json"
    old = json.loads(f.read_text()) if f.exists() else None
    reasons = check(new, old, args.min_pr_auc, args.min_recall)
    if reasons:
        print("REJECTED:", "; ".join(reasons))
        sys.exit(1)
    shutil.copytree(cand, prod, dirs_exist_ok=True)
    print("PROMOTED to models/production")

if __name__ == "__main__":
    main()
