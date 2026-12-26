import argparse
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

def make_sample(n=5000, seed=42):
    """Synthetic data for tests only. Never report its scores on a CV."""
    X, y = make_classification(n_samples=n, n_features=29, n_informative=10,
                               weights=[0.97], class_sep=1.5, random_state=seed)
    df = pd.DataFrame(X, columns=FEATURES)
    df["Amount"] = np.abs(df["Amount"]) * 50
    df["Class"] = y
    return df

def download():
    """Real ULB credit card fraud data from OpenML."""
    df = fetch_openml(data_id=1597, as_frame=True).frame
    df["Class"] = df["Class"].astype(int)
    return df

def validate(df):
    missing = set(FEATURES + ["Class"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[FEATURES + ["Class"]].isna().any().any():
        raise ValueError("Data has missing values")
    if set(df["Class"].unique()) != {0, 1}:
        raise ValueError("Class must contain both 0 and 1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative amounts found")
    return df

def load_splits(path):
    df = validate(pd.read_csv(path)).drop_duplicates()
    train, rest = train_test_split(df, test_size=0.4, stratify=df["Class"], random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["Class"], random_state=42)
    return [(d[FEATURES], d["Class"]) for d in (train, val, test)]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", action="store_true")
    a = p.parse_args()
    out = "data/sample.csv" if a.sample else "data/creditcard.csv"
    (make_sample() if a.sample else download()).to_csv(out, index=False)
    print("Saved", out)
