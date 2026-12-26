import numpy as np

def add_features(X):
    X = X.copy()
    X["log_amount"] = np.log1p(X["Amount"])
    return X
