import pytest
from fastapi.testclient import TestClient
from app import app
from gate import check
from src.data import make_sample, validate

def test_validation_rejects_negative_amount():
    df = make_sample(200)
    df.loc[0, "Amount"] = -1
    with pytest.raises(ValueError):
        validate(df)

def test_gate_rejects_weak_model():
    assert check({"pr_auc": 0.1, "recall": 0.0}, None, 0.75, 0.75)

def test_gate_accepts_good_model():
    assert not check({"pr_auc": 0.85, "recall": 0.82}, None, 0.75, 0.75)

def test_api_health_and_bad_input():
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.post("/predict", json={"V": [1], "Amount": 5}).status_code == 422
