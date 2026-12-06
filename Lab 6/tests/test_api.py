# tests/test_api.py -- automated suite for the Lab 6 Titanic API.
# Runs WITHOUT a server process: FastAPI's TestClient calls the app
# in-process. Run from the Lab 6 folder:  pytest tests/test_api.py -v

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    # TestClient must be used as a context manager so the app's lifespan
    # (which loads the model + encoders once) actually runs.
    with TestClient(app) as c:
        yield c

VALID_FEMALE_FIRST = {
    "PClass": "First",
    "Gender": "Female",
    "Sibling": "Zero",
    "Embarked": "Cherbourg",
}
VALID_MALE_THIRD = {
    "PClass": "Third",
    "Gender": "Male",
    "Sibling": "Zero",
    "Embarked": "Southampton",
}


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["encoders_loaded"] == 4


def test_metadata_shape(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"PClass", "Gender", "Sibling", "Embarked"}
    assert body["PClass"] == ["First", "Second", "Third"]
    assert body["Gender"] == ["Female", "Male"]
    assert set(body["Sibling"]) == {"Zero", "One", "Two", "Three"}
    assert set(body["Embarked"]) == {"Southampton", "Cherbourg", "Queenstown"}


def test_predict_valid_first_class_female_survives(client):
    r = client.post("/predict", json=VALID_FEMALE_FIRST)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_label"] == 1
    assert body["prediction"] == "SURVIVED"


def test_predict_valid_third_class_male_does_not_survive(client):
    r = client.post("/predict", json=VALID_MALE_THIRD)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_label"] == 0
    assert body["prediction"] == "NOT SURVIVED"


def test_predict_response_shape(client):
    r = client.post("/predict", json=VALID_FEMALE_FIRST)
    body = r.json()
    assert set(body) == {
        "predicted_label",
        "prediction",
        "confidence",
        "encoded_features",
    }
    assert isinstance(body["predicted_label"], int)
    # SVC was trained with probability=False: no real confidence exists,
    # so the API reports None instead of inventing a constant.
    assert body["confidence"] is None
    assert body["encoded_features"] == {
        "PClass": 0,
        "Gender": 0,
        "Sibling": 3,
        "Embarked": 0,
    }


def test_predict_unknown_category_returns_400(client):
    bad = {**VALID_FEMALE_FIRST, "PClass": "Fourth"}  # no fourth class
    r = client.post("/predict", json=bad)
    assert r.status_code == 400
    assert "allowed_values" in r.json()["detail"]


def test_predict_missing_field_returns_422(client):
    missing = {
        "PClass": "First",
        "Gender": "Male",
        # "Sibling" omitted on purpose
        "Embarked": "Southampton",
    }
    r = client.post("/predict", json=missing)
    assert r.status_code == 422


def test_predict_wrong_type_returns_422(client):
    wrong_type = {
        "PClass": 1,  # int, not a string
        "Gender": "Male",
        "Sibling": "Zero",
        "Embarked": "Southampton",
    }
    r = client.post("/predict", json=wrong_type)
    assert r.status_code == 422


def test_predict_empty_body_returns_422(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_version_endpoint(client):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "svc-1.0.0"
    assert body["feature_order"] == ["PClass", "Gender", "Sibling", "Embarked"]
    assert set(body["artifact_checksums"]) == {
        "model",
        "PClass",
        "Gender",
        "Sibling",
        "Embarked",
    }
    assert all(len(v) == 16 for v in body["artifact_checksums"].values())


def test_metrics_counts_predictions(client):
    before = client.get("/metrics").json()["predict_total"]
    client.post("/predict", json=VALID_FEMALE_FIRST)
    after = client.get("/metrics").json()
    assert after["predict_total"] == before + 1
    assert after["predict_latency_ms"]["count"] >= 1
    assert after["predict_latency_ms"]["mean"] is not None
