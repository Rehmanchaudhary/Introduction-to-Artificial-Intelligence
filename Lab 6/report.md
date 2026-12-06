# Lab 6 — Report: Deploying the Titanic Survival Predictor as a FastAPI Service

**Course:** Introduction to Artificial Intelligence (AI–101L) · **Instructor:** Dr. Muhammad Awais
**Student:** Abdul Rehman · **Roll No.** 70177702 · **Section A**
**Date:** 2026-12-06 · **Model version:** `svc-1.0.0`

## 1. Artefact saving strategy

Lab 5's training script saved **five separate pickles** next to the service code:
`svc_trained_model.pkl` (the classifier) plus one fitted `LabelEncoder` per
categorical feature (`pclass`, `gender`, `sibling`, `embarked`). A sixth file,
`survived_encoder.pkl` (`No`/`Yes`), was also saved by Lab 5; it encodes the
*target* and is not needed to serve predictions, so `main.py` does not load it.

The API loads all five serving artefacts **once at start-up** (FastAPI lifespan
handler) and reuses them for every request. Paths are relative to `main.py`
itself (`Path(__file__).parent`), so the service runs from any working
directory. Two things keep the artefacts and the service from drifting apart:

- `GET /metadata` serves the allowed categories **from the fitted encoders**,
  so a front end never hard-codes the dropdown lists.
- `GET /version` serves the model version and the SHA-256 checksum of every
  artefact, so any request can be traced to the exact files that served it.

**Version pinning.** The pickles were created under **scikit-learn 1.6.1**, so
`requirements.txt` pins `scikit-learn==1.6.1` exactly. Loading them under a
different minor version raises a version-mismatch warning and can break across
major versions — the artefacts were therefore loaded as-is, **not retrained**.
With the pinned version they load with no warning at all.

## 2. The model and its encoders (as inspected, not assumed)

| Item | Finding |
|---|---|
| Model | `SVC`, RBF kernel, `C=1.0`, `probability=False`, 67 support vectors (33/34 per class) |
| Features | 4, in order `PClass, Gender, Sibling, Embarked` (`feature_names_in_`) |
| `PClass` | `First=0, Second=1, Third=2` |
| `Gender` | `Female=0, Male=1` |
| `Sibling` | `One=0, Three=1, Two=2, Zero=3` — **alphabetical, not ordinal** |
| `Embarked` | `Cherbourg=0, Queenstown=1, Southampton=2` |
| `Survived` (target) | `No=0, Yes=1` (not loaded at serve time) |

Two quirks only showed up once the artefacts were actually served. First, the
sibling encoding is alphabetical (`Zero` is code 3, not 0), which is invisible
in a notebook and only obvious once the API echoes `encoded_features`. Second,
the SVC was fitted on a **named DataFrame**, so predicting from a bare NumPy
array makes scikit-learn warn (`X does not have valid feature names`) on every
call; `main.py` therefore predicts through a one-row DataFrame with the same
column names and order.

**No confidence score.** The SVC was trained with `probability=False`, so it
has no `predict_proba`. The API reports `"confidence": null` instead of
inventing a constant (a fixed 0.85 would be worse than no number at all).

## 3. The `/predict` contract

`POST /predict` takes four strings and returns the label, its human-readable
form, the (null) confidence, and the integer codes the encoders produced:

```json
// Request
{"PClass": "First", "Gender": "Female", "Sibling": "Zero", "Embarked": "Cherbourg"}
// Response (200)
{"predicted_label": 1, "prediction": "SURVIVED", "confidence": null,
 "encoded_features": {"PClass": 0, "Gender": 0, "Sibling": 3, "Embarked": 0}}
```

Two different failures, two different codes — the point of Task 6.6:

| Case | Status | Why |
|---|---|---|
| Valid request | 200 | Encoded, predicted, returned |
| Unknown category (`"PClass": "Fourth"`) | 400 | Well-formed body; `LabelEncoder.transform` raises `ValueError` in the handler. The 400 body includes the error and the full `allowed_values` |
| Missing field | 422 | Pydantic rejects the body before the handler runs |
| Wrong type (`"PClass": 1`) | 422 | Same — the schema uses `StrictStr`, which does not coerce `1` to `"1"` |

Why `StrictStr` and not `Literal[...]`? A `Literal` schema would reject an
unknown category with 422 as well, making the 400 path unreachable and the
two-failure contract undemonstrable. So the schema validates **shape** only
(presence + string type) and the encoder owns the **vocabulary**. Other
endpoints: `GET /health` (readiness), `GET /metadata` (vocabularies),
`GET /metrics` (request counts + `/predict` latency), `GET /version`
(checksums), `GET /docs` (Swagger UI).

## 4. Example requests (from the executed notebook)

| PClass | Gender | Sibling | Embarked | Status | Prediction |
|---|---|---|---|---|---|
| First | Female | Zero | Cherbourg | 200 | SURVIVED (1) |
| First | Male | Zero | Southampton | 200 | SURVIVED (1) |
| Third | Male | Zero | Southampton | 200 | NOT SURVIVED (0) |
| Third | Female | Two | Queenstown | 200 | SURVIVED (1) |
| Second | Female | One | Southampton | 200 | SURVIVED (1) |

The pattern matches the Titanic data: first-class women survive, third-class
men do not.

## 5. Tests and latency

- **pytest: 11/11 pass** (`tests/test_api.py`, run with no server process —
  FastAPI's `TestClient` calls the app in-process). Covers `/health`,
  `/metadata` shape, two valid predictions, response shape, 400, two 422
  cases, empty body, `/version`, and `/metrics` counting.
- **Notebook: 40 cells, 25 code cells, 0 errors** (executed 2026-12-06 in a
  Python 3.12 venv; the pytest suite is also run from inside the notebook).
- **Latency** (executed notebook, TestClient, 20 requests): artefact load
  2.19 ms once at start-up; per-request mean 24.97 ms, p95 69.29 ms. A
  real-HTTP smoke test (`uvicorn` + `curl`) measured ~4.1 ms mean
  (p95 8.6 ms, 3 requests). Absolute numbers vary between runs on this
  shared VM; the TestClient figures include in-process bridging overhead and
  are an upper bound. The one-off load cost is small here because the
  artefacts total ~6 KB — loading once still matters for consistency (and
  would dominate for a real model), not for raw milliseconds.
- **Live server smoke test:** `uvicorn main:app` served `/health` (200),
  `/predict` (200), a 400, a 422, `/metadata`, `/metrics`, and `/docs` (200).

## 6. What was fixed relative to the original notebook

- `main.py` did not exist (Task 6.3's cell tried to read it); it is now the
  deliverable, written for **this** repo's artefacts and feature order.
- The manual's `Literal[...]` schemas made the 400 path unreachable; the
  schema now uses `StrictStr` (see §3).
- Task 6.4's background-server + `requests` section is replaced by
  `TestClient`, so the notebook and the test suite run with no server
  process. (One gotcha: `TestClient` only runs the lifespan loader as a
  context manager — the tests use a fixture for that; the notebook calls
  `load_artifacts()` directly first.)
- `/metadata` is a real endpoint in `main.py` now, not monkey-patched onto
  the running app.
- The reference cell wrote `app/main_reference.py` without creating `app/`;
  fixed with `makedirs`.
- Repo files carried a `[1]` download suffix
  (`svc_trained_model[1].pkl`, …); normalised to the canonical names the
  notebook and `main.py` expect.

## 7. How to run

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000   # docs at http://localhost:8000/docs
pytest tests/test_api.py -v                    # 11 tests, no server needed
```

Docker (not built in this VM — no Docker daemon here):
`docker build -t titanic-fastapi:latest . && docker run -p 8000:8000 titanic-fastapi:latest`

Artefact checksums (SHA-256, first 16 chars): model `d2e8866a7b4631c2`,
PClass `e106f26e1a744531`, Gender `aabf134dfff1ca25`, Sibling
`84f34435511446e3`, Embarked `fb5b4c82a35e2eec`.
