from fastapi.testclient import TestClient

from backend import app
from ml_engine import FEATURE_COLS, build_pipeline, generate_leads_dataset, learn_from_lead, score_lead

client = TestClient(app)


def test_dataset_generation_is_self_contained():
    df = generate_leads_dataset(n_samples=800, seed=42)
    assert len(df) == 800
    for col in FEATURE_COLS + ["converted", "deal_value"]:
        assert col in df.columns


def test_ml_engine_score_and_learn():
    state = build_pipeline()
    lead = {
        "company_size": 120,
        "website_visits": 11,
        "email_opens": 6,
        "response_hours": 12.0,
        "industry_fit": 4,
        "scope_complexity": 3,
    }
    result = score_lead(state, lead, logistic_weight=0.5)
    assert 0.0 <= result["blended_score"] <= 100.0
    assert len(result["nearest_leads"]) == 7
    assert result["tier"].startswith("Tier ")

    new_state = learn_from_lead(state, {**lead, "converted": 1, "deal_value": 45000.0})
    assert len(new_state["df"]) == 801


def test_api_endpoints():
    health = client.get("/")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    predict = client.post(
        "/predict",
        json={
            "company_size": 150,
            "website_visits": 14,
            "email_opens": 7,
            "response_hours": 8.0,
            "industry_fit": 5,
            "scope_complexity": 3,
            "logistic_weight": 0.5,
        },
    )
    assert predict.status_code == 200
    body = predict.json()
    assert "blended_score" in body
    assert "extra_predictions" in body

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["dataset_summary"]["rows"] == 800

    dataset = client.get("/dataset?limit=10&offset=0")
    assert dataset.status_code == 200
    assert len(dataset.json()["rows"]) == 10

    csv_resp = client.get("/dataset/csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]


def test_api_learn_and_reset():
    learn = client.post(
        "/learn",
        json={
            "company_size": 200,
            "website_visits": 16,
            "email_opens": 8,
            "response_hours": 4.0,
            "industry_fit": 5,
            "scope_complexity": 4,
            "converted": 1,
            "deal_value": 60000.0,
        },
    )
    assert learn.status_code == 200
    assert learn.json()["total_rows"] == 801

    reset = client.post("/reset")
    assert reset.status_code == 200
    assert reset.json()["total_rows"] == 800