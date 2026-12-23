from fastapi.testclient import TestClient

from src.api import create_app

FAST = dict(delivery_days=4, days_vs_estimate=-12, total_price=80, total_freight=12,
            num_items=1, payment_installments=1, product_category="auto")
SLOW = dict(FAST, delivery_days=40, days_vs_estimate=20)


def test_health_and_model_info(trained_artifacts):
    with TestClient(create_app(trained_artifacts)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert "threshold" in client.get("/model-info").json()


def test_predict_returns_probability(trained_artifacts):
    with TestClient(create_app(trained_artifacts)) as client:
        body = client.post("/predict", json=FAST).json()
        assert 0 <= body["bad_review_probability"] <= 1
        assert isinstance(body["flagged"], bool)


def test_slow_delivery_is_riskier_than_fast(trained_artifacts):
    with TestClient(create_app(trained_artifacts)) as client:
        fast = client.post("/predict", json=FAST).json()["bad_review_probability"]
        slow = client.post("/predict", json=SLOW).json()["bad_review_probability"]
        assert slow > fast


def test_unknown_category_does_not_crash(trained_artifacts):
    with TestClient(create_app(trained_artifacts)) as client:
        r = client.post("/predict", json=dict(FAST, product_category="never_seen_before"))
        assert r.status_code == 200


def test_invalid_input_is_rejected(trained_artifacts):
    with TestClient(create_app(trained_artifacts)) as client:
        assert client.post("/predict", json=dict(FAST, total_price=-5)).status_code == 422
        assert client.post("/predict", json={"delivery_days": 3}).status_code == 422
