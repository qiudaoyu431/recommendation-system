import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import Recommender, ndcg_at_k, recall_at_k


@pytest.fixture(scope="module")
def rec():
    return Recommender(n_users=120, n_items=160)


def test_metrics_known_values():
    assert recall_at_k([1, 2, 3], {2, 4}, k=3) == 0.5
    assert recall_at_k([1, 2], set(), k=2) == 0.0
    assert ndcg_at_k([2, 4], {2, 4}, k=2) == 1.0
    assert 0 < ndcg_at_k([1, 2], {2}, k=2) < 1.0


def test_cf_and_svd_scores(rec):
    for algo in ("usercf", "itemcf", "svd", "content", "hot"):
        items = rec.recommend(0, 10, algo)
        assert len(items) == 10
        assert all(it["item_id"] not in rec.seen[0] for it in items)
        assert all(it["reason"] for it in items)
    # SVD 预测评分应在合理区间
    assert rec.svd_pred.min() > 0 and rec.svd_pred.max() < 7


def test_ranked_beats_hot_on_recall(rec):
    result = rec.evaluate(k=10)
    algos = result["algorithms"]
    assert algos["ranked"]["recall"] > algos["hot"]["recall"]
    assert algos["hybrid"]["recall"] >= algos["hot"]["recall"]
    assert result["ranker_auc"] > 0.6


def test_cold_start(rec):
    items = rec.cold_start(["手机数码"], 8)
    assert len(items) == 8
    assert all(it["category"] == "手机数码" for it in items)
    hot = rec.cold_start([], 8)
    assert len(hot) == 8


def test_similar_items(rec):
    sims = rec.similar_items(0, 5)
    assert len(sims) == 5
    assert all(s["item_id"] != 0 for s in sims)


def test_feedback_updates_preference(rec):
    rec.add_feedback(1, 5, 1)
    before = rec._category_preference(1).get(rec.items.category[5], 0)
    rec.add_feedback(1, 5, 5)
    after = rec._category_preference(1).get(rec.items.category[5], 0)
    assert after > before
    assert 5 not in [it["item_id"] for it in rec.recommend(1, 20, "ranked")]


def test_api_flow():
    from app.main import app
    client = TestClient(app)
    assert client.get("/api/stats").status_code == 200
    r = client.get("/api/recommend/0?n=5&algo=ranked")
    assert r.status_code == 200 and len(r.json()["items"]) == 5
    assert client.get("/api/recommend/9999").status_code == 404
    assert client.get("/api/recommend/0?algo=bad").status_code == 400
    r = client.post("/api/coldstart", json={"categories": ["图书文娱"], "n": 5})
    assert all(it["category"] == "图书文娱" for it in r.json()["items"])
    r = client.post("/api/feedback", json={"user_id": 0, "item_id": 3, "rating": 5})
    assert r.json()["ok"] is True
    assert client.post("/api/feedback", json={"user_id": 0, "item_id": 3, "rating": 9}).status_code == 400
    assert client.get("/api/items/0/similar").status_code == 200
