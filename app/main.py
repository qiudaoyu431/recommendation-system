"""FastAPI 服务：推荐 TopN（带理由）/ 相似商品 / 冷启动 / 实时反馈 / 离线评估。"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .data_gen import CATEGORIES
from .engine import Recommender

app = FastAPI(title="个性化商品推荐系统")
rec = Recommender()
STATIC = Path(__file__).resolve().parent.parent / "static"
_eval_cache = None


class FeedbackIn(BaseModel):
    user_id: int
    item_id: int
    rating: int


class ColdStartIn(BaseModel):
    categories: list[str] = []
    n: int = 10


@app.get("/api/stats")
def stats():
    return dict(users=rec.n_users, items=rec.n_items, ratings=int(len(rec.ratings)),
                train=int(len(rec.train)), test=int(len(rec.test)),
                density=round(len(rec.ratings) / (rec.n_users * rec.n_items), 4),
                categories=CATEGORIES)


@app.get("/api/users")
def users(limit: int = 30):
    out = []
    for r in rec.users.head(limit).itertuples():
        out.append(dict(user_id=int(r.user_id), name=r.name,
                        fav_categories=list(r.fav_categories),
                        rated_count=int(len(rec.seen[r.user_id]))))
    return out


@app.get("/api/recommend/{user_id}")
def recommend(user_id: int, n: int = 10, algo: str = "ranked"):
    if not 0 <= user_id < rec.n_users:
        raise HTTPException(404, "用户不存在")
    if algo not in ("ranked", "hybrid", "usercf", "itemcf", "svd", "content", "hot"):
        raise HTTPException(400, "未知算法")
    return dict(user_id=user_id, algo=algo, items=rec.recommend(user_id, n, algo))


@app.get("/api/items/{item_id}/similar")
def similar(item_id: int, n: int = 8):
    if not 0 <= item_id < rec.n_items:
        raise HTTPException(404, "商品不存在")
    return dict(item_id=item_id, items=rec.similar_items(item_id, n))


@app.post("/api/coldstart")
def coldstart(body: ColdStartIn):
    bad = [c for c in body.categories if c not in CATEGORIES]
    if bad:
        raise HTTPException(400, f"未知类目: {bad}")
    return dict(items=rec.cold_start(body.categories, body.n))


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    if not (0 <= body.user_id < rec.n_users and 0 <= body.item_id < rec.n_items):
        raise HTTPException(404, "用户或商品不存在")
    if not 1 <= body.rating <= 5:
        raise HTTPException(400, "评分须为 1-5")
    rec.add_feedback(body.user_id, body.item_id, body.rating)
    return dict(ok=True, items=rec.recommend(body.user_id, 10, "ranked"))


@app.get("/api/evaluate")
def evaluate(k: int = 10):
    global _eval_cache
    if _eval_cache is None or _eval_cache["k"] != k:
        _eval_cache = rec.evaluate(k)
    return _eval_cache


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
