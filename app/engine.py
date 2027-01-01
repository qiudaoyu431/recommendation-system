"""推荐引擎：多路召回（UserCF / ItemCF / SVD矩阵分解 / 内容TF-IDF / 热门兜底）
+ GBDT排序 + 冷启动 + 离线评估（Recall@K / NDCG@K / 覆盖率）。"""
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data_gen import CATEGORIES, generate

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.db"


def recall_at_k(recommended, relevant, k=10):
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & set(relevant)) / len(relevant)


def ndcg_at_k(recommended, relevant, k=10):
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 2) for i, it in enumerate(recommended[:k]) if it in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / ideal if ideal else 0.0


def _cosine_sim(mat):
    """行向量余弦相似度，mat: (n, d)"""
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    m = mat / norm
    return m @ m.T


class Recommender:
    def __init__(self, n_users=400, n_items=600, seed=42):
        self.users, self.items, self.ratings = generate(n_users, n_items, seed)
        self.n_users, self.n_items = n_users, n_items
        self.feedback = {}  # uid -> {item_id: rating} 实时反馈
        self._split()
        self._build()
        self._init_db()

    # ---------- 数据划分：每用户留出 20% 评分作测试集 ----------
    def _split(self):
        rng = np.random.default_rng(7)
        train_idx, ranker_idx, test_idx = [], [], []
        for _, grp in self.ratings.groupby("user_id"):
            idx = grp.index.values.copy()
            rng.shuffle(idx)
            cut = max(1, int(len(idx) * 0.2))
            test_idx.extend(idx[:cut]); ranker_idx.extend(idx[cut:cut * 2])
            train_idx.extend(idx[cut * 2:])
        # 召回模型只用 train 构建；ranker_data 对召回模型是未见数据，
        # 用它训练排序模型可避免"正样本已在训练集里"的特征泄漏
        self.train = self.ratings.loc[train_idx].reset_index(drop=True)
        self.ranker_data = self.ratings.loc[ranker_idx].reset_index(drop=True)
        self.test = self.ratings.loc[test_idx].reset_index(drop=True)

    def _matrix(self, df):
        mat = np.zeros((self.n_users, self.n_items))
        mat[df.user_id.values, df.item_id.values] = df.rating.values
        return mat

    def _build(self):
        self.R = self._matrix(self.train)                 # 训练评分矩阵
        self.seen = [set(np.where(self.R[u] > 0)[0]) for u in range(self.n_users)]
        self.user_mean = np.array([self.R[u][self.R[u] > 0].mean() if (self.R[u] > 0).any()
                                   else 3.0 for u in range(self.n_users)])
        self.item_count = (self.R > 0).sum(axis=0).astype(float)
        self.item_mean = np.array([self.R[:, i][self.R[:, i] > 0].mean() if (self.R[:, i] > 0).any()
                                   else 3.0 for i in range(self.n_items)])
        # UserCF / ItemCF：均值中心化后余弦相似度
        centered = np.where(self.R > 0, self.R - self.user_mean[:, None], 0.0)
        self.user_sim = _cosine_sim(centered)
        np.fill_diagonal(self.user_sim, 0)
        self.item_sim = _cosine_sim(centered.T)
        np.fill_diagonal(self.item_sim, 0)
        # SVD 矩阵分解（隐因子）
        k = min(32, min(self.R.shape) - 1)
        svd = TruncatedSVD(n_components=k, random_state=0)
        self.user_factors = svd.fit_transform(centered)
        self.item_factors = svd.components_.T
        self.svd_pred = self.user_mean[:, None] + self.user_factors @ self.item_factors.T
        # 内容召回：类目+标签 TF-IDF，用户画像=评分加权
        docs = [f"{r.category} {' '.join(r.tags)}" for r in self.items.itertuples()]
        self.tfidf = TfidfVectorizer(token_pattern=r"[^\s]+")
        self.item_tfidf = self.tfidf.fit_transform(docs).toarray()
        weights = np.where(self.R > 0, self.R - 3.0, 0.0)
        self.user_profile = weights @ self.item_tfidf
        # 热门兜底：热度×口碑（贝叶斯平均防小样本）
        prior, m = self.train.rating.mean(), 10
        self.hot_score = (self.item_count * self.item_mean + m * prior) / (self.item_count + m) \
            * np.log1p(self.item_count)
        self._train_ranker()

    # ---------- 各路召回打分（返回全量商品分数向量） ----------
    def score_usercf(self, uid):
        sim = self.user_sim[uid]
        top = np.argsort(-sim)[:30]
        w = sim[top]
        centered = np.where(self.R[top] > 0, self.R[top] - self.user_mean[top][:, None], 0.0)
        denom = np.abs(w) @ (self.R[top] > 0)
        denom[denom == 0] = 1.0
        return self.user_mean[uid] + (w @ centered) / denom

    def score_itemcf(self, uid):
        rated = np.where(self.R[uid] > 0)[0]
        sim = self.item_sim[:, rated]                       # (items, rated)
        w = self.R[uid, rated] - self.user_mean[uid]
        denom = np.abs(sim).sum(axis=1); denom[denom == 0] = 1.0
        return self.user_mean[uid] + sim @ w / denom

    def score_svd(self, uid):
        return self.svd_pred[uid].copy()

    def score_content(self, uid):
        prof = self.user_profile[uid]
        # 叠加实时反馈修正画像
        for iid, rating in self.feedback.get(uid, {}).items():
            prof = prof + (rating - 3.0) * self.item_tfidf[iid]
        norm = np.linalg.norm(prof)
        if norm == 0:
            return np.zeros(self.n_items)
        item_norm = np.linalg.norm(self.item_tfidf, axis=1); item_norm[item_norm == 0] = 1
        return self.item_tfidf @ prof / (item_norm * norm)

    def score_hot(self, uid=None):
        return self.hot_score.copy()

    SCORERS = {"usercf": score_usercf, "itemcf": score_itemcf, "svd": score_svd,
               "content": score_content, "hot": score_hot}

    @staticmethod
    def _norm01(x):
        lo, hi = np.nanmin(x), np.nanmax(x)
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x, dtype=float)

    def score_hybrid(self, uid):
        """多路召回融合：各路归一化后加权（权重由离线评估调出，见评测报告）。"""
        return (0.30 * self._norm01(self.score_itemcf(uid))
                + 0.25 * self._norm01(self.score_svd(uid))
                + 0.20 * self._norm01(self.score_usercf(uid))
                + 0.20 * self._norm01(self.score_content(uid))
                + 0.05 * self._norm01(self.score_hot(uid)))

    # ---------- 排序模型：GBDT / 逻辑回归 ----------
    def _features(self, uid, item_ids):
        cat_pref = self._category_preference(uid)
        price_center = self.users.price_center[uid]
        rows = []
        cf = self._norm01(self.score_itemcf(uid)); svd = self._norm01(self.score_svd(uid))
        content = self._norm01(self.score_content(uid))
        for iid in item_ids:
            item = self.items.iloc[iid]
            rows.append([
                len(self.seen[uid]) / 50.0,                       # 用户活跃度
                math.log1p(self.item_count[iid]) / 5.0,           # 商品热度
                cat_pref.get(item.category, 0.0),                 # 类目偏好
                -abs(math.log(item.price) - math.log(price_center)),  # 价格带匹配
                self.item_mean[iid],                              # 商品口碑
                cf[iid], svd[iid], content[iid],                  # 各路召回分
            ])
        return np.array(rows)

    FEATURE_NAMES = ["用户活跃度", "商品热度", "类目偏好", "价格带匹配", "商品口碑",
                     "ItemCF分", "SVD分", "内容分"]

    def _category_preference(self, uid):
        """用户各类别平均评分相对自身均值的偏移。"""
        pref = {}
        rated = self.train[self.train.user_id == uid].merge(self.items[["item_id", "category"]], on="item_id")
        for cat, grp in rated.groupby("category"):
            pref[cat] = float(grp.rating.mean() - self.user_mean[uid])
        for iid, rating in self.feedback.get(uid, {}).items():
            cat = self.items.category[iid]
            pref[cat] = pref.get(cat, 0.0) + (rating - 3.0) * 0.3
        return pref

    def _train_ranker(self):
        rng = np.random.default_rng(3)
        X, y = [], []
        # 正样本：训练集高评分；负样本：随机未交互商品
        pos = self.ranker_data[self.ranker_data.rating >= 4]
        for uid, grp in pos.groupby("user_id"):
            items = list(grp.item_id.values)
            neg = [i for i in rng.choice(self.n_items, size=len(items) * 2, replace=False)
                   if i not in self.seen[uid]][:len(items)]
            X.append(self._features(uid, items + neg))
            y.extend([1] * len(items) + [0] * len(neg))
        X, y = np.vstack(X), np.array(y)
        idx = rng.permutation(len(y)); cut = int(len(y) * 0.85)
        tr, te = idx[:cut], idx[cut:]
        self.ranker = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                     max_depth=4, random_state=0)
        self.ranker.fit(X[tr], y[tr])
        self.ranker_auc = float(roc_auc_score(y[te], self.ranker.predict_proba(X[te])[:, 1]))
        scaler = StandardScaler().fit(X[tr])
        lr = LogisticRegression(max_iter=500).fit(scaler.transform(X[tr]), y[tr])
        self.lr_auc = float(roc_auc_score(y[te], lr.predict_proba(scaler.transform(X[te]))[:, 1]))

    def score_ranked(self, uid, candidate_n=80):
        """召回 Top80 → GBDT 排序打分（其余商品给 -inf）。"""
        hybrid = self.score_hybrid(uid)
        cand = np.argsort(-hybrid)[:candidate_n]
        scores = np.full(self.n_items, -1e9)
        scores[cand] = self.ranker.predict_proba(self._features(uid, list(cand)))[:, 1]
        return scores

    # ---------- 推荐接口 ----------
    def _exclude_seen(self, uid, scores):
        s = scores.astype(float).copy()
        s[list(self.seen[uid])] = -1e9
        s[list(self.feedback.get(uid, {}).keys())] = -1e9
        return s

    def recommend(self, uid, n=10, algo="ranked"):
        if algo == "ranked":
            scores = self.score_ranked(uid)
        elif algo == "hybrid":
            scores = self.score_hybrid(uid)
        else:
            scores = self.SCORERS[algo](self, uid)
        scores = self._exclude_seen(uid, scores)
        top = np.argsort(-scores)[:n]
        return [self._item_payload(uid, int(i), float(scores[i])) for i in top]

    def _item_payload(self, uid, iid, score):
        item = self.items.iloc[iid]
        return dict(item_id=iid, name=item["name"], category=item.category,
                    tags=list(item.tags), price=float(item.price),
                    avg_rating=round(float(self.item_mean[iid]), 2),
                    score=round(score, 4), reason=self._reason(uid, iid))

    def _reason(self, uid, iid):
        item = self.items.iloc[iid]
        cat_pref = self._category_preference(uid).get(item.category, 0)
        rated = np.where(self.R[uid] >= 4)[0]
        if len(rated):
            sims = self.item_sim[iid, rated]
            best = rated[int(np.argmax(sims))]
            if sims.max() > 0.25:
                return f"与你高评分的《{self.items.name[best]}》相似"
        if cat_pref > 0.25:
            return f"你偏好{item.category}类目"
        if self.item_count[iid] >= np.percentile(self.item_count, 85):
            return "近期热门高口碑商品"
        return f"匹配你的{item.tags[0]}兴趣标签"

    def similar_items(self, iid, n=8):
        # 内容相似 + ItemCF 相似融合（新商品无行为数据时纯内容兜底）
        content_sim = _cosine_sim(self.item_tfidf)[iid]
        cf_sim = self.item_sim[iid]
        has_cf = self.item_count[iid] > 0
        sim = 0.6 * cf_sim + 0.4 * content_sim if has_cf else content_sim
        sim = sim.copy(); sim[iid] = -1e9
        top = np.argsort(-sim)[:n]
        return [dict(item_id=int(i), name=self.items.name[i], category=self.items.category[i],
                     price=float(self.items.price[i]), similarity=round(float(sim[i]), 4))
                for i in top]

    def cold_start(self, categories, n=10):
        """新用户冷启动：入驻选类目 → 类目内热门高口碑；不选 → 全站热门。"""
        scores = self.hot_score.copy()
        if categories:
            mask = self.items.category.isin(categories).values
            scores = np.where(mask, scores + 100, scores)  # 优先所选类目
        top = np.argsort(-scores)[:n]
        return [dict(item_id=int(i), name=self.items.name[i], category=self.items.category[i],
                     tags=list(self.items.tags[i]), price=float(self.items.price[i]),
                     avg_rating=round(float(self.item_mean[i]), 2),
                     reason="新用户冷启动：所选类目热门" if categories else "新用户冷启动：全站热门")
                for i in top]

    # ---------- 实时反馈（落 SQLite + 内存偏好更新） ----------
    def _init_db(self):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS feedback "
                         "(user_id INT, item_id INT, rating INT, ts DATETIME DEFAULT CURRENT_TIMESTAMP, "
                         "PRIMARY KEY(user_id, item_id))")
            for uid, iid, rating in conn.execute("SELECT user_id, item_id, rating FROM feedback"):
                self.feedback.setdefault(uid, {})[iid] = rating

    def add_feedback(self, uid, iid, rating):
        self.feedback.setdefault(uid, {})[iid] = rating
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("INSERT OR REPLACE INTO feedback(user_id,item_id,rating) VALUES(?,?,?)",
                         (uid, iid, rating))

    # ---------- 离线评估 ----------
    def evaluate(self, k=10):
        relevant = {uid: set(grp[grp.rating >= 4].item_id)
                    for uid, grp in self.test.groupby("user_id")}
        algos = ["hot", "content", "usercf", "itemcf", "svd", "hybrid", "ranked"]
        results = {}
        for algo in algos:
            recalls, ndcgs, covered = [], [], set()
            for uid, rel in relevant.items():
                if not rel:
                    continue
                rec = [r["item_id"] for r in self.recommend(uid, k, algo)]
                recalls.append(recall_at_k(rec, rel, k))
                ndcgs.append(ndcg_at_k(rec, rel, k))
                covered.update(rec)
            results[algo] = dict(recall=round(float(np.mean(recalls)), 4),
                                 ndcg=round(float(np.mean(ndcgs)), 4),
                                 coverage=round(len(covered) / self.n_items, 4),
                                 users=len(recalls))
        return dict(k=k, algorithms=results,
                    ranker_auc=round(self.ranker_auc, 4), lr_auc=round(self.lr_auc, 4))
