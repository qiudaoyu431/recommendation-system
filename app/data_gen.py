"""生成用户-商品评分数据：用户有类目偏好与价格带，商品有质量与热度，
评分由 偏好匹配 + 商品质量 + 价格匹配 + 噪声 决定，保证推荐算法有真实信号可学。"""
import numpy as np
import pandas as pd

CATEGORIES = ["手机数码", "电脑办公", "家用电器", "服饰鞋包", "美妆个护", "食品生鲜", "运动户外", "图书文娱"]
TAGS = {
    "手机数码": ["5G", "拍照", "快充", "大屏", "降噪", "智能穿戴"],
    "电脑办公": ["轻薄", "游戏本", "机械键盘", "高刷屏", "固态硬盘", "人体工学"],
    "家用电器": ["节能", "大容量", "智能家居", "静音", "除菌", "新风"],
    "服饰鞋包": ["纯棉", "防晒", "跑鞋", "通勤", "潮流", "保暖"],
    "美妆个护": ["保湿", "防晒", "抗老", "敏感肌", "香氛", "清洁"],
    "食品生鲜": ["有机", "低糖", "进口", "冷链", "零食", "茶饮"],
    "运动户外": ["露营", "骑行", "健身", "防水", "轻量", "登山"],
    "图书文娱": ["小说", "历史", "科幻", "绘本", "音乐", "桌游"],
}
BRANDS = ["星辰", "云杉", "极光", "青禾", "磐石", "流光", "原野", "栖木"]


def generate(n_users=400, n_items=600, seed=42):
    rng = np.random.default_rng(seed)
    # 商品
    items = []
    for iid in range(n_items):
        cat = CATEGORIES[iid % len(CATEGORIES)]
        tags = list(rng.choice(TAGS[cat], size=3, replace=False))
        price = float(np.round(rng.lognormal(mean=5.2, sigma=0.9), 2))  # ~180 中位数
        quality = rng.normal(0, 0.55)          # 商品质量（影响评分）
        popularity = rng.zipf(1.6)              # 热度长尾
        items.append(dict(item_id=iid, name=f"{rng.choice(BRANDS)}{cat}·{tags[0]}款{iid+1:03d}",
                          category=cat, tags=tags, price=price,
                          quality=float(quality), popularity=int(popularity)))
    items_df = pd.DataFrame(items)
    # 用户：类目偏好向量（稀疏：1-2 个强偏好）+ 价格带
    users = []
    pref = np.zeros((n_users, len(CATEGORIES)))
    for uid in range(n_users):
        fav = rng.choice(len(CATEGORIES), size=rng.integers(1, 3), replace=False)
        pref[uid] = rng.normal(-0.4, 0.35, len(CATEGORIES))
        pref[uid, fav] += rng.uniform(1.1, 1.9, len(fav))
        users.append(dict(user_id=uid, name=f"用户{uid+1:03d}",
                          fav_categories=[CATEGORIES[i] for i in fav],
                          price_center=float(np.exp(rng.normal(5.2, 0.7)))))
    users_df = pd.DataFrame(users)
    # 评分：每个用户按 热度×偏好 采样交互商品，评分由真实效用决定
    cat_idx = np.array([CATEGORIES.index(c) for c in items_df.category])
    pop_w = items_df.popularity.values.astype(float)
    pop_w = pop_w / pop_w.sum()
    rows = []
    for uid in range(n_users):
        w = (pop_w ** 0.35) * np.exp(1.05 * pref[uid, cat_idx])
        w = w / w.sum()
        k = int(rng.integers(30, 52))
        chosen = rng.choice(n_items, size=k, replace=False, p=w)
        for iid in chosen:
            price_match = -abs(np.log(items_df.price[iid]) - np.log(users_df.price_center[uid])) * 0.35
            utility = 3.15 + 0.62 * pref[uid, cat_idx[iid]] + items_df.quality[iid] + price_match \
                + rng.normal(0, 0.55)
            rating = int(np.clip(np.round(utility), 1, 5))
            rows.append(dict(user_id=uid, item_id=int(iid), rating=rating))
    ratings_df = pd.DataFrame(rows).drop_duplicates(["user_id", "item_id"])
    return users_df, items_df, ratings_df


if __name__ == "__main__":
    u, i, r = generate()
    print(f"users={len(u)} items={len(i)} ratings={len(r)} density={len(r)/(len(u)*len(i)):.3%}")
    print(r.rating.value_counts().sort_index().to_dict())
