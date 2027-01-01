"""离线评估：多算法 Recall@K / NDCG@K / 覆盖率对比，输出 Markdown 报告。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.engine import Recommender

LABELS = {"hot": "热门兜底", "content": "内容召回(TF-IDF)", "usercf": "UserCF",
          "itemcf": "ItemCF", "svd": "SVD矩阵分解", "hybrid": "多路召回融合",
          "ranked": "召回+GBDT排序"}


def main():
    rec = Recommender()
    result = rec.evaluate(k=10)
    lines = [
        "# 离线评估报告", "",
        f"- 数据：{rec.n_users} 用户 × {rec.n_items} 商品，评分 {len(rec.ratings)} 条"
        f"（密度 {len(rec.ratings)/(rec.n_users*rec.n_items):.2%}），每用户留出 20% 作测试集",
        f"- 相关性定义：测试集中评分 ≥4 的商品；评估用户 {result['algorithms']['ranked']['users']} 人",
        f"- 排序模型 AUC：GBDT {result['ranker_auc']}，逻辑回归 {result['lr_auc']}", "",
        "| 算法 | Recall@10 | NDCG@10 | 覆盖率 |", "|---|---|---|---|",
    ]
    for algo, v in sorted(result["algorithms"].items(), key=lambda x: -x[1]["recall"]):
        lines.append(f"| {LABELS[algo]} | {v['recall']} | {v['ndcg']} | {v['coverage']} |")
    lines += ["", "> 覆盖率 = 被推荐过的商品占全部商品比例，反映推荐多样性；"
              "热门兜底覆盖率最低、个性化算法更高。"]
    report = "\n".join(lines)
    out = Path(__file__).resolve().parent.parent / "docs" / "评测报告.md"
    out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
