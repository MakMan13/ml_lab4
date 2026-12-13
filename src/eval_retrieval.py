# src/eval_retrieval.py
import csv
import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config import EMB_MODEL

K_MAX = 10


def load_questions(path="eval/questions.csv"):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = {int(p) for p in r["pages"].split(";") if p.strip()}
    return rows


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def bm25_ranking(bm25, ids, q, k=K_MAX):
    scores = bm25.get_scores(tokenize(q))
    return [ids[i] for i in np.argsort(scores)[::-1][:k]]


def rrf(*rankings, k=60):
    score = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score, key=score.get, reverse=True)


def hit_at_k(pages, gold, k):
    return float(any(p in gold for p in pages[:k]))


def reciprocal_rank(pages, gold):
    return next((1.0 / r for r, p in enumerate(pages, 1) if p in gold), 0.0)


def load_index_json(name):
    with open(f"index/{name}.json", encoding="utf-8") as f:
        records = json.load(f)
    matrix = np.array([r["embedding"] for r in records], dtype=np.float32)
    return records, matrix


if __name__ == "__main__":
    os.makedirs("eval", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    qs = load_questions()
    answerable = [q for q in qs if q["gold"]]
    model = SentenceTransformer(EMB_MODEL)

    rankings, top1 = {}, {"answerable": [], "unanswerable": []}

    for name in ["A", "B"]:
        records, matrix = load_index_json(name)
        page_of = {c["chunk_id"]: c["page"] for c in records}
        ids = [c["chunk_id"] for c in records]
        bm25 = BM25Okapi([tokenize(c["text"]) for c in records])

        for q in qs:
            q_emb = model.encode(q["question"], normalize_embeddings=True)
            cos_scores = matrix @ q_emb
            top_idx = np.argsort(cos_scores)[::-1][:K_MAX]

            dense = [ids[i] for i in top_idx]
            lex = bm25_ranking(bm25, ids, q["question"])

            if name == "A":
                group = "answerable" if q["gold"] else "unanswerable"
                top1[group].append(float(cos_scores[top_idx[0]]))

            for method, ranking in [
                ("dense", dense),
                ("bm25", lex),
                ("hybrid", rrf(dense, lex)[:K_MAX]),
            ]:
                pages = [page_of[c] for c in ranking]
                rankings[(f"{name}-{method}", q["qid"])] = pages

    systems = sorted({s for s, _ in rankings})
    ks = range(1, K_MAX + 1)

    with open("eval/retrieval_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "Hit@1", "Hit@3", "Hit@5", "MRR"])
        for s in systems:
            curve = [
                np.mean([hit_at_k(rankings[(s, q["qid"])], q["gold"], k) for q in answerable])
                for k in ks
            ]
            mrr = np.mean([reciprocal_rank(rankings[(s, q["qid"])], q["gold"]) for q in answerable])
            values = (curve[0], curve[2], curve[4], mrr)
            w.writerow([s] + [f"{v:.2f}" for v in values])
            print(f"{s:10s} | Hit@1: {values[0]:.2f} | Hit@3: {values[1]:.2f} | Hit@5: {values[2]:.2f} | MRR: {values[3]:.2f}")
            plt.plot(ks, curve, marker="o", label=s)

    plt.xlabel("k")
    plt.ylabel("Hit@k")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig("reports/figures/03_hit_at_k.png", dpi=150)
    plt.close()

    plt.hist(top1["answerable"], bins=15, alpha=0.6, label="є відповідь")
    plt.hist(top1["unanswerable"], bins=15, alpha=0.6, label="немає відповіді")
    plt.xlabel("Косинусна схожість top-1 чанка")
    plt.ylabel("Кількість запитань")
    plt.legend()
    plt.savefig("reports/figures/04_top1_scores.png", dpi=150)
    plt.close()