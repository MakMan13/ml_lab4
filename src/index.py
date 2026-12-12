import json
import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMB_MODEL


def build_index(chunks_path, index_path, model):
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    elapsed = time.perf_counter() - t0

    records = []
    for chunk, emb in zip(chunks, embeddings):
        records.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "embedding": emb.tolist(),
        })

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

    size_mb = os.path.getsize(index_path) / (1024 * 1024)
    print(f"Збережено {index_path}: {len(records)} векторів за {elapsed:.2f} с ({size_mb:.2f} МБ)")
    return records


def search(query, records, model, top_k=3):
    q_emb = model.encode(query, normalize_embeddings=True)
    matrix = np.array([r["embedding"] for r in records], dtype=np.float32)
    scores = matrix @ q_emb
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), records[i]) for i in top_idx]


if __name__ == "__main__":
    model = SentenceTransformer(EMB_MODEL)

    rec_a = build_index("data/chunks_A.json", "index/A.json", model)
    rec_b = build_index("data/chunks_B.json", "index/B.json", model)

    test_queries = [
        "What is sociological imagination?",
        "What is the difference between culture and society?",
    ]
    for q in test_queries:
        print(f"\n=== Запит: {q} ===")
        for score, r in search(q, rec_a, model, top_k=3):
            snippet = r["text"].replace("\n", " ")[:120]
            print(f"  [{score:.4f}] {r['chunk_id']} (стор. {r['page']}): {snippet}...")