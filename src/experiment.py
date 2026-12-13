# src/experiment.py
import os
import re
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

from index import search
from eval_retrieval import load_questions, load_index_json
from rag import ask, REFUSAL
from config import EMB_MODEL, TOP_K, THRESHOLD


def token_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def get_gold_rank(hits, gold_pages: set[int]):
    """Повертає ранг (1..k) першого чанка зі сторінки gold_pages або None."""
    for rank, (_, rec) in enumerate(hits, 1):
        if int(rec["page"]) in gold_pages:
            return rank
    return None


def answer_in_tail(rec_text: str, ref_answer: str, tok, max_len: int) -> tuple[bool, int, int]:
    """
    Перевіряє, чи міститься ключова лексика еталонної відповіді в кінці чанка B
    (після max_len токенів або в останній третині чанка).
    Повертає (is_tail, pos_tok, total_tok).
    """
    total_tok = token_len(tok, rec_text)
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", ref_answer)]
    if not words:
        return False, -1, total_tok

    low_text = rec_text.lower()
    positions = [low_text.find(w) for w in words if low_text.find(w) != -1]
    if not positions:
        return False, -1, total_tok

    first_char = min(positions)
    prefix_tok = token_len(tok, rec_text[:first_char])
    is_tail = (total_tok > max_len and prefix_tok >= max_len * 0.75) or (
        total_tok > 200 and prefix_tok >= total_tok * 0.65
    )
    return is_tail, prefix_tok, total_tok


def auto_label_rag(ans_text: str, has_gold: bool) -> str:
    """Швидка автоматична оцінка RAG-відповіді для порівняння A vs B."""
    is_refusal = REFUSAL.lower() in ans_text.lower() or "немає у документ" in ans_text.lower()
    if not has_gold:
        return "refusal_ok" if is_refusal else "hallucination"
    if is_refusal:
        return "refusal_wrong"
    return "correct"


def main():
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("eval", exist_ok=True)

    print("Завантаження моделі ембедингів та індексів A і B...", flush=True)
    emb_model = SentenceTransformer(EMB_MODEL)
    tok = emb_model.tokenizer
    max_seq = emb_model.max_seq_length  # 256 для all-MiniLM-L6-v2

    records_a, _ = load_index_json("A")
    records_b, _ = load_index_json("B")
    questions = load_questions()

    # 1. Частка чанків B (і A), довших за max_seq_length
    lens_a = [token_len(tok, r["text"]) for r in records_a]
    lens_b = [token_len(tok, r["text"]) for r in records_b]
    over_a = sum(1 for x in lens_a if x > max_seq) / len(lens_a)
    over_b = sum(1 for x in lens_b if x > max_seq) / len(lens_b)

    print(f"\n=== E11: Статистика обрізання (max_seq_length = {max_seq} токенів) ===")
    print(f"Чанки A (128/16): всього={len(lens_a)}, довших за {max_seq}={over_a:.1%} (макс={max(lens_a)})")
    print(f"Чанки B (384/48): всього={len(lens_b)}, довших за {max_seq}={over_b:.1%} (макс={max(lens_b)})")

    # 2. Порівняння рангів у A і B (особливо коли відповідь у кінці чанка B)
    rank_rows = []
    hits_a_list, rr_a_list = [], []
    hits_b_list, rr_b_list = [], []
    t_retr_a, t_retr_b = [], []

    for q in questions:
        gold_str = str(q.get("pages", "")).strip()
        if not gold_str:
            continue
        gold_pages = {int(p) for p in gold_str.split(";") if p.strip()}

        t0 = time.perf_counter()
        hits_a = search(q["question"], records_a, emb_model, top_k=TOP_K)
        t_retr_a.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        hits_b = search(q["question"], records_b, emb_model, top_k=TOP_K)
        t_retr_b.append(time.perf_counter() - t0)

        r_a = get_gold_rank(hits_a, gold_pages)
        r_b = get_gold_rank(hits_b, gold_pages)

        hits_a_list.append(1.0 if r_a is not None else 0.0)
        rr_a_list.append(1.0 / r_a if r_a is not None else 0.0)
        hits_b_list.append(1.0 if r_b is not None else 0.0)
        rr_b_list.append(1.0 / r_b if r_b is not None else 0.0)

        # Шукаємо чанк B на еталонній сторінці, де міститься відповідь, і перевіряємо, чи вона в хвості
        tail_flag, pos_tok, tot_tok = False, -1, 0
        for rec in records_b:
            if int(rec["page"]) in gold_pages:
                flag, p_tok, t_tok = answer_in_tail(rec["text"], q.get("reference_answer", ""), tok, max_seq)
                if p_tok != -1:
                    tail_flag, pos_tok, tot_tok = flag, p_tok, t_tok
                    if flag:
                        break

        rank_rows.append({
            "qid": q["qid"],
            "gold_pages": gold_str,
            "rank_A": r_a if r_a else ">4",
            "rank_B": r_b if r_b else ">4",
            "ans_pos_tok_in_B": pos_tok,
            "chunk_B_tokens": tot_tok,
            "in_tail_truncated": tail_flag,
        })

    df_ranks = pd.DataFrame(rank_rows)
    print("\n=== Порівняння рангів A vs B на запитаннях з документом ===")
    print(df_ranks.to_string(index=False))

    tail_subset = df_ranks[df_ranks["in_tail_truncated"]]
    print("\n=== Підмножина запитань із відповіддю в кінці (обрізаній частині) чанка B ===")
    if not tail_subset.empty:
        print(tail_subset.to_string(index=False))
    else:
        print("Жодне запитання не потрапило строго за поріг обрізання; див. повну таблицю вище.")

    # 3. Повні RAG-метрики: A (з ручної розмітки) vs B (прогін RAG на індексі B)
    df_lab = pd.read_csv("eval/answers_labeled.csv")
    q_df = pd.read_csv("eval/questions.csv", dtype=str).fillna("")
    rag_a = df_lab[df_lab["mode"] == "rag"].merge(
        q_df[["qid", "pages"]].rename(columns={"pages": "gold"}), on="qid"
    )
    ans_a, unans_a = rag_a[rag_a["gold"] != ""], rag_a[rag_a["gold"] == ""]
    corr_a = ((ans_a["label"] == "correct") + 0.5 * (ans_a["label"] == "partial")).mean()
    hall_a = (rag_a["label"] == "hallucination").mean()
    ref_a = (unans_a["label"] == "refusal_ok").mean()
    time_a = (rag_a["t_retr"] + rag_a["t_gen"]).mean()

    print("\nГенерація RAG-відповідей для конфігурації B...", flush=True)
    b_rows = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['qid']} (B)...", end=" ", flush=True)
        has_gold = bool(str(q.get("pages", "")).strip())
        text, pages, t_r, t_g = ask(q["question"], records_b, emb_model, k=TOP_K, threshold=THRESHOLD)
        lbl = auto_label_rag(text, has_gold)
        b_rows.append({
            "qid": q["qid"],
            "has_gold": has_gold,
            "answer": text,
            "pages": ";".join(map(str, pages)),
            "t_retr": t_r,
            "t_gen": t_g,
            "label": lbl,
        })
        print(f"{lbl} ({t_r + t_g:.1f}с)", flush=True)

    df_b = pd.DataFrame(b_rows)
    ans_b, unans_b = df_b[df_b["has_gold"]], df_b[~df_b["has_gold"]]
    corr_b = (ans_b["label"] == "correct").mean()
    hall_b = (df_b["label"] == "hallucination").mean()
    ref_b = (unans_b["label"] == "refusal_ok").mean()
    time_b = (df_b["t_retr"] + df_b["t_gen"]).mean()

    summary = pd.DataFrame([
        {
            "Config": "A (128/16, без обрізання)",
            "Chunks > 256 tok": f"{over_a:.1%}",
            f"Hit@{TOP_K}": round(float(np.mean(hits_a_list)), 3),
            "MRR": round(float(np.mean(rr_a_list)), 3),
            "Правильність": round(float(corr_a), 2),
            "Галюцинації": round(float(hall_a), 2),
            "Коректні відмови": round(float(ref_a), 2),
            "Сер. час, с": round(float(time_a), 2),
        },
        {
            "Config": "B (384/48, обрізання >256)",
            "Chunks > 256 tok": f"{over_b:.1%}",
            f"Hit@{TOP_K}": round(float(np.mean(hits_b_list)), 3),
            "MRR": round(float(np.mean(rr_b_list)), 3),
            "Правильність": round(float(corr_b), 2),
            "Галюцинації": round(float(hall_b), 2),
            "Коректні відмови": round(float(ref_b), 2),
            "Сер. час, с": round(float(time_b), 2),
        },
    ])

    print("\n=== Підсумкова таблиця порівняння E11 (A vs B) ===")
    print(summary.to_string(index=False))

    summary.to_csv("eval/experiment_E11.csv", index=False)
    df_ranks.to_csv("eval/experiment_E11_ranks.csv", index=False)
    df_b.to_csv("eval/experiment_E11_answers_B.csv", index=False)

    # 4. Графік порівняння A vs B
    metrics_names = [f"Hit@{TOP_K}", "MRR", "Правильність", "Галюцинації", "Коректні відмови"]
    vals_a = [
        np.mean(hits_a_list),
        np.mean(rr_a_list),
        corr_a,
        hall_a,
        ref_a,
    ]
    vals_b = [
        np.mean(hits_b_list),
        np.mean(rr_b_list),
        corr_b,
        hall_b,
        ref_b,
    ]

    x = np.arange(len(metrics_names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w / 2, vals_a, w, label=f"A (128/16, >256 tok: {over_a:.0%})", color="steelblue")
    ax.bar(x + w / 2, vals_b, w, label=f"B (384/48, >256 tok: {over_b:.0%})", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Значення метрики")
    ax.set_title(f"Експеримент E11: вплив обрізання чанків B за лімітом max_seq_length={max_seq}")
    ax.legend()

    for i in range(len(metrics_names)):
        ax.text(x[i] - w / 2, vals_a[i] + 0.02, f"{vals_a[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, vals_b[i] + 0.02, f"{vals_b[i]:.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig("reports/figures/07_experiment_E11.png", dpi=150)
    plt.close()
    print("\nЗбережено: eval/experiment_E11.csv, eval/experiment_E11_ranks.csv та reports/figures/07_experiment_E11.png")


if __name__ == "__main__":
    main()