import json
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import EMB_MODEL, CHUNKS


def make_chunks(pages, tok, size, overlap, prefix):
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tok,
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    idx = 0
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append({
                "chunk_id": f"{prefix}_{idx}",
                "page": p["page"],
                "text": piece,
            })
            idx += 1
    return chunks


if __name__ == "__main__":
    with open("data/pages.json", encoding="utf-8") as f:
        pages = json.load(f)

    tok = AutoTokenizer.from_pretrained(EMB_MODEL)

    chunks_a = make_chunks(pages, tok, *CHUNKS["A"], "A")
    chunks_b = make_chunks(pages, tok, *CHUNKS["B"], "B")

    with open("data/chunks_A.json", "w", encoding="utf-8") as f:
        json.dump(chunks_a, f, ensure_ascii=False, indent=2)
    with open("data/chunks_B.json", "w", encoding="utf-8") as f:
        json.dump(chunks_b, f, ensure_ascii=False, indent=2)

    len_a = [len(tok.encode(c["text"], add_special_tokens=False)) for c in chunks_a]
    len_b = [len(tok.encode(c["text"], add_special_tokens=False)) for c in chunks_b]

    print(f"Конфігурація A ({CHUNKS['A'][0]}/{CHUNKS['A'][1]}): {len(chunks_a)} чанків, медіана: {sorted(len_a)[len(len_a)//2]} токенів")
    print(f"Конфігурація B ({CHUNKS['B'][0]}/{CHUNKS['B'][1]}): {len(chunks_b)} чанків, медіана: {sorted(len_b)[len(len_b)//2]} токенів")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(len_a, bins=30, color="steelblue")
    axes[0].set_title(f"Конфігурація A ({CHUNKS['A'][0]}/{CHUNKS['A'][1]})")
    axes[0].set_xlabel("Токенів у чанку")
    axes[0].set_ylabel("Кількість чанків")

    axes[1].hist(len_b, bins=30, color="darkorange")
    axes[1].axvline(256, color="red", linestyle="--", label="max_seq_length (256)")
    axes[1].set_title(f"Конфігурація B ({CHUNKS['B'][0]}/{CHUNKS['B'][1]})")
    axes[1].set_xlabel("Токенів у чанку")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("reports/figures/02_chunk_lengths.png", dpi=150)