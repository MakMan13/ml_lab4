import csv
import gc
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from sentence_transformers import SentenceTransformer
from index import search
from eval_retrieval import load_questions, load_index_json
from config import EMB_MODEL, LLM_MODEL, BEST_CHUNK, TOP_K, THRESHOLD, SEED

REFUSAL = "НЕМАЄ У ДОКУМЕНТІ"
SYSTEM = (
    "You are an assistant that answers in the language of the question ONLY based on the provided "
    "context. After each statement, cite the source in the format [стор. N]. "
    f"If the answer is not in the context, reply verbatim: {REFUSAL}."
)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Контекст:\n{context}\n\nПитання: {question}")
])
plain_prompt = ChatPromptTemplate.from_messages([
    ("human", "{question}")
])

llm = ChatOllama(model=LLM_MODEL, temperature=0, seed=SEED, num_predict=256)
rag_chain = rag_prompt | llm | StrOutputParser()      # LCEL: prompt -> LLM -> текст
plain_chain = plain_prompt | llm | StrOutputParser()  # базова лінія без RAG


def format_docs(docs):
    return "\n\n".join(
        f"[стор. {d['page']}] {d['text']}" for d in docs
    )


def ask(question, records, emb_model, k=TOP_K, threshold=THRESHOLD):
    t0 = time.perf_counter()
    hits = search(question, records, emb_model, top_k=k)
    t1 = time.perf_counter()
    if not hits or hits[0][0] < threshold:
        return REFUSAL, [], t1 - t0, 0.0
    docs = [r for _, r in hits]
    text = rag_chain.invoke({"context": format_docs(docs), "question": question})
    pages = [r["page"] for r in docs]
    return text, pages, t1 - t0, time.perf_counter() - t1


if __name__ == "__main__":
    print("Завантаження індексу та ембедера...", flush=True)
    emb_model = SentenceTransformer(EMB_MODEL)
    records, _ = load_index_json(BEST_CHUNK)
    questions = load_questions()
    total = len(questions)

    with open("eval/answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "mode", "answer", "pages", "t_retr", "t_gen", "label", "citation_ok"])

        for i, q in enumerate(questions, 1):
            print(f"[{i}/{total}] {q['qid']}: RAG...", end=" ", flush=True)
            text, pages, t_r, t_g = ask(q["question"], records, emb_model)
            w.writerow([q["qid"], "rag", text, ";".join(map(str, pages)), f"{t_r:.3f}", f"{t_g:.3f}", "", ""])
            print(f"({t_g:.1f}с) | LLM...", end=" ", flush=True)

            t0 = time.perf_counter()
            text = plain_chain.invoke({"question": q["question"]})
            t_gen = time.perf_counter() - t0
            w.writerow([q["qid"], "llm", text, "", "0", f"{t_gen:.3f}", "", ""])
            f.flush()
            print(f"({t_gen:.1f}с) -> OK", flush=True)

    del emb_model
    gc.collect()
    print("Готово! Результати збережено у eval/answers.csv", flush=True)