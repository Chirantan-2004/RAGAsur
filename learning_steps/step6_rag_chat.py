import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from sentence_transformers import CrossEncoder, SentenceTransformer
from step1_Chunker import load_pdf_sentences, chunk_sentences
from step3_sparse_search import build_bm25_index, sparse_search
from step4_hybrid_rrf import MODEL_NAME, dense_search, reciprocal_rank_fusion
from step5_reranker import RERANKER_MODEL, rerank

# Load .env explicitly from the same folder as this script
load_dotenv(Path(__file__).parent / ".env")

LLM_MODEL = "gemini-3.5-flash-lite"


def build_grounded_prompt(query: str, reranked_hits: list[dict]) -> str:
    """Format retrieved chunks with explicit citation tags and strict grounding rules."""
    context_blocks = []
    for item in reranked_hits:
        c = item["chunk"]
        pages = ", ".join(str(p) for p in c["pages"])
        context_blocks.append(f"[Chunk {c['chunk_id']} | Pages {pages}]\n{c['text']}")

    context_str = "\n\n".join(context_blocks)

    return f"""You are a precise technical research assistant.
Answer the user's question using ONLY the provided context chunks below.

Rules:
1. Every factual claim must include an inline citation like [Chunk 2, Pages 1, 2].
2. If the provided context does not contain enough information to answer the question, reply ONLY with: "I cannot find the answer to this in the provided document."
3. Do not use outside knowledge or guess missing details.

Context:
{context_str}

Question: {query}
Answer:"""


def generate_answer(client: genai.Client, query: str, reranked_hits: list[dict]) -> str:
    """Call the LLM directly with the grounded prompt (zero frameworks)."""
    prompt = build_grounded_prompt(query, reranked_hits)
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
    )
    return response.text.strip()


if __name__ == "__main__":
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    print(f"Booting full RAG Engine over {len(chunks)} chunks...")
    bm25 = build_bm25_index(chunks)
    embed_model = SentenceTransformer(MODEL_NAME)
    doc_embeddings = embed_model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    reranker = CrossEncoder(RERANKER_MODEL)
    client = genai.Client()
    print("Full Hybrid RAG Engine ready!\n")

    while True:
        query = input("Ask your paper (or type 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        t0 = time.perf_counter()
        dense_hits = dense_search(query, embed_model, doc_embeddings, chunks, top_k=20)
        sparse_hits = sparse_search(query, bm25, chunks, top_k=20)
        rrf_candidates = reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_k=15)
        final_hits = rerank(query, rrf_candidates, reranker, top_k=3)
        t_retrieve = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        answer = generate_answer(client, query, final_hits)
        t_gen = (time.perf_counter() - t1) * 1000

        print(f"\nAnswer (Retrieve: {t_retrieve:.0f} ms | Generate: {t_gen:.0f} ms):")
        print(answer)
        print("\nSources used:")
        for item in final_hits:
            c = item["chunk"]
            print(f"  - Chunk {c['chunk_id']} (Pages {c['pages']}) | Rerank: {item['rerank_score']:+.4f}")
        print("-" * 75)