import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
from pathlib import Path
from sentence_transformers import CrossEncoder, SentenceTransformer
from step1_Chunker import load_pdf_sentences, chunk_sentences
from step3_sparse_search import build_bm25_index, sparse_search
from step4_hybrid_rrf import MODEL_NAME, dense_search, reciprocal_rank_fusion

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank(
    query: str,
    hybrid_candidates: list[dict],
    reranker: CrossEncoder,
    top_k: int = 3,
) -> list[dict]:
    """Re-score RRF candidates by reading (query, chunk) pairs together."""
    if not hybrid_candidates:
        return []

    pairs = [(query, item["chunk"]["text"]) for item in hybrid_candidates]
    scores = reranker.predict(pairs)

    reranked = []
    for rrf_rank, (item, score) in enumerate(zip(hybrid_candidates, scores), start=1):
        reranked.append(
            {
                "rerank_score": float(score),
                "rrf_rank": rrf_rank,
                "dense_rank": item["dense_rank"],
                "sparse_rank": item["sparse_rank"],
                "chunk": item["chunk"],
            }
        )

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    print(f"Indexing {len(chunks)} chunks and loading Cross-Encoder...")
    bm25 = build_bm25_index(chunks)
    embed_model = SentenceTransformer(MODEL_NAME)
    doc_embeddings = embed_model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    reranker = CrossEncoder(RERANKER_MODEL)
    print("Full Hybrid + Reranker pipeline ready!\n")

    while True:
        query = input("Hybrid + Rerank Search (or type 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        t0 = time.perf_counter()
        # Stage 1: High-recall candidate pool (Top 20 each -> Top 15 RRF)
        dense_hits = dense_search(query, embed_model, doc_embeddings, chunks, top_k=20)
        sparse_hits = sparse_search(query, bm25, chunks, top_k=20)
        rrf_candidates = reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_k=15)

        # Stage 2: High-precision Cross-Encoder reranking (Top 15 -> Top 3)
        final_hits = rerank(query, rrf_candidates, reranker, top_k=3)
        latency_ms = (time.perf_counter() - t0) * 1000

        print(f"\nTop 3 RERANKED Results for: '{query}' ({latency_ms:.0f} ms)")
        for rank, item in enumerate(final_hits, start=1):
            c = item["chunk"]
            print(
                f"\n#{rank} | Rerank: {item['rerank_score']:+.4f} "
                f"| Was RRF #{item['rrf_rank']} (Dense #{item['dense_rank']}, Sparse #{item['sparse_rank']}) "
                f"| Pages: {c['pages']} | Chunk {c['chunk_id']}"
            )
            print(c["text"][:280], "...")
        print("-" * 75)