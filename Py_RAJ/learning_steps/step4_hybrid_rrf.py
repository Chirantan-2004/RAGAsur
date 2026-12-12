import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from step1_Chunker import load_pdf_sentences, chunk_sentences
from step3_sparse_search import build_bm25_index, sparse_search

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def dense_search(
    query: str,
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    chunks: list[dict],
    top_k: int = 20,
) -> list[tuple[float, dict]]:
    """Fast cosine search using L2-normalized vectors (dot product == cosine)."""
    query_vec = model.encode(
        QUERY_PREFIX + query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    scores = doc_embeddings @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in top_indices]


def reciprocal_rank_fusion(
    dense_results: list[tuple[float, dict]],
    sparse_results: list[tuple[float, dict]],
    k: int = 60,
    top_k: int = 5,
) -> list[dict]:
    """Merge Dense and Sparse ranked lists using Reciprocal Rank Fusion (RRF)."""
    rrf_scores: dict[int, float] = {}
    chunk_lookup: dict[int, dict] = {}
    rank_trace: dict[int, dict[str, int | str]] = {}

    for rank, (_, chunk) in enumerate(dense_results, start=1):
        cid = chunk["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        chunk_lookup[cid] = chunk
        rank_trace.setdefault(cid, {"dense": "-", "sparse": "-"})["dense"] = rank

    for rank, (_, chunk) in enumerate(sparse_results, start=1):
        cid = chunk["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
        chunk_lookup[cid] = chunk
        rank_trace.setdefault(cid, {"dense": "-", "sparse": "-"})["sparse"] = rank

    ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

    return [
        {
            "rrf_score": rrf_scores[cid],
            "dense_rank": rank_trace[cid]["dense"],
            "sparse_rank": rank_trace[cid]["sparse"],
            "chunk": chunk_lookup[cid],
        }
        for cid in ranked_ids
    ]


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    print(f"Indexing {len(chunks)} chunks for Dense + BM25 Hybrid Search...")
    bm25 = build_bm25_index(chunks)
    model = SentenceTransformer(MODEL_NAME)
    doc_embeddings = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    print("Hybrid index ready!\n")

    while True:
        query = input("Hybrid Search (or type 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        # Retrieve top 20 candidates from each engine before fusing
        dense_hits = dense_search(query, model, doc_embeddings, chunks, top_k=20)
        sparse_hits = sparse_search(query, bm25, chunks, top_k=20)
        hybrid_hits = reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_k=3)

        print(f"\nTop 3 HYBRID (RRF) Results for: '{query}'")
        for rank, item in enumerate(hybrid_hits, start=1):
            c = item["chunk"]
            print(
                f"\n#{rank} | RRF: {item['rrf_score']:.5f} "
                f"| Dense #{item['dense_rank']} | Sparse #{item['sparse_rank']} "
                f"| Pages: {c['pages']} | Chunk {c['chunk_id']}"
            )
            print(c["text"][:280], "...")
        print("-" * 70)