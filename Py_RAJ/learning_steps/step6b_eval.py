import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from pathlib import Path
from sentence_transformers import CrossEncoder, SentenceTransformer
from step1_Chunker import load_pdf_sentences, chunk_sentences
from step3_sparse_search import build_bm25_index, sparse_search
from step4_hybrid_rrf import MODEL_NAME, dense_search, reciprocal_rank_fusion
from step5_reranker import RERANKER_MODEL, rerank

# Golden evaluation set tailored to your DDIM paper (expand this to 15-20 questions!)
EVAL_SET = [
    {
        "question": "how do we turn random static into clear pictures?",
        "expected_pages": {1, 2},
    },
    {
        "question": "How are DDPMs and NCSNs related to Langevin dynamics?",
        "expected_pages": {10, 11},
    },
    {
        "question": "What do tau and sigma control when producing samples?",
        "expected_pages": {7},
    },
    {
        "question": "How does 20-step DDIM compare to 100-step DDPM on CelebA FID?",
        "expected_pages": {8, 9},
    },
    {
        "question": "When does the forward process become Markovian for different sigma values?",
        "expected_pages": {5, 6},
    },
    {
        "question": "How do DDIMs perform on CIFAR-10 encoding and decoding reconstruction error?",
        "expected_pages": {10},
    },
    {
        "question": "How do Euler steps with respect to d sigma(t) compare to Song et al. 2020?",
        "expected_pages": {7},
    },
    {
        "question": "Why is the DDIM sampling procedure reminiscent of neural networks with continuous depth?",
        "expected_pages": {10, 11},
    },
]


def score_ranking(retrieved_chunks: list[dict], expected_pages: set[int]) -> tuple[int, float]:
    """Return (hit_at_k, reciprocal_rank) for one query."""
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if set(chunk["pages"]) & expected_pages:
            return 1, 1.0 / rank
    return 0, 0.0


def evaluate_pipeline(chunks, bm25, embed_model, doc_embeddings, reranker, k: int = 3):
    methods = ["Dense Only", "BM25 Only", "Hybrid (RRF)", "Hybrid + Rerank"]
    stats = {m: {"hits": 0, "mrr_sum": 0.0} for m in methods}

    for item in EVAL_SET:
        q = item["question"]
        exp = item["expected_pages"]

        dense_20 = dense_search(q, embed_model, doc_embeddings, chunks, top_k=20)
        sparse_20 = sparse_search(q, bm25, chunks, top_k=20)
        rrf_15 = reciprocal_rank_fusion(dense_20, sparse_20, k=60, top_k=15)
        reranked_k = rerank(q, rrf_15, reranker, top_k=k)

        outputs = {
            "Dense Only": [c for _, c in dense_20[:k]],
            "BM25 Only": [c for _, c in sparse_20[:k]],
            "Hybrid (RRF)": [x["chunk"] for x in rrf_15[:k]],
            "Hybrid + Rerank": [x["chunk"] for x in reranked_k],
        }

        for method, retrieved in outputs.items():
            hit, rr = score_ranking(retrieved, exp)
            stats[method]["hits"] += hit
            stats[method]["mrr_sum"] += rr

    n = len(EVAL_SET)
    print(f"\nEvaluation Results across {n} questions (Top-{k}):")
    print("-" * 55)
    print(f"{'Method':<20} | {'Recall@3':<12} | {'MRR@3':<10}")
    print("-" * 55)
    for method in methods:
        recall = (stats[method]["hits"] / n) * 100
        mrr = stats[method]["mrr_sum"] / n
        print(f"{method:<20} | {recall:>6.1f}%      | {mrr:.4f}")
    print("-" * 55)


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    print(f"Running evaluation over {len(chunks)} chunks...")
    bm25 = build_bm25_index(chunks)
    embed_model = SentenceTransformer(MODEL_NAME)
    doc_embeddings = embed_model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    reranker = CrossEncoder(RERANKER_MODEL)

    evaluate_pipeline(chunks, bm25, embed_model, doc_embeddings, reranker, k=3)