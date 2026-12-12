import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from step1_Chunker import load_pdf_sentences, chunk_sentences

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "into", "is", "are", "was", "were", "be",
    "do", "does", "did", "we", "you", "they", "it", "this", "that", "how",
    "what", "why", "when", "where", "which", "who", "can", "as", "not",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, extract alphanumeric tokens, and drop common stop words."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    """Tokenize all chunks and build an in-memory BM25 index."""
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]
    return BM25Okapi(tokenized_corpus)


def sparse_search(
    query: str,
    bm25: BM25Okapi,
    chunks: list[dict],
    top_k: int = 5,
) -> list[tuple[float, dict]]:
    """Score chunks using BM25 and return the top_k matches with score > 0."""
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in top_indices if scores[i] > 0]


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    bm25 = build_bm25_index(chunks)
    print(f"Built BM25 index over {len(chunks)} chunks.\n")

    while True:
        query = input("BM25 Search (or type 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        results = sparse_search(query, bm25, chunks, top_k=3)
        if not results:
            print(f"\nNo exact keyword matches found for '{query}' (all BM25 scores = 0.0).")
        else:
            print(f"\nTop {len(results)} Sparse (BM25) Results for: '{query}'")
            for rank, (score, chunk) in enumerate(results, start=1):
                print(f"\n#{rank} | BM25 Score: {score:.4f} | Pages: {chunk['pages']} | Chunk {chunk['chunk_id']}")
                print(chunk["text"][:300], "...")
        print("-" * 65)