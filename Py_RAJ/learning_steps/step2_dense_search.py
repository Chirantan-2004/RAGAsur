from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from step1_Chunker import load_pdf_sentences, chunk_sentences

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between 1 query vector (D,) and N doc vectors (N, D)."""
    dot_products = doc_matrix @ query_vec
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    query_norm = np.linalg.norm(query_vec)
    return dot_products / (doc_norms * query_norm + 1e-10)


def dense_search(
    query: str,
    model: SentenceTransformer,
    doc_embeddings: np.ndarray,
    chunks: list[dict],
    top_k: int = 5,
) -> list[tuple[float, dict]]:
    """Embed the query and return the top_k most similar chunks."""
    query_vec = model.encode(QUERY_PREFIX + query, convert_to_numpy=True)
    scores = cosine_similarity(query_vec, doc_embeddings)

    # Sort indices from highest score to lowest and take top_k
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in top_indices]


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)
    print(f"Loaded {len(chunks)} chunks. Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    doc_embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print(f"Embedding matrix shape: {doc_embeddings.shape}\n")

    while True:
        query = input("Search your PDF (or type 'exit'): ").strip()
        if not query or query.lower() == "exit":
            break

        results = dense_search(query, model, doc_embeddings, chunks, top_k=3)
        print(f"\nTop 3 Dense Results for: '{query}'")
        for rank, (score, chunk) in enumerate(results, start=1):
            print(f"\n#{rank} | Score: {score:.4f} | Pages: {chunk['pages']} | Chunk {chunk['chunk_id']}")
            print(chunk["text"][:300], "...")
        print("-" * 60)