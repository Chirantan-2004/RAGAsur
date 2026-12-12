import hashlib
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from src.ingestion import chunk_sentences, load_pdf_sentences

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "into", "is", "are", "was", "were", "be",
    "do", "does", "did", "we", "you", "they", "it", "this", "that", "how",
    "what", "why", "when", "where", "which", "who", "can", "as", "not",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def pdf_fingerprint(pdf_path: Path, model_name: str) -> str:
    """Hash a single PDF's bytes + embedding model name for incremental caching."""
    hasher = hashlib.sha256()
    hasher.update(pdf_path.name.encode("utf-8"))
    hasher.update(pdf_path.read_bytes())
    hasher.update(model_name.encode("utf-8"))
    return hasher.hexdigest()[:16]


def _load_onnx_or_torch(model_cls, model_name: str, onnx_cache_root: Path):
    """Load and locally persist an ONNX-exported model for fast CPU inference, falling back to PyTorch."""
    local_dir = onnx_cache_root / model_name.replace("/", "__")
    try:
        if (local_dir / "model.onnx").exists() or (local_dir / "onnx" / "model.onnx").exists():
            return model_cls(str(local_dir), backend="onnx")

        model = model_cls(model_name, backend="onnx")
        local_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(local_dir))
        return model
    except Exception as exc:
        print(f"[Retriever] ONNX unavailable for {model_name} ({type(exc).__name__}); using PyTorch.")
        return model_cls(model_name)


class HybridRetriever:
    def __init__(self, data_dir: Path, cache_dir: Path, force_rebuild: bool = False):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True)
        onnx_dir = self.cache_dir / "onnx_models"

        t_models = time.perf_counter()
        self.embed_model = _load_onnx_or_torch(SentenceTransformer, EMBED_MODEL, onnx_dir)
        self.reranker = _load_onnx_or_torch(CrossEncoder, RERANK_MODEL, onnx_dir)
        backend_name = getattr(self.embed_model, "backend", "torch")
        print(f"[Retriever] Loaded models ({backend_name}) in {(time.perf_counter() - t_models) * 1000:.0f} ms")

        self.chunks, self.doc_embeddings = self._load_or_build_index(force_rebuild)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def _load_or_build_index(self, force_rebuild: bool) -> tuple[list[dict], np.ndarray]:
        pdf_files = sorted(self.data_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {self.data_dir}")

        t0 = time.perf_counter()
        all_chunks: list[dict] = []
        embedding_parts: list[np.ndarray] = []
        cache_hits = 0

        for pdf_path in pdf_files:
            fp = pdf_fingerprint(pdf_path, EMBED_MODEL)
            c_file = self.cache_dir / f"{pdf_path.stem}_{fp}.json"
            v_file = self.cache_dir / f"{pdf_path.stem}_{fp}.npy"

            if not force_rebuild and c_file.exists() and v_file.exists():
                pdf_chunks = json.loads(c_file.read_text(encoding="utf-8"))
                pdf_vecs = np.load(v_file)
                cache_hits += 1
            else:
                print(f"  [Embedding] {pdf_path.name}...")
                sentences = load_pdf_sentences(pdf_path)
                pdf_chunks = chunk_sentences(sentences, start_chunk_id=0)
                pdf_vecs = self.embed_model.encode(
                    [c["text"] for c in pdf_chunks],
                    batch_size=64,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                c_file.write_text(json.dumps(pdf_chunks, ensure_ascii=False), encoding="utf-8")
                np.save(v_file, pdf_vecs)

            offset = len(all_chunks)
            for idx, chunk in enumerate(pdf_chunks):
                chunk["chunk_id"] = offset + idx
            all_chunks.extend(pdf_chunks)
            embedding_parts.append(pdf_vecs)

        embeddings = np.vstack(embedding_parts)
        ms = (time.perf_counter() - t0) * 1000
        print(f"[Index Ready] {len(all_chunks)} chunks ({cache_hits}/{len(pdf_files)} PDFs cached) in {ms:.1f} ms")
        return all_chunks, embeddings

    def dense_search(self, query: str, top_k: int = 20) -> list[tuple[float, dict]]:
        query_vec = self.embed_model.encode(
            QUERY_PREFIX + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = self.doc_embeddings @ query_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in top_idx]

    def sparse_search(self, query: str, top_k: int = 20) -> list[tuple[float, dict]]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in top_idx if scores[i] > 0]

    def search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
        """Full pipeline: Dense + BM25 -> RRF (Top 15) -> Cross-Encoder Rerank (Top K)."""
        dense_hits = self.dense_search(query, top_k=20)
        sparse_hits = self.sparse_search(query, top_k=20)

        rrf_scores: dict[int, float] = {}
        chunk_map: dict[int, dict] = {}
        trace: dict[int, dict[str, int | str]] = {}

        for rank, (_, chunk) in enumerate(dense_hits, start=1):
            cid = chunk["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[cid] = chunk
            trace.setdefault(cid, {"dense": "-", "sparse": "-"})["dense"] = rank

        for rank, (_, chunk) in enumerate(sparse_hits, start=1):
            cid = chunk["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[cid] = chunk
            trace.setdefault(cid, {"dense": "-", "sparse": "-"})["sparse"] = rank

        candidate_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:15]
        if not candidate_ids:
            return []

        pairs = [(query, chunk_map[cid]["text"]) for cid in candidate_ids]
        rerank_scores = self.reranker.predict(pairs)

        results = []
        for rrf_rank, (cid, r_score) in enumerate(zip(candidate_ids, rerank_scores), start=1):
            results.append(
                {
                    "rerank_score": float(r_score),
                    "rrf_score": rrf_scores[cid],
                    "rrf_rank": rrf_rank,
                    "dense_rank": trace[cid]["dense"],
                    "sparse_rank": trace[cid]["sparse"],
                    "chunk": chunk_map[cid],
                }
            )

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results[:top_k]