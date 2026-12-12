import time
from pathlib import Path
from src.retriever import HybridRetriever
from src.generator import MIN_RERANK_SCORE

ROOT = Path(__file__).parent

# In-corpus queries across all 4 PDFs (source filename + must-match concept keywords)
EVAL_QUERIES = [
    # AI_Ml_paper1.pdf (DDIM / Diffusion)
    {"q": "how do we turn random static into clear pictures?", "source": "AI_Ml_paper1.pdf", "keywords": ["markov", "noise", "denois"]},
    {"q": "How do DDIMs compare to DDPMs on CelebA FID with fewer sampling steps?", "source": "AI_Ml_paper1.pdf", "keywords": ["celeba", "fid", "ddim"]},
    {"q": "When does the forward process become Markovian for different sigma values?", "source": "AI_Ml_paper1.pdf", "keywords": ["markovian", "sigma"]},
    {"q": "How do DDIMs perform on CIFAR-10 encoding and decoding reconstruction error?", "source": "AI_Ml_paper1.pdf", "keywords": ["cifar", "reconstruction", "encod"]},
    # SE_paper.pdf (Software Engineering)
    {"q": "What is the spiral model and what are its four repeating phases?", "source": "SE_paper.pdf", "keywords": ["spiral", "boehm", "risk"]},
    {"q": "What are the main stages and limitations of the waterfall model?", "source": "SE_paper.pdf", "keywords": ["waterfall"]},
    {"q": "What is the difference between verification and validation in software testing?", "source": "SE_paper.pdf", "keywords": ["verification", "validation"]},
    {"q": "How do coupling and cohesion affect modular software design?", "source": "SE_paper.pdf", "keywords": ["coupling", "cohesion"]},
    # nazism_hitler1.pdf (History)
    {"q": "How and when did Hitler die in Berlin?", "source": "nazism_hitler1.pdf", "keywords": ["suicide", "bunker", "1945"]},
    {"q": "Why did Hitler invade the Soviet Union in June 1941?", "source": "nazism_hitler1.pdf", "keywords": ["soviet", "1941", "eastern"]},
    {"q": "What was the role of youth organizations and oaths of loyalty under Nazism?", "source": "nazism_hitler1.pdf", "keywords": ["youth", "loyalty", "oath"]},
    # book_py1.pdf (Python)
    {"q": "How do lists and tuples differ in Python?", "source": "book_py1.pdf", "keywords": ["list", "tuple"]},
    {"q": "How does exception handling with try and except work in Python?", "source": "book_py1.pdf", "keywords": ["try", "except", "exception"]},
    {"q": "How do Python dictionaries store key-value pairs?", "source": "book_py1.pdf", "keywords": ["dict", "key"]},
]

# Out-of-domain queries that the Confidence Gate should block
OOD_QUERIES = [
    "Who won the 2024 Cricket World Cup?",
    "What is the best recipe for butter chicken?",
    "What is the current stock price of Nvidia?",
    "How do you replace a car alternator?",
]


def is_hit(chunk: dict, expected_source: str, keywords: list[str]) -> bool:
    if chunk["source"] != expected_source:
        return False
    text_lower = chunk["text"].lower()
    return any(kw in text_lower for kw in keywords)


def score_ranking(chunks: list[dict], expected_source: str, keywords: list[str]) -> tuple[int, int, float]:
    """Return (hit_at_1, hit_at_k, reciprocal_rank)."""
    hit_at_1 = 1 if (chunks and is_hit(chunks[0], expected_source, keywords)) else 0
    for rank, c in enumerate(chunks, start=1):
        if is_hit(c, expected_source, keywords):
            return hit_at_1, 1, 1.0 / rank
    return 0, 0, 0.0


def rrf_only(dense_hits, sparse_hits, rrf_k: int = 60, top_k: int = 4) -> list[dict]:
    rrf_scores: dict[int, float] = {}
    chunk_map: dict[int, dict] = {}
    for rank, (_, c) in enumerate(dense_hits, start=1):
        cid = c["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        chunk_map[cid] = c
    for rank, (_, c) in enumerate(sparse_hits, start=1):
        cid = c["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        chunk_map[cid] = c
    top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    return [chunk_map[cid] for cid in top_ids]


def main(top_k: int = 4):
    retriever = HybridRetriever(data_dir=ROOT / "data", cache_dir=ROOT / ".rag_cache")
    methods = ["Dense Only", "BM25 Only", "Hybrid (RRF)", "Hybrid + Rerank"]
    stats = {m: {"hits_1": 0, "hits_k": 0, "mrr": 0.0, "ms": 0.0} for m in methods}
    in_domain_scores = []
    non_top1_rerank = []

    for item in EVAL_QUERIES:
        q, src, kws = item["q"], item["source"], item["keywords"]

        t0 = time.perf_counter()
        dense_20 = retriever.dense_search(q, top_k=20)
        t_dense = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        sparse_20 = retriever.sparse_search(q, top_k=20)
        t_sparse = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        rrf_top = rrf_only(dense_20, sparse_20, top_k=top_k)
        t_rrf = t_dense + t_sparse + (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        reranked = retriever.search(q, top_k=top_k)
        t_full = (time.perf_counter() - t3) * 1000
        in_domain_scores.append(reranked[0]["rerank_score"] if reranked else -99.0)

        outputs = {
            "Dense Only": ([c for _, c in dense_20[:top_k]], t_dense),
            "BM25 Only": ([c for _, c in sparse_20[:top_k]], t_sparse),
            "Hybrid (RRF)": (rrf_top, t_rrf),
            "Hybrid + Rerank": ([x["chunk"] for x in reranked], t_full),
        }

        for m, (chunks_out, ms) in outputs.items():
            h1, hk, rr = score_ranking(chunks_out, src, kws)
            stats[m]["hits_1"] += h1
            stats[m]["hits_k"] += hk
            stats[m]["mrr"] += rr
            stats[m]["ms"] += ms
            if m == "Hybrid + Rerank" and rr < 1.0:
                non_top1_rerank.append((q, rr))

    n = len(EVAL_QUERIES)
    print(f"\n### RAGAsur Benchmark ({len(retriever.chunks)} chunks | {n} multi-PDF queries | Top-{top_k})\n")
    print(f"| Method | Recall@1 | Recall@{top_k} | MRR@{top_k} | Avg Latency |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for m in methods:
        r1 = (stats[m]["hits_1"] / n) * 100
        rk = (stats[m]["hits_k"] / n) * 100
        mrr = stats[m]["mrr"] / n
        avg_ms = stats[m]["ms"] / n
        print(f"| **{m}** | {r1:.1f}% | {rk:.1f}% | {mrr:.4f} | {avg_ms:.0f} ms |")

    # Confidence Gate evaluation (in-domain pass rate + OOD block rate)
    in_passed = sum(1 for s in in_domain_scores if s >= MIN_RERANK_SCORE)
    ood_scores = []
    for q in OOD_QUERIES:
        hits = retriever.search(q, top_k=top_k)
        ood_scores.append(hits[0]["rerank_score"] if hits else -99.0)
    ood_blocked = sum(1 for s in ood_scores if s < MIN_RERANK_SCORE)

    print(f"\n**Confidence Gate (threshold `{MIN_RERANK_SCORE}`):**")
    print(f"- In-domain passed: {in_passed}/{n} ({(n - in_passed) / n * 100:.1f}% false refusals)")
    print(f"- OOD blocked:      {ood_blocked}/{len(OOD_QUERIES)} (0 ms LLM cost)")
    print(f"- Score margin:     min in-domain `{min(in_domain_scores):+.2f}` vs. max OOD `{max(ood_scores):+.2f}`")

    if non_top1_rerank:
        print("\nNon-Top-1 queries (Hybrid + Rerank):")
        for q, rr in non_top1_rerank:
            print(f"  - RR={rr:.2f} | {q}")


if __name__ == "__main__":
    main(top_k=4)