import time
from pathlib import Path
from src.retriever import HybridRetriever
from src.generator import GroundedGenerator

ROOT = Path(__file__).parent
retriever = HybridRetriever(data_dir=ROOT / "data", cache_dir=ROOT / ".rag_cache")
generator = GroundedGenerator()
print("\nRAGAsur Multi-PDF Hybrid RAG Engine ready!\n")

while True:
    query = input("Ask RAGAsur (or type 'exit'): ").strip()
    if not query or query.lower() == "exit":
        break

    t0 = time.perf_counter()
    hits = retriever.search(query, top_k=4)
    t_ret = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    answer, llm_called, provider_used = generator.generate(query, hits)
    t_gen = (time.perf_counter() - t1) * 1000

    if llm_called:
        status = f"Provider: {provider_used}"
    elif provider_used == "Confidence Gate":
        status = "Confidence Gate blocked LLM (0 ms API cost!)"
    else:
        status = f"Generation failed ({provider_used})"

    print(f"\nAnswer (Retrieve: {t_ret:.0f} ms | Generate: {t_gen:.0f} ms | {status}):")
    print(answer)
    print("\nTop Sources:")
    for item in hits:
        c = item["chunk"]
        print(
            f"  - {c['source']} | Chunk {c['chunk_id']} (Pages {c['pages']}) "
            f"| Rerank: {item['rerank_score']:+.2f} | Dense #{item['dense_rank']} | Sparse #{item['sparse_rank']}"
        )
    print("-" * 80)