import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.generator import GroundedGenerator
from src.retriever import HybridRetriever

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".rag_cache"
STATIC_DIR = ROOT / "static"
DATA_DIR.mkdir(exist_ok=True)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = HybridRetriever(data_dir=DATA_DIR, cache_dir=CACHE_DIR)
    state["generator"] = GroundedGenerator()
    yield
    state.clear()


app = FastAPI(title="RAGAsur — Hybrid RAG Engine API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=8)
    min_rerank_score: float = Field(default=-9.5, ge=-15.0, le=5.0)
    preferred_provider: str | None = None


def corpus_summary() -> dict:
    retriever: HybridRetriever = state["retriever"]
    generator: GroundedGenerator = state["generator"]
    counts: dict[str, int] = {}
    for c in retriever.chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1

    return {
        "total_chunks": len(retriever.chunks),
        "documents": [{"name": k, "chunks": counts[k]} for k in sorted(counts)],
        "providers": [p["name"] for p in generator.providers],
    }


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def get_status():
    return corpus_summary()


@app.post("/api/query")
def run_query(req: QueryRequest):
    retriever: HybridRetriever = state["retriever"]
    generator: GroundedGenerator = state["generator"]
    generator.min_rerank_score = req.min_rerank_score

    t0 = time.perf_counter()
    hits = retriever.search(req.query.strip(), top_k=req.top_k)
    t_ret = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    answer, llm_called, provider_used = generator.generate(
        req.query.strip(), hits, preferred_provider=req.preferred_provider
    )
    t_gen = (time.perf_counter() - t1) * 1000

    return {
        "answer": answer,
        "llm_called": llm_called,
        "provider": provider_used,
        "retrieve_ms": round(t_ret, 1),
        "generate_ms": round(t_gen, 1),
        "hits": [
            {
                "source": item["chunk"]["source"],
                "chunk_id": item["chunk"]["chunk_id"],
                "pages": item["chunk"]["pages"],
                "text": item["chunk"]["text"][:380],
                "rerank_score": round(item["rerank_score"], 3),
                "rrf_rank": item["rrf_rank"],
                "dense_rank": item["dense_rank"],
                "sparse_rank": item["sparse_rank"],
            }
            for item in hits
        ],
    }


@app.post("/api/upload")
def upload_pdf(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = DATA_DIR / safe_name
    if save_path.exists():
        return {"message": f"{safe_name} is already indexed.", "status": corpus_summary()}

    save_path.write_bytes(file.file.read())
    state["retriever"] = HybridRetriever(data_dir=DATA_DIR, cache_dir=CACHE_DIR)
    return {"message": f"Indexed {safe_name}.", "status": corpus_summary()}