import time
from pathlib import Path
import streamlit as st
from src.retriever import HybridRetriever
from src.generator import GroundedGenerator

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".rag_cache"
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Hybrid RAG Engine", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading cached Hybrid RAG index & models...")
def load_engine():
    retriever = HybridRetriever(data_dir=DATA_DIR, cache_dir=CACHE_DIR)
    generator = GroundedGenerator()
    return retriever, generator


def render_inspector(hits: list[dict]):
    with st.expander("Retrieval Inspector (Dense / BM25 / RRF / Rerank)"):
        for rank, item in enumerate(hits, start=1):
            c = item["chunk"]
            st.markdown(
                f"**#{rank} — `{c['source']}`** (Pages `{c['pages']}`, Chunk `{c['chunk_id']}`)  \n"
                f"Rerank: `{item['rerank_score']:+.2f}` | RRF: `#{item['rrf_rank']}` "
                f"| Dense: `#{item['dense_rank']}` | Sparse: `#{item['sparse_rank']}`"
            )
            st.caption(c["text"][:350] + "...")
            if rank < len(hits):
                st.divider()


# --- Sidebar: Engine Controls & Corpus Management ---
with st.sidebar:
    st.header("Engine Controls")
    retriever, generator = load_engine()

    provider_names = [p["name"] for p in generator.providers]
    selected_provider = st.selectbox(
        "Primary LLM Provider",
        options=provider_names,
        help="Automatically fails over to the remaining configured providers if this one hits a rate limit or error.",
    )
    top_k = st.slider("Top-K Chunks to LLM", min_value=2, max_value=6, value=4)
    min_score = st.slider(
        "Confidence Gate (Min Rerank Score)",
        min_value=-12.0,
        max_value=2.0,
        value=-9.5,
        step=0.5,
    )
    generator.min_rerank_score = min_score

    st.divider()
    st.subheader("Upload New PDF")
    uploaded_file = st.file_uploader("Add a PDF to data/", type=["pdf"])
    if uploaded_file is not None:
        save_path = DATA_DIR / uploaded_file.name
        if not save_path.exists():
            save_path.write_bytes(uploaded_file.getbuffer())
            st.cache_resource.clear()
            st.success(f"Added {uploaded_file.name}! Re-indexing...")
            st.rerun()
        else:
            st.info(f"{uploaded_file.name} is already indexed.")

    st.divider()
    pdf_names = sorted({c["source"] for c in retriever.chunks})
    st.subheader(f"Indexed Corpus ({len(pdf_names)} PDFs)")
    st.caption(f"Total chunks indexed: **{len(retriever.chunks)}**")
    for name in pdf_names:
        count = sum(1 for c in retriever.chunks if c["source"] == name)
        st.markdown(f"- `{name}` ({count} chunks)")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Chat Interface ---
st.title("Hybrid RAG Engine (From Scratch)")
st.caption(
    "Dense (BGE-small) + Sparse (BM25) → Reciprocal Rank Fusion → "
    "Cross-Encoder Reranker → Multi-Provider Grounded LLM"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            m = msg["meta"]
            st.caption(f"Retrieve: {m['t_ret']:.0f} ms | Generate: {m['t_gen']:.0f} ms | {m['status']}")
            render_inspector(m["hits"])

if query := st.chat_input("Ask a question across your indexed PDFs..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching & reranking..."):
            t0 = time.perf_counter()
            hits = retriever.search(query, top_k=top_k)
            t_ret = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            answer, llm_called, provider_used = generator.generate(
                query, hits, preferred_provider=selected_provider
            )
            t_gen = (time.perf_counter() - t1) * 1000

        if llm_called:
            status = f"Provider: {provider_used}"
        elif provider_used == "Confidence Gate":
            status = "Confidence Gate blocked LLM (0 ms API cost)"
        else:
            status = f"Generation failed ({provider_used})"

        st.markdown(answer)
        st.caption(f"Retrieve: {t_ret:.0f} ms | Generate: {t_gen:.0f} ms | {status}")
        render_inspector(hits)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": {"t_ret": t_ret, "t_gen": t_gen, "status": status, "hits": hits},
            }
        )