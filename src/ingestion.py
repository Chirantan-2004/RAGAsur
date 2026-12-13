import re
from pathlib import Path
import pymupdf


def load_pdf_sentences(pdf_path: Path) -> list[dict]:
    """Extract cleaned sentences from one PDF while preserving filename and page numbers."""
    sentences = []
    ref_heading = re.compile(r"(?:^|\n)\s*(?:REFERENCES|References)\s*(?:\n|$)")

    with pymupdf.open(str(pdf_path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            if not raw_text.strip():
                continue

            stop_here = False
            match = ref_heading.search(raw_text)
            if match:
                raw_text = raw_text[: match.start()]
                stop_here = True

            text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw_text)
            text = re.sub(r"\s+", " ", text).strip()

            if text:
                for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text):
                    s = s.strip()
                    if s:
                        sentences.append({"source": pdf_path.name, "page": page_num, "text": s})

            if stop_here:
                break

    return sentences


def chunk_sentences(
    sentences: list[dict],
    start_chunk_id: int = 0,
    max_words: int = 250,
    overlap_sentences: int = 2,
) -> list[dict]:
    """Group complete sentences into overlapping chunks with source + page metadata."""
    chunks = []
    current_sents = []
    current_words = 0
    chunk_id = start_chunk_id

    for sent in sentences:
        sent_words = len(sent["text"].split())

        if current_sents and (current_words + sent_words > max_words):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": current_sents[0]["source"],
                    "pages": sorted(set(s["page"] for s in current_sents)),
                    "text": " ".join(s["text"] for s in current_sents),
                }
            )
            chunk_id += 1
            current_sents = current_sents[-overlap_sentences:] if overlap_sentences > 0 else []
            current_words = sum(len(s["text"].split()) for s in current_sents)

        current_sents.append(sent)
        current_words += sent_words

    if current_sents:
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source": current_sents[0]["source"],
                "pages": sorted(set(s["page"] for s in current_sents)),
                "text": " ".join(s["text"] for s in current_sents),
            }
        )

    return chunks


def ingest_folder(
    data_dir: Path,
    max_words: int = 250,
    overlap_sentences: int = 2,
) -> list[dict]:
    """Parse and chunk all PDFs inside data_dir with globally unique chunk IDs."""
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    all_chunks = []
    for pdf_path in pdf_files:
        sentences = load_pdf_sentences(pdf_path)
        pdf_chunks = chunk_sentences(
            sentences,
            start_chunk_id=len(all_chunks),
            max_words=max_words,
            overlap_sentences=overlap_sentences,
        )
        all_chunks.extend(pdf_chunks)
        print(f"  [Ingested] {pdf_path.name}: {len(pdf_chunks)} chunks")

    return all_chunks