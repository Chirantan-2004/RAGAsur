import re
from pathlib import Path
import pymupdf


def load_pdf_sentences(pdf_path: str) -> list[dict]:
    """Extract cleaned sentences from a PDF while preserving each sentence's page number."""
    sentences = []

    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            # Default "text" mode respects multi-column layouts better than sort=True
            raw_text = page.get_text("text")

            # 1. Fix hyphenated words split across line breaks (e.g. "atten-\ntion" -> "attention")
            text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw_text)

            # 2. Collapse erratic line breaks and multiple spaces
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue

            # 3. Stop indexing once the bibliography/references section begins
            if re.search(r"\bReferences\b", text, flags=re.IGNORECASE):
                text = re.split(
                    r"\bReferences\b", text, maxsplit=1, flags=re.IGNORECASE
                )[0].strip()
                if text:
                    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text):
                        if s.strip():
                            sentences.append({"page": page_num, "text": s.strip()})
                break  # Exit the page loop after processing the main content

            # 4. Split into sentences on punctuation followed by whitespace and a capital/number
            page_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)

            for s in page_sentences:
                s = s.strip()
                if s:
                    sentences.append({"page": page_num, "text": s})

    return sentences


def chunk_sentences(
    sentences: list[dict],
    max_words: int = 250,
    overlap_sentences: int = 2,
) -> list[dict]:
    """Group complete sentences into chunks with sentence-level overlap across pages."""
    chunks = []
    current_sents = []
    current_words = 0
    chunk_id = 0

    for sent in sentences:
        sent_word_count = len(sent["text"].split())

        # If adding this sentence exceeds the budget, save the current chunk first
        if current_sents and (current_words + sent_word_count > max_words):
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "pages": sorted(set(s["page"] for s in current_sents)),
                    "text": " ".join(s["text"] for s in current_sents),
                }
            )
            chunk_id += 1

            # Carry over the last N complete sentences as overlap for the next chunk
            current_sents = current_sents[-overlap_sentences:] if overlap_sentences > 0 else []
            current_words = sum(len(s["text"].split()) for s in current_sents)

        current_sents.append(sent)
        current_words += sent_word_count

    # Save any remaining sentences as the final chunk
    if current_sents:
        chunks.append(
            {
                "chunk_id": chunk_id,
                "pages": sorted(set(s["page"] for s in current_sents)),
                "text": " ".join(s["text"] for s in current_sents),
            }
        )

    return chunks


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "AI_Ml_paper1.pdf"
    sentences = load_pdf_sentences(str(pdf_path))
    chunks = chunk_sentences(sentences, max_words=250, overlap_sentences=2)

    print(f"Extracted {len(sentences)} sentences -> Built {len(chunks)} chunks\n")
    for c in chunks[:3]:
        print(f"--- Chunk {c['chunk_id']} (Pages {c['pages']} | {len(c['text'].split())} words) ---")
        print(c["text"][:350], "...\n")