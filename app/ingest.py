import hashlib
from pathlib import Path
from pypdf import PdfReader
from app.config import (
    KNOWLEDGE_BASE_DIR, CHUNK_SIZE, CHUNK_OVERLAP, MAX_FILE_SIZE_MB
)
from app.embeddings import embed_texts
from app.llm import AgentError
from app.vector_store import (
    initialize_database, replace_source_chunks, remove_sources_not_in, count_chunks
)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

def read_document(path):
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".pdf":
        try:
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise AgentError(f"Could not read PDF '{path.name}': {exc}")
    raise AgentError(f"Unsupported file type: {path.name}")

def split_into_chunks(text):
    text = " ".join(text.split())
    if not text:
        return []
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise AgentError("Invalid chunk settings. Check CHUNK_SIZE and CHUNK_OVERLAP in .env.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks

def ingest_documents():
    KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
    initialize_database()
    paths = sorted(
        p for p in KNOWLEDGE_BASE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    successfully_ingested_sources = set()
    processed_files = 0
    for path in paths:
        relative_source = path.relative_to(KNOWLEDGE_BASE_DIR).as_posix()
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            print(f"Skipped {relative_source}: exceeds {MAX_FILE_SIZE_MB} MB limit.")
            continue
        raw_text = read_document(path)
        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        chunks = split_into_chunks(raw_text)
        if not chunks:
            print(f"Skipped {relative_source}: no extractable text.")
            continue
        vectors = embed_texts(chunks)
        records = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            chunk_id = hashlib.sha256(
                f"{relative_source}:{content_hash}:{index}".encode("utf-8")
            ).hexdigest()
            records.append({
                "chunk_id": chunk_id,
                "text": chunk,
                "embedding": vector,
            })
        replace_source_chunks(relative_source, content_hash, records)
        successfully_ingested_sources.add(relative_source)
        processed_files += 1
        print(f"Ingested {relative_source}: {len(records)} chunks.")
    # Remove stale entries for deleted, empty, unsupported-by-content, or oversized files.
    remove_sources_not_in(successfully_ingested_sources)
    print(
        f"\nIngestion complete. Processed {processed_files} file(s); "
        f"{count_chunks()} chunk(s) currently stored."
    )

if __name__ == "__main__":
    try:
        ingest_documents()
    except AgentError as exc:
        raise SystemExit(f"Ingestion failed: {exc}")
