import sys, uuid, pathlib
from src.rag import chunker, embedder, store
 
def ingest_folder(folder: str) -> None:
    store.ensure_collection()
    for path in pathlib.Path(folder).glob("**/*.txt"):
        text = path.read_text(encoding="utf-8")
        chunks = chunker.chunk_text(text, source=str(path))
        vectors = embedder.embed([c.text for c in chunks])
        points = [
            {"id": str(uuid.uuid4()),
             "vector": v,
             "payload": {"text": c.text, "source": c.source, "chunk_idx": c.chunk_idx}}
            for c, v in zip(chunks, vectors)
        ]
        store.upsert(points)
        print(f"  ingested {len(chunks)} chunks from {path.name}")
 
if __name__ == "__main__":
    ingest_folder(sys.argv[1])
