from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rag import embedder
from src.config import settings
 
COLLECTION = "documents"
client = QdrantClient(url=settings.qdrant_url)
 
def ensure_collection() -> None:
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION in existing:
        return
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=qm.VectorParams(
            size=settings.embed_dim,
            distance=qm.Distance.COSINE,
        ),
    )
 
def upsert(points: list[dict]) -> None:
    """points = [{id, vector, payload}, ...]"""
    client.upsert(
        collection_name=COLLECTION,
        points=[qm.PointStruct(**p) for p in points],
    )
 
def search(query_vector: list[float], k: int = 5) -> list[dict]:
    hits = client.search(
        collection_name=COLLECTION,
        query_vector=query_vector,
        limit=k,
    )
    return [{"score": h.score, **h.payload} for h in hits]



def retrieve(question: str, k: int = 5) -> list[dict]:
    [vec] = embedder.embed([question])
    return search(vec, k=k)
