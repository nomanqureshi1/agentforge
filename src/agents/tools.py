from datetime import datetime, timezone
from src.rag import store
 
def search_documents(query: str, k: int = 5) -> list[dict]:
    """Search the document knowledge base. Returns up to k passages."""
    hits = store.retrieve(query, k=k)
    return [{"text": h["text"][:600], "source": h["source"], "score": h["score"]}
            for h in hits]
 
def now_utc() -> str:
    """Current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()
 
TOOLS = {
    "search_documents": search_documents,
    "now_utc":          now_utc,
}
