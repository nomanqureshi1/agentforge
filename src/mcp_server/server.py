from mcp.server.fastmcp import FastMCP
from src.rag import store
from datetime import datetime, timezone
 
mcp = FastMCP("agentforge-tools")
 
@mcp.tool()
def search_documents(query: str, k: int = 5) -> list[dict]:
    """Search internal documents and return up to k passages."""
    hits = store.retrieve(query, k=k)
    return [{"text": h["text"][:600], "source": h["source"], "score": h["score"]}
            for h in hits]
 
@mcp.tool()
def now_utc() -> str:
    """Return current UTC time in ISO 8601."""
    return datetime.now(timezone.utc).isoformat()
 
if __name__ == "__main__":
    # stdio transport is simplest for local dev
    mcp.run(transport="stdio")
