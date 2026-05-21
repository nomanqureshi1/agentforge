import json, redis
 
r = redis.Redis(host="localhost", port=6379, decode_responses=True)
TTL_SECONDS = 60 * 60  # 1 hour of inactivity ends the session
 
def key(session_id: str) -> str:
    return f"session:{session_id}:turns"
 
def append(session_id: str, role: str, content: str) -> None:
    r.rpush(key(session_id), json.dumps({"role": role, "content": content}))
    r.expire(key(session_id), TTL_SECONDS)
 
def recent(session_id: str, n: int = 10) -> list[dict]:
    items = r.lrange(key(session_id), -n, -1)
    return [json.loads(i) for i in items]
