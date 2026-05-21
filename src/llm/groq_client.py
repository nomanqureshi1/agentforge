import hashlib, json
import redis
from groq import Groq
from src.config import settings
 
groq = Groq(api_key=settings.groq_api_key)
cache = redis.from_url(settings.redis_url)
 
def _cache_key(messages: list[dict], model: str, temperature: float) -> str:
    blob = json.dumps({"m": messages, "model": model, "t": temperature},
                      sort_keys=True).encode()
    return "llm:" + hashlib.sha256(blob).hexdigest()
 
def chat(messages: list[dict],
         model: str | None = None,
         temperature: float = 0.0,
         use_cache: bool = True) -> str:
    model = model or settings.groq_model
 
    if use_cache and temperature == 0.0:
        if (cached := cache.get(_cache_key(messages, model, temperature))):
            return cached.decode()
 
    resp = groq.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    out = resp.choices[0].message.content
 
    if use_cache and temperature == 0.0:
        cache.setex(_cache_key(messages, model, temperature), 86400, out)
    return out
