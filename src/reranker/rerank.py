# src/rag/rerank.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
 
tok = AutoTokenizer.from_pretrained("models/reranker")
model = AutoModelForSequenceClassification.from_pretrained("models/reranker").eval()
 
@torch.no_grad()
def rerank(query: str, passages: list[dict], top_k: int = 5) -> list[dict]:
    pairs = [(query, p["text"]) for p in passages]
    enc = tok([q for q, _ in pairs], [t for _, t in pairs],
              padding=True, truncation=True, max_length=256, return_tensors="pt")
    scores = model(**enc).logits.squeeze(-1).tolist()
    ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
    return [p for p, _ in ranked[:top_k]]
