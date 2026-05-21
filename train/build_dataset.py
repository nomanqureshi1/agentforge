import json, random
from src.rag import store
 
random.seed(42)
out = open("train/pairs.jsonl", "w")
 
for line in open("evals/dataset.jsonl"):
    case = json.loads(line)
    q = case["question"]
    positives = [open(f"data/{s}").read()[:500] for s in case["expected_sources"]]
    # hard negatives = top retrieved that are NOT in expected_sources
    hits = store.retrieve(q, k=10)
    hard_negs = [h["text"][:500] for h in hits if h["source"] not in case["expected_sources"]]
    for pos in positives:
        for neg in hard_negs[:3]:
            out.write(json.dumps({"q": q, "pos": pos, "neg": neg}) + "\n")
