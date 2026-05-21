import json, sys
from src.agents.supervisor import supervise
from src.llm.groq_client import chat
 
JUDGE = """You evaluate whether an ANSWER is supported by the given SOURCES.
Reply with JSON: {"faithful": true|false, "reason": "..."}.
Be strict: any claim not directly supported by SOURCES means false."""
 
def judge(answer: str, sources: list[str]) -> dict:
    return json.loads(chat([
        {"role": "system", "content": JUDGE},
        {"role": "user", "content": f"SOURCES:\n{sources}\n\nANSWER:\n{answer}"},
    ], temperature=0.0))
 
def run_evals(path: str = "evals/dataset.jsonl") -> dict:
    passed = total = 0
    for line in open(path):
        case = json.loads(line)
        answer, sources = supervise(case["question"], return_sources=True)
        keyword_ok = all(k.lower() in answer.lower() for k in case["expected_keywords"])
        judge_ok   = judge(answer, sources)["faithful"]
        if keyword_ok and judge_ok:
            passed += 1
        total += 1
    return {"passed": passed, "total": total, "pass_rate": passed / total}
 
if __name__ == "__main__":
    result = run_evals()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["pass_rate"] >= 0.8 else 1)
