import json
from src.llm.groq_client import chat
from src.agents.tools import TOOLS
 
SYSTEM = """You are a helpful assistant with access to tools.
 
On each step you respond with JSON exactly in this shape:
  {"thought": "...", "action": {"tool": "...", "args": {...}}}
or, when you have enough information:
  {"thought": "...", "final_answer": "..."}
 
Available tools:
- search_documents(query: str, k: int = 5): search internal docs
- now_utc(): current UTC timestamp
 
Always cite the source field from search_documents in your final answer."""
 
def run(question: str, max_steps: int = 6) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": question},
    ]
    for step in range(max_steps):
        raw = chat(messages, temperature=0.0)
        try:
            decision = json.loads(raw)
        except json.JSONDecodeError:
            return f"[parse error] {raw}"
 
        if "final_answer" in decision:
            return decision["final_answer"]
 
        action = decision["action"]
        tool_fn = TOOLS.get(action["tool"])
        observation = tool_fn(**action["args"]) if tool_fn \
                      else {"error": f"unknown tool {action['tool']}"}
 
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user",
                         "content": f"Observation: {json.dumps(observation)[:2000]}"})
    return "[max steps reached]"
