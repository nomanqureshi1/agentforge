import json
from src.llm.groq_client import chat
from src.agents.specialists import researcher, analyst
 
ROUTER_SYSTEM = """You are a router. Given a user question, output JSON:
  {"plan": ["researcher"]}              for factual lookups
  {"plan": ["researcher", "analyst"]}   for analysis or comparison questions
  {"plan": []}                          for chit-chat — answer directly
Output JSON only."""
 
def supervise(question: str) -> str:
    routing = json.loads(chat(
        [{"role": "system", "content": ROUTER_SYSTEM},
         {"role": "user",   "content": question}],
        temperature=0.0,
    ))
    plan = routing["plan"]
 
    if not plan:                       # chit-chat path
        return chat([{"role": "user", "content": question}])
 
    research = researcher(question)
    if "analyst" in plan:
        return analyst(question, research)
    return research
