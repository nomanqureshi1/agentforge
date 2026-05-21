from src.agents.react import run as react_run
 
RESEARCHER_PROMPT = """You are a research specialist. Use search_documents to find
evidence in the knowledge base. Always cite sources. Be concise — facts only."""
 
ANALYST_PROMPT = """You are an analyst. You receive research findings from another
agent and turn them into a clear, structured answer with reasoning. You do not
re-search; trust the input you receive."""
 
def researcher(question: str) -> str:
    return react_run(question, system_prompt=RESEARCHER_PROMPT,
                     allowed_tools=["search_documents"])
 
def analyst(question: str, research: str) -> str:
    prompt = f"Question: {question}\n\nResearch findings:\n{research}"
    return react_run(prompt, system_prompt=ANALYST_PROMPT, allowed_tools=[])
