from fastapi import FastAPI
from pydantic import BaseModel
from src.agents.react import run
 
app = FastAPI(title="AgentForge")
 
class AskIn(BaseModel):
    question: str
 
@app.post("/ask")
def ask(body: AskIn) -> dict:
    return {"answer": run(body.question)}
