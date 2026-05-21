from fastapi import FastAPI, WebSocket
from src.agents.supervisor import supervise
from src.memory import working
import uuid
 
app = FastAPI()
 
@app.websocket("/chat")
async def chat_ws(ws: WebSocket):
    await ws.accept()
    session_id = str(uuid.uuid4())
    user_id    = ws.query_params.get("user_id", "anonymous")
 
    while True:
        question = await ws.receive_text()
        working.append(session_id, "user", question)
 
        # supervise() reads working memory internally
        answer = supervise(question, session_id=session_id, user_id=user_id)
 
        working.append(session_id, "assistant", answer)
        await ws.send_text(answer)
