from pydantic import BaseModel

class AskRequest(BaseModel):
    question: str
    user_id: str = "anonymous"

class AskResponse(BaseModel):
    answer: str

class HealthResponse(BaseModel):
    status: str
