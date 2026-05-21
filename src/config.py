from pydantic import BaseSettings

class Settings(BaseSettings):
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    qudrat_url: str = "http://localhost:6333"
    redis_url: str = "redis://localhost:6379/0"
    DATABASE_URL: str 
    embed_model: str = "nomic-embed-text"
    
    class Config:
        env_file = ".env"
        
settings = Settings()