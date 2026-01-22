from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "RAG-ATS"
    cors_allow_origins: str = "http://localhost:3000,http://172.20.96.1:3000"
    storage_dir: str = "app/storage"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Optional local LLM via Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

settings = Settings()
