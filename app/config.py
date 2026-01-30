"""
Konfigurasi aplikasi terpusat.
Menggunakan pydantic_settings agar otomatis baca dari .env
"""
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    """Semua konfigurasi di-load dari environment variables / .env"""
    
    # Groq API (LLM)
    GROQ_API_KEY: str 
    
    # Qdrant Connection
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    COLLECTION_NAME: str = "pdf_knowledge"
    
    # Model Settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL: str = "llama-3.3-70b-versatile"  # pilihan: mixtral-8x7b-32768, gemma-7b-it
    
    # PDF Processing
    CHUNK_SIZE: int = 500      # Karakter per chunk
    CHUNK_OVERLAP: int = 50    # Overlap antar chunk biar konteks enggak putus
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Singleton pattern - hanya bikin 1 instance settings
@lru_cache()
def get_settings():
    return Settings()