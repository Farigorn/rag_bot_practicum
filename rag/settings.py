import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "warhammer_rag_knowledge")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "intfloat/multilingual-e5-small",
)
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
CHUNKS_FILE = BASE_DIR / "chunks.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://192.168.0.108:11434").rstrip("/")
OLLAMA_GENERATE_URL = f"{OLLAMA_URL}/api/generate"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_SECURITY_ENABLED = os.getenv("RAG_SECURITY_ENABLED", "true").lower() not in {
    "0",
    "false",
    "no",
    "off",
}
SYSTEM_PROMPT = (
    "Ты ассистент для RAG-системы. "
    "Отвечай только на основе найденного контекста. "
    "Если в контексте нет ответа, честно скажи, что данных недостаточно."
)

FEW_SHOT_EXAMPLES = [
    {
        "question": "Кто такой Аврелиан Первый?",
        "answer": (
            "Аврелиан Первый, также известный как Повелитель Человечества "
            "и Бог-Аврелиан, является основателем и правителем Доминиона. "
            "Для большинства людей он считается богом, восседающим на "
            "Золотом Троне Элириона."
        ),
    },
    {
        "question": "Кто такие Ген-Владыки?",
        "answer": (
            "Ген-Владыки - генетические сыновья Аврелиана, полубоги, "
            "которые возглавили его армии завоевания во время Великого "
            "крестового похода."
        ),
    },
]
