import os
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB = os.getenv("MONGODB_DB", "assistant_db")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1")

DEFAULT_ASSISTANT_ROLE = os.getenv("DEFAULT_ASSISTANT_ROLE", "Assistant")

if not MONGODB_URI:
    raise RuntimeError("Missing MONGODB_URI in .env")
