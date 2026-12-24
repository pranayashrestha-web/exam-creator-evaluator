"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# Load local .env file if present without overriding already-set shell variables.
load_dotenv(dotenv_path=ENV_FILE, override=False)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

_PLACEHOLDER_KEYS = {
    "your_gemini_api_key_here",
    "your_api_key_here",
}
_PLACEHOLDER_MODELS = {
    "your_selected_gemini_model",
}


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key without exposing it in errors or logs.

    Checks GEMINI_API_KEY first, then falls back to GOOGLE_API_KEY for
    compatibility with langchain-google-genai.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    cleaned = api_key.strip()

    if not cleaned or cleaned in _PLACEHOLDER_KEYS:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and set "
            "a valid GEMINI_API_KEY (or export it in your environment)."
        )

    return cleaned


def get_gemini_model() -> str:
    """Return the configured Gemini model name or the default current model."""
    configured = (os.getenv("GEMINI_MODEL") or "").strip()

    if not configured or configured in _PLACEHOLDER_MODELS:
        return DEFAULT_GEMINI_MODEL

    return configured


def get_embedding_model_name() -> str:
    """Return the configured local embedding model name."""
    configured = (os.getenv("EMBEDDING_MODEL") or "").strip()
    return configured or DEFAULT_EMBEDDING_MODEL
