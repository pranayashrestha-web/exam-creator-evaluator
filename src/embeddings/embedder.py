from functools import lru_cache
import math
import os

from langchain_huggingface import HuggingFaceEmbeddings
import torch


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIMENSION = 768

# Official retrieval query instruction for BGE v1.5 models.
# Applied only to queries; passages/documents are embedded without a prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def get_device() -> str:
    """Return 'mps' when Apple Metal GPU is available, otherwise 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load_embedding_model(model_name: str, device: str) -> HuggingFaceEmbeddings:
    """Load and cache a HuggingFaceEmbeddings model instance."""
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,
            },
            query_encode_kwargs={
                "normalize_embeddings": True,
                "prompt": BGE_QUERY_INSTRUCTION,
            },
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load embedding model '{model_name}' on device '{device}': {exc}"
        ) from exc


def get_embedding_model(
    model_name: str | None = None,
    device: str | None = None,
) -> HuggingFaceEmbeddings:
    """Return a cached local embedding model configured for BGE v1.5.

    Args:
        model_name: Optional Hugging Face model ID. Defaults to the
            EMBEDDING_MODEL environment variable or 'BAAI/bge-base-en-v1.5'.
        device: Optional device override ('mps' or 'cpu'). Auto-detects when None.

    Returns:
        Cached HuggingFaceEmbeddings instance compatible with LangChain and FAISS.
    """
    resolved_model_name = (
        model_name if model_name is not None else os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    if not isinstance(resolved_model_name, str) or not resolved_model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    resolved_device = device if device is not None else get_device()
    if not isinstance(resolved_device, str) or not resolved_device.strip():
        raise ValueError("device must be a non-empty string.")

    return _load_embedding_model(resolved_model_name.strip(), resolved_device.strip())


def clear_embedding_model_cache() -> None:
    """Clear the cached embedding model instances."""
    _load_embedding_model.cache_clear()


def _validate_text(value: object, label: str = "Text") -> str:
    """Validate that a single input is a non-empty string."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{label} cannot be empty or whitespace only.")
    return value


def _validate_vector(vector: list[float], label: str = "Embedding") -> list[float]:
    """Validate vector dimension (768), numeric types, and finiteness.

    Returns standard Python floats, which work directly with LangChain's FAISS
    wrapper and convert cleanly to numpy float32 arrays for raw FAISS indexes.
    """
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"{label} dimension mismatch: expected {EMBEDDING_DIMENSION}, got {len(vector)}."
        )

    cleaned: list[float] = []
    for idx, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{label} contains non-numeric value at index {idx}: {value!r}."
            )
        float_value = float(value)
        if not math.isfinite(float_value):
            raise ValueError(
                f"{label} contains non-finite value at index {idx}: {value!r}."
            )
        cleaned.append(float_value)

    return cleaned


def embed_texts(
    texts: list[str],
    embedding_model: HuggingFaceEmbeddings | None = None,
) -> list[list[float]]:
    """Embed one or more document text chunks into 768-dimensional float vectors.

    Documents are embedded without the BGE query instruction prefix, and vectors
    are normalized for cosine similarity / inner-product search in FAISS.

    Args:
        texts: Non-empty list or tuple of non-empty text strings.
        embedding_model: Optional pre-loaded embedding model (useful for testing).

    Returns:
        List of 768-dimensional vectors containing finite floats.
    """
    if not isinstance(texts, (list, tuple)):
        raise ValueError(
            f"texts must be a list or tuple of strings, got {type(texts).__name__}."
        )
    if not texts:
        raise ValueError("texts cannot be empty.")

    validated_texts = [
        _validate_text(text, label=f"Text at index {idx}")
        for idx, text in enumerate(texts)
    ]

    model = embedding_model if embedding_model is not None else get_embedding_model()
    raw_embeddings = model.embed_documents(validated_texts)

    if len(raw_embeddings) != len(validated_texts):
        raise ValueError(
            f"Expected {len(validated_texts)} embeddings, got {len(raw_embeddings)}."
        )

    return [
        _validate_vector(vector, label=f"Embedding at index {idx}")
        for idx, vector in enumerate(raw_embeddings)
    ]


def embed_query(
    query: str,
    embedding_model: HuggingFaceEmbeddings | None = None,
) -> list[float]:
    """Embed a single search query into a 768-dimensional float vector.

    When using the default cached model from get_embedding_model(), the BGE v1.5
    query instruction prefix is automatically applied via query_encode_kwargs.

    Args:
        query: Non-empty query string.
        embedding_model: Optional pre-loaded embedding model (useful for testing).

    Returns:
        A 768-dimensional vector containing finite floats.
    """
    validated_query = _validate_text(query, label="Query")

    model = embedding_model if embedding_model is not None else get_embedding_model()
    raw_embedding = model.embed_query(validated_query)

    return _validate_vector(raw_embedding, label="Query embedding")
