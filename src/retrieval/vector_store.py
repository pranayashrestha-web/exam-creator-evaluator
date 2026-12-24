import os
from pathlib import Path
import re

# Prevent macOS OpenMP runtime abort when torch and faiss-cpu bundle separate
# libomp.dylib copies (sentence_transformers sets this same default on import,
# but HuggingFaceEmbeddings imports sentence_transformers lazily).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.embeddings.embedder import get_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
DEFAULT_INDEX_NAME = "index"

_SAFE_INDEX_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_documents(documents: list[Document]) -> list[Document]:
    """Validate that input is a non-empty list/tuple of non-empty Documents."""
    if not isinstance(documents, (list, tuple)):
        raise ValueError(
            f"documents must be a list or tuple of Document objects, got {type(documents).__name__}."
        )
    if not documents:
        raise ValueError("documents cannot be empty.")

    validated: list[Document] = []
    for idx, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise ValueError(
                f"Item at index {idx} must be a LangChain Document, got {type(doc).__name__}."
            )
        if not isinstance(doc.page_content, str) or not doc.page_content.strip():
            raise ValueError(
                f"Document at index {idx} has empty or invalid page_content."
            )
        validated.append(doc)

    return validated


def _validate_vector_store(vector_store: FAISS) -> None:
    """Validate that the provided object is a LangChain FAISS vector store."""
    if not isinstance(vector_store, FAISS):
        raise ValueError(
            f"vector_store must be a FAISS instance, got {type(vector_store).__name__}."
        )


def _resolve_safe_store_path(
    store_path: str | Path | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
) -> tuple[Path, str]:
    """Validate and resolve a local vector store directory strictly inside data/vector_store/."""
    if not isinstance(index_name, str) or not _SAFE_INDEX_NAME_PATTERN.fullmatch(index_name):
        raise ValueError(
            "Invalid index_name. Use only letters, numbers, hyphens, and underscores."
        )

    base_dir = DEFAULT_VECTOR_STORE_DIR.resolve()
    if store_path is None:
        return base_dir, index_name

    if not isinstance(store_path, (str, Path)) or not str(store_path).strip():
        raise ValueError("store_path must be a non-empty path.")

    raw_path = Path(store_path)
    if ".." in raw_path.parts:
        raise ValueError(
            "Invalid store_path: parent directory traversal ('..') is not allowed."
        )

    candidate = (
        raw_path.resolve() if raw_path.is_absolute() else (base_dir / raw_path).resolve()
    )
    if not candidate.is_relative_to(base_dir):
        raise ValueError(
            f"Invalid store_path '{store_path}'. Path must stay inside '{base_dir}'."
        )

    return candidate, index_name


def build_vector_store(
    documents: list[Document],
    embedding_model: Embeddings | None = None,
) -> FAISS:
    """Build an in-memory FAISS vector store from LangChain Document chunks.

    Uses the cached BGE embedding model from src.embeddings.embedder by default.
    The BGE model handles unprefixed document embeddings and query instruction
    prefixes internally, so no duplicate prefix is added here.

    Args:
        documents: Non-empty list of LangChain Document chunks with metadata.
        embedding_model: Optional pre-configured Embeddings instance (useful for tests).

    Returns:
        A LangChain FAISS vector store containing embeddings, text, and metadata.
    """
    validated_docs = _validate_documents(documents)
    model = embedding_model if embedding_model is not None else get_embedding_model()

    return FAISS.from_documents(validated_docs, model)


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    top_k: int = 4,
) -> list[Document]:
    """Retrieve the top_k most relevant Document chunks for a query.

    Args:
        vector_store: A FAISS vector store created by build_vector_store or load_vector_store.
        query: Non-empty search query string.
        top_k: Number of top matching chunks to return (must be a positive integer).

    Returns:
        List of matching LangChain Document objects with preserved metadata.
    """
    _validate_vector_store(vector_store)

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    return vector_store.similarity_search(query, k=top_k)


def save_vector_store(
    vector_store: FAISS,
    store_path: str | Path | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
) -> Path:
    """Save a FAISS vector store locally under data/vector_store/.

    Writes '<index_name>.faiss' (vectors and index) and '<index_name>.pkl'
    (document text and metadata mapping).

    Args:
        vector_store: FAISS vector store to save.
        store_path: Optional subdirectory inside data/vector_store/. Defaults to
            data/vector_store/ itself.
        index_name: Safe base filename for the index files (default: 'index').

    Returns:
        The resolved directory Path where the index files were saved.
    """
    _validate_vector_store(vector_store)
    target_dir, safe_name = _resolve_safe_store_path(store_path, index_name)

    target_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_dir), index_name=safe_name)

    return target_dir


def load_vector_store(
    store_path: str | Path | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
    embedding_model: Embeddings | None = None,
) -> FAISS:
    """Load a previously saved local FAISS vector store from data/vector_store/.

    Args:
        store_path: Optional subdirectory inside data/vector_store/. Defaults to
            data/vector_store/ itself.
        index_name: Safe base filename for the index files (default: 'index').
        embedding_model: Optional Embeddings instance. Defaults to get_embedding_model().

    Returns:
        The loaded LangChain FAISS vector store.

    Raises:
        FileNotFoundError: If the directory or required index files do not exist.
        ValueError: If store_path or index_name is invalid or unsafe.
        RuntimeError: If loading the index files fails.
    """
    target_dir, safe_name = _resolve_safe_store_path(store_path, index_name)

    faiss_file = target_dir / f"{safe_name}.faiss"
    metadata_file = target_dir / f"{safe_name}.pkl"

    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(
            f"Vector store directory not found: '{target_dir}'."
        )
    if not faiss_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            f"Saved FAISS index files not found in '{target_dir}'. "
            f"Expected '{faiss_file.name}' and '{metadata_file.name}'."
        )

    model = embedding_model if embedding_model is not None else get_embedding_model()

    try:
        # LangChain requires allow_dangerous_deserialization=True to unpickle
        # the docstore metadata file (.pkl). Only load locally created indexes.
        return FAISS.load_local(
            str(target_dir),
            embeddings=model,
            index_name=safe_name,
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load FAISS vector store from '{target_dir}': {exc}"
        ) from exc
