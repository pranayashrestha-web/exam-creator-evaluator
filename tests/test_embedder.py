import math
from unittest.mock import patch

import faiss
import numpy as np

from src.embeddings.embedder import (
    BGE_QUERY_INSTRUCTION,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    clear_embedding_model_cache,
    embed_query,
    embed_texts,
    get_device,
    get_embedding_model,
)


class MockEmbeddingModel:
    """Lightweight fake embedding model for fast unit tests."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION, fill_value: float = 0.01):
        self.dimension = dimension
        self.fill_value = fill_value
        self.last_documents: list[str] | None = None
        self.last_query: str | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.last_documents = texts
        return [
            [self.fill_value + (i * 0.0001) for _ in range(self.dimension)]
            for i in range(len(texts))
        ]

    def embed_query(self, text: str) -> list[float]:
        self.last_query = text
        return [self.fill_value for _ in range(self.dimension)]


def _assert_raises_value_error(func, *args, **kwargs):
    """Helper to verify that calling a function raises ValueError."""
    try:
        func(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(
        f"Expected ValueError for args={args}, kwargs={kwargs}, but no error was raised."
    )


def _assert_valid_vector(vector: list[float]):
    assert len(vector) == EMBEDDING_DIMENSION
    assert all(isinstance(val, float) and math.isfinite(val) for val in vector)


def test_model_caching_and_bge_configuration():
    clear_embedding_model_cache()
    with patch("src.embeddings.embedder.HuggingFaceEmbeddings") as mock_cls:
        mock_cls.return_value = MockEmbeddingModel()

        first = get_embedding_model()
        second = get_embedding_model()

        assert first is second
        assert mock_cls.call_count == 1

        kwargs = mock_cls.call_args.kwargs
        assert kwargs["model_name"] == DEFAULT_EMBEDDING_MODEL
        assert kwargs["model_kwargs"]["device"] in ("mps", "cpu")
        assert kwargs["encode_kwargs"]["normalize_embeddings"] is True
        assert "prompt" not in kwargs["encode_kwargs"]
        assert kwargs["query_encode_kwargs"]["normalize_embeddings"] is True
        assert kwargs["query_encode_kwargs"]["prompt"] == BGE_QUERY_INSTRUCTION

    clear_embedding_model_cache()
    print("Model caching and BGE configuration test passed!")


def test_embed_single_text_mocked():
    mock_model = MockEmbeddingModel()
    vectors = embed_texts(["Photosynthesis converts sunlight into energy."], embedding_model=mock_model)

    assert len(vectors) == 1
    _assert_valid_vector(vectors[0])
    assert mock_model.last_documents == ["Photosynthesis converts sunlight into energy."]

    print("Single text embedding test passed!")


def test_embed_multiple_texts_mocked():
    mock_model = MockEmbeddingModel()
    texts = [
        "Neural networks learn patterns from data.",
        "RAG combines retrieval with generation.",
        "FAISS supports fast similarity search.",
    ]

    vectors = embed_texts(texts, embedding_model=mock_model)

    assert len(vectors) == 3
    for vec in vectors:
        _assert_valid_vector(vec)

    # Confirm the returned format converts cleanly for FAISS.
    matrix = np.asarray(vectors, dtype=np.float32)
    assert matrix.shape == (3, EMBEDDING_DIMENSION)
    assert np.isfinite(matrix).all()

    print("Multiple texts embedding test passed!")


def test_embed_query_mocked():
    mock_model = MockEmbeddingModel()
    vector = embed_query("How does RAG ground answers?", embedding_model=mock_model)

    _assert_valid_vector(vector)
    assert mock_model.last_query == "How does RAG ground answers?"

    print("Query embedding test passed!")


def test_empty_and_invalid_input_validation():
    mock_model = MockEmbeddingModel()

    # Empty and invalid document lists
    _assert_raises_value_error(embed_texts, [], embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, [""], embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, ["   \n\t  "], embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, ["Valid chunk", ""], embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, "Single string instead of list", embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, [123], embedding_model=mock_model)
    _assert_raises_value_error(embed_texts, None, embedding_model=mock_model)

    # Empty and invalid queries
    _assert_raises_value_error(embed_query, "", embedding_model=mock_model)
    _assert_raises_value_error(embed_query, "   ", embedding_model=mock_model)
    _assert_raises_value_error(embed_query, None, embedding_model=mock_model)
    _assert_raises_value_error(embed_query, 42, embedding_model=mock_model)

    print("Empty and invalid input validation test passed!")


def test_dimension_and_finiteness_validation():
    wrong_dim_model = MockEmbeddingModel(dimension=384)
    _assert_raises_value_error(embed_texts, ["Test text"], embedding_model=wrong_dim_model)
    _assert_raises_value_error(embed_query, "Test query", embedding_model=wrong_dim_model)

    nan_model = MockEmbeddingModel(fill_value=float("nan"))
    _assert_raises_value_error(embed_texts, ["Test text"], embedding_model=nan_model)
    _assert_raises_value_error(embed_query, "Test query", embedding_model=nan_model)

    inf_model = MockEmbeddingModel(fill_value=float("inf"))
    _assert_raises_value_error(embed_query, "Test query", embedding_model=inf_model)

    print("Dimension and finiteness validation test passed!")


def test_real_model_integration():
    clear_embedding_model_cache()
    device = get_device()
    print(f"Running real BGE integration test on device: {device}")

    model_first = get_embedding_model()
    model_second = get_embedding_model()
    assert model_first is model_second

    passages = [
        "Mitochondria generate most of the cell's supply of ATP, used as chemical energy.",
        "The Treaty of Versailles ended World War I between Germany and the Allied Powers.",
    ]
    doc_vectors = embed_texts(passages)
    query_vector = embed_query("What part of the cell produces ATP energy?")

    assert len(doc_vectors) == 2
    for vec in doc_vectors:
        _assert_valid_vector(vec)
    _assert_valid_vector(query_vector)

    # Verify embeddings are normalized (unit length ~ 1.0) and FAISS-ready.
    doc_matrix = np.asarray(doc_vectors, dtype=np.float32)
    query_matrix = np.asarray([query_vector], dtype=np.float32)
    assert np.allclose(np.linalg.norm(doc_matrix, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(query_matrix, axis=1), 1.0, atol=1e-4)

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(doc_matrix)
    scores, indices = index.search(query_matrix, k=2)

    assert indices[0][0] == 0, f"Expected biology passage first, got indices={indices}"
    assert np.isfinite(scores).all()

    print(
        f"Real BGE integration test passed! "
        f"(device={device}, top_index={indices[0][0]}, top_score={scores[0][0]:.4f})"
    )


if __name__ == "__main__":
    test_model_caching_and_bge_configuration()
    test_embed_single_text_mocked()
    test_embed_multiple_texts_mocked()
    test_embed_query_mocked()
    test_empty_and_invalid_input_validation()
    test_dimension_and_finiteness_validation()
    test_real_model_integration()
    print("All embedder tests passed!")
