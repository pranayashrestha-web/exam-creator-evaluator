import math
from pathlib import Path
import tempfile
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.embeddings.embedder import get_embedding_model
import src.retrieval.vector_store as vector_store_module
from src.retrieval.vector_store import (
    build_vector_store,
    load_vector_store,
    retrieve_relevant_chunks,
    save_vector_store,
)


class FakeEmbeddings(Embeddings):
    """Fast deterministic keyword-based embeddings for unit testing FAISS."""

    _TOPICS = {
        0: ("cell", "atp", "mitochondria", "energy", "biology"),
        1: ("treaty", "versailles", "war", "history", "germany"),
        2: ("gravity", "force", "mass", "physics", "planet"),
        3: ("rag", "retrieval", "embedding", "vector", "faiss"),
    }

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = [0.01] * 4
        for idx, keywords in self._TOPICS.items():
            for keyword in keywords:
                if keyword in lowered:
                    vector[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _sample_documents() -> list[Document]:
    return [
        Document(
            page_content="Mitochondria produce ATP energy inside the cell.",
            metadata={"source": "chapter_mix.pdf", "page": 1, "file_type": "pdf"},
        ),
        Document(
            page_content="The Treaty of Versailles ended World War I in Germany.",
            metadata={"source": "chapter_mix.pdf", "page": 2, "file_type": "pdf"},
        ),
        Document(
            page_content="Gravity is a force proportional to mass between every planet.",
            metadata={"source": "chapter_mix.pdf", "page": 3, "file_type": "pdf"},
        ),
        Document(
            page_content="RAG combines vector retrieval with FAISS embedding search.",
            metadata={"source": "chapter_mix.pdf", "page": 4, "file_type": "pdf"},
        ),
    ]


def _assert_raises(expected_exc, func, *args, **kwargs):
    """Helper to verify that calling a function raises the expected exception."""
    try:
        func(*args, **kwargs)
    except expected_exc:
        return
    raise AssertionError(
        f"Expected {expected_exc.__name__} for args={args}, kwargs={kwargs}, "
        f"but no error was raised."
    )


def test_build_vector_store_from_multiple_documents():
    fake_embeddings = FakeEmbeddings()
    docs = _sample_documents()

    store = build_vector_store(docs, embedding_model=fake_embeddings)

    assert store.index.ntotal == len(docs)
    print(f"Build vector store test passed! ({store.index.ntotal} vectors indexed)")


def test_retrieve_relevant_chunks_and_metadata():
    fake_embeddings = FakeEmbeddings()
    docs = _sample_documents()
    store = build_vector_store(docs, embedding_model=fake_embeddings)

    results = retrieve_relevant_chunks(store, "Which part of the cell makes ATP?", top_k=2)

    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc in results)
    assert "Mitochondria" in results[0].page_content
    assert results[0].metadata == {"source": "chapter_mix.pdf", "page": 1, "file_type": "pdf"}

    history_results = retrieve_relevant_chunks(store, "Tell me about the Versailles treaty.", top_k=1)
    assert len(history_results) == 1
    assert "Treaty of Versailles" in history_results[0].page_content
    assert history_results[0].metadata["page"] == 2

    print("Retrieve relevant chunks and metadata preservation test passed!")


def test_top_k_behavior():
    fake_embeddings = FakeEmbeddings()
    docs = _sample_documents()
    store = build_vector_store(docs, embedding_model=fake_embeddings)

    assert len(retrieve_relevant_chunks(store, "RAG vector search", top_k=1)) == 1
    assert len(retrieve_relevant_chunks(store, "RAG vector search", top_k=3)) == 3
    assert len(retrieve_relevant_chunks(store, "RAG vector search")) == 4
    # Requesting more than available returns all stored documents cleanly.
    assert len(retrieve_relevant_chunks(store, "RAG vector search", top_k=10)) == 4

    print("top_k behavior test passed!")


def test_validation_errors():
    fake_embeddings = FakeEmbeddings()
    docs = _sample_documents()
    store = build_vector_store(docs, embedding_model=fake_embeddings)

    # Document validation
    _assert_raises(ValueError, build_vector_store, [], embedding_model=fake_embeddings)
    _assert_raises(ValueError, build_vector_store, "not a list", embedding_model=fake_embeddings)
    _assert_raises(ValueError, build_vector_store, ["plain string"], embedding_model=fake_embeddings)
    _assert_raises(
        ValueError,
        build_vector_store,
        [Document(page_content="   ", metadata={"source": "empty.txt"})],
        embedding_model=fake_embeddings,
    )

    # Query and top_k validation
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "")
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "   \n  ")
    _assert_raises(ValueError, retrieve_relevant_chunks, store, None)
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "valid query", top_k=0)
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "valid query", top_k=-2)
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "valid query", top_k=True)
    _assert_raises(ValueError, retrieve_relevant_chunks, store, "valid query", top_k=1.5)
    _assert_raises(ValueError, retrieve_relevant_chunks, None, "valid query")

    # Safe path validation
    _assert_raises(ValueError, save_vector_store, store, store_path="../escape")
    _assert_raises(ValueError, save_vector_store, store, store_path="/tmp/outside")
    _assert_raises(ValueError, save_vector_store, store, index_name="../bad_name")
    _assert_raises(ValueError, load_vector_store, store_path="../../etc")
    _assert_raises(ValueError, load_vector_store, index_name="sub/name")

    print("Validation and path safety tests passed!")


def test_save_and_load_vector_store():
    fake_embeddings = FakeEmbeddings()
    docs = _sample_documents()
    store = build_vector_store(docs, embedding_model=fake_embeddings)

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_path = Path(tmp_dir)
        with patch.object(vector_store_module, "DEFAULT_VECTOR_STORE_DIR", base_path):
            saved_dir = save_vector_store(store, store_path="sample_chapter")

            assert saved_dir == base_path.resolve() / "sample_chapter"
            assert (saved_dir / "index.faiss").exists()
            assert (saved_dir / "index.pkl").exists()

            reloaded = load_vector_store(
                store_path="sample_chapter",
                embedding_model=fake_embeddings,
            )
            results = retrieve_relevant_chunks(reloaded, "How does gravity affect a planet?", top_k=1)

            assert len(results) == 1
            assert "Gravity" in results[0].page_content
            assert results[0].metadata == {"source": "chapter_mix.pdf", "page": 3, "file_type": "pdf"}

    print("Save and load vector store test passed!")


def test_missing_index_raises_file_not_found():
    fake_embeddings = FakeEmbeddings()

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_path = Path(tmp_dir)
        with patch.object(vector_store_module, "DEFAULT_VECTOR_STORE_DIR", base_path):
            _assert_raises(
                FileNotFoundError,
                load_vector_store,
                store_path="nonexistent_chapter",
                embedding_model=fake_embeddings,
            )
            # Directory exists, but index files are missing.
            empty_dir = base_path / "empty_chapter"
            empty_dir.mkdir()
            _assert_raises(
                FileNotFoundError,
                load_vector_store,
                store_path="empty_chapter",
                embedding_model=fake_embeddings,
            )

    print("Missing index handling test passed!")


def test_real_bge_faiss_integration():
    # Load the cached real BGE model once and reuse it across build/load.
    model = get_embedding_model()
    assert get_embedding_model() is model

    docs = [
        Document(
            page_content="Mitochondria generate most of the cell's supply of ATP chemical energy.",
            metadata={"source": "biology_ch1.pdf", "page": 4, "file_type": "pdf"},
        ),
        Document(
            page_content="The Treaty of Versailles officially ended World War I in 1919.",
            metadata={"source": "history_ch2.pdf", "page": 11, "file_type": "pdf"},
        ),
    ]

    store = build_vector_store(docs)
    results = retrieve_relevant_chunks(store, "What organelle produces ATP?", top_k=1)
    assert len(results) == 1
    assert "Mitochondria" in results[0].page_content
    assert results[0].metadata == {"source": "biology_ch1.pdf", "page": 4, "file_type": "pdf"}

    with tempfile.TemporaryDirectory() as tmp_dir:
        base_path = Path(tmp_dir)
        with patch.object(vector_store_module, "DEFAULT_VECTOR_STORE_DIR", base_path):
            save_vector_store(store, store_path="integration_test")
            reloaded = load_vector_store(store_path="integration_test")

            reloaded_results = retrieve_relevant_chunks(
                reloaded, "Which treaty ended World War I?", top_k=1
            )
            assert len(reloaded_results) == 1
            assert "Treaty of Versailles" in reloaded_results[0].page_content
            assert reloaded_results[0].metadata == {
                "source": "history_ch2.pdf",
                "page": 11,
                "file_type": "pdf",
            }

    print("Real BGE + FAISS integration test passed!")


if __name__ == "__main__":
    test_build_vector_store_from_multiple_documents()
    test_retrieve_relevant_chunks_and_metadata()
    test_top_k_behavior()
    test_validation_errors()
    test_save_and_load_vector_store()
    test_missing_index_raises_file_not_found()
    test_real_bge_faiss_integration()
    print("All vector store tests passed!")
