from langchain_core.documents import Document

from src.document.chunker import split_documents


def _assert_raises_value_error(func, *args, **kwargs):
    """Helper to verify that calling a function raises ValueError."""
    try:
        func(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(
        f"Expected ValueError for args={args}, kwargs={kwargs}, but no error was raised."
    )


def _find_overlap(first: str, second: str) -> str:
    """Return the longest suffix of `first` that matches a prefix of `second`."""
    max_len = min(len(first), len(second))
    for length in range(max_len, 0, -1):
        if first[-length:] == second[:length]:
            return first[-length:]
    return ""


def test_long_document_splits_into_multiple_chunks():
    text = " ".join(f"word{i}" for i in range(1, 101))
    doc = Document(
        page_content=text,
        metadata={"source": "chapter1.pdf", "page": 1, "file_type": "pdf"},
    )

    chunks = split_documents([doc], chunk_size=120, chunk_overlap=25)

    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)

    print(f"Long document split test passed! ({len(chunks)} chunks created)")


def test_chunks_respect_chunk_size():
    chunk_size = 100
    text = (
        "Artificial intelligence enables machines to learn from data. "
        "Retrieval-augmented generation grounds responses in source text. "
        "Embeddings turn text into numeric vectors for similarity search. "
        "Chunking splits long chapters into smaller pieces for indexing.\n\n"
        "Proper chunk overlap helps keep context across chunk boundaries. "
        "Good evaluation checks both objective answers and short explanations."
    )
    doc = Document(
        page_content=text,
        metadata={"source": "chapter2.txt", "page": None, "file_type": "txt"},
    )

    chunks = split_documents([doc], chunk_size=chunk_size, chunk_overlap=20)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= chunk_size

    print("Chunk size limit test passed!")


def test_metadata_is_preserved():
    doc_page_1 = Document(
        page_content="Page one content. " * 20,
        metadata={"source": "biology.pdf", "page": 1, "file_type": "pdf"},
    )
    doc_page_2 = Document(
        page_content="Page two content. " * 20,
        metadata={"source": "biology.pdf", "page": 2, "file_type": "pdf"},
    )

    chunks = split_documents([doc_page_1, doc_page_2], chunk_size=100, chunk_overlap=20)

    page_1_chunks = [c for c in chunks if c.metadata["page"] == 1]
    page_2_chunks = [c for c in chunks if c.metadata["page"] == 2]

    assert len(page_1_chunks) > 1
    assert len(page_2_chunks) > 1

    for chunk in page_1_chunks:
        assert chunk.metadata == doc_page_1.metadata
    for chunk in page_2_chunks:
        assert chunk.metadata == doc_page_2.metadata

    print("Metadata preservation test passed!")


def test_chunk_overlap_works():
    text = " ".join(f"token{i}" for i in range(1, 60))
    doc = Document(
        page_content=text,
        metadata={"source": "overlap.txt", "page": None, "file_type": "txt"},
    )

    chunks = split_documents([doc], chunk_size=100, chunk_overlap=25)

    assert len(chunks) >= 2
    overlap = _find_overlap(chunks[0].page_content, chunks[1].page_content)
    assert len(overlap) > 0, (
        f"Expected overlap between chunk 0 and chunk 1.\n"
        f"Chunk 0: {chunks[0].page_content!r}\n"
        f"Chunk 1: {chunks[1].page_content!r}"
    )

    # Confirm that the overlapping text is within the configured overlap budget.
    assert len(overlap) <= 25

    print(f"Chunk overlap test passed! (overlap='{overlap}')")


def test_empty_documents_raises_value_error():
    _assert_raises_value_error(split_documents, [])

    print("Empty documents validation test passed!")


def test_invalid_chunk_parameters_raise_value_error():
    sample_doc = [
        Document(
            page_content="Valid sample content for parameter validation.",
            metadata={"source": "sample.txt", "page": None, "file_type": "txt"},
        )
    ]

    _assert_raises_value_error(split_documents, sample_doc, chunk_size=0, chunk_overlap=0)
    _assert_raises_value_error(split_documents, sample_doc, chunk_size=-50, chunk_overlap=0)
    _assert_raises_value_error(split_documents, sample_doc, chunk_size=100, chunk_overlap=-1)
    _assert_raises_value_error(split_documents, sample_doc, chunk_size=100, chunk_overlap=100)
    _assert_raises_value_error(split_documents, sample_doc, chunk_size=100, chunk_overlap=150)

    print("Invalid parameter validation test passed!")


if __name__ == "__main__":
    test_long_document_splits_into_multiple_chunks()
    test_chunks_respect_chunk_size()
    test_metadata_is_preserved()
    test_chunk_overlap_works()
    test_empty_documents_raises_value_error()
    test_invalid_chunk_parameters_raise_value_error()
    print("All chunker tests passed!")
