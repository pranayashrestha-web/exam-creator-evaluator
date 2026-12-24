from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Separators are tried in order from largest natural boundary to smallest:
# paragraphs -> lines -> sentences -> words -> characters (fallback).
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]


def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split LangChain Document objects into smaller overlapping chunks.

    Args:
        documents: List of LangChain Document objects to split.
        chunk_size: Maximum number of characters allowed in each chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of Document chunks with the original document metadata preserved.

    Raises:
        ValueError: If documents is empty or chunking parameters are invalid.
    """

    if not documents:
        raise ValueError("Documents list cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        length_function=len,
    )

    # split_documents automatically copies each source document's metadata
    # onto every chunk created from that document.
    chunks = splitter.split_documents(documents)

    return chunks
