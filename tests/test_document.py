
from src.document.loader import load_document


def test_txt_loading():
    content = b"This is a sample chapter about artificial intelligence."

    documents = load_document(content, "sample.txt")

    assert len(documents) == 1
    assert "artificial intelligence" in documents[0].page_content
    assert documents[0].metadata["source"] == "sample.txt"
    assert documents[0].metadata["file_type"] == "txt"
    assert documents[0].metadata["page"] is None

    print("TXT loading test passed!")


if __name__ == "__main__":
    test_txt_loading()
