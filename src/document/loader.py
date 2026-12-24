
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract text from a PDF, keeping page metadata."""

    reader = PdfReader(BytesIO(file_bytes))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_number,
                        "file_type": "pdf",
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No readable text found in the PDF. "
            "It may be a scanned document requiring OCR."
        )

    return documents


def load_txt(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract text from a TXT file."""

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Unable to read this TXT file as UTF-8."
        ) from exc

    if not text.strip():
        raise ValueError("The uploaded TXT file is empty.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "page": None,
                "file_type": "txt",
            },
        )
    ]


def load_document(file_bytes: bytes, filename: str) -> list[Document]:
    """Load a supported PDF or TXT document."""

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_bytes, filename)

    if extension == ".txt":
        return load_txt(file_bytes, filename)

    raise ValueError("Unsupported file format. Upload PDF or TXT.")
