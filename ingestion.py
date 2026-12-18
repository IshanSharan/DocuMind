
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path


def load_pdf(file_path, document_id):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    loader = PyPDFLoader(str(file_path))

    documents = loader.load()

    # Add document-specific metadata
    for doc in documents:
        doc.metadata["document_id"] = document_id
        doc.metadata["source"] = file_path.name

    print("Total pages:", len(documents))

    return documents
