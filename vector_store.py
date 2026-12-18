
from langchain_chroma import Chroma
from embeddings import embeddings

# Initialize ChromaDB
vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


def store_documents(chunks, document_id):
    """
    Store document chunks in ChromaDB.
    Each chunk is associated with a unique document ID.
    """

    if not chunks:
        raise ValueError("No chunks available to store.")

    # Add document ID to every chunk's metadata
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id

    vector_store.add_documents(chunks)

    print("Vectors stored successfully!")
    print("Total records:", vector_store._collection.count())


def get_document_chunks(document_id):
    """
    Retrieve chunks belonging to a particular document.
    """

    results = vector_store.get(
        where={"document_id": document_id}
    )

    return results
