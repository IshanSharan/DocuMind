
from langchain_chroma import Chroma
from embeddings import embeddings

# Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


def retrieve_documents(query, document_id, k=4):
    """
    Retrieve relevant chunks from a specific PDF.
    """

    results = vector_store.similarity_search(
        query,
        k=k,
        filter={"document_id": document_id}
    )

    return results


# Test retrieval
if __name__ == "__main__":

    query = "What information is given about Kharif 2024?"

    document_id = "doc_test_001"

    results = retrieve_documents(
        query,
        document_id,
        k=4
    )

    print("\n========== RETRIEVAL RESULTS ==========")

    for i, result in enumerate(results):

        print(f"\nResult {i+1}")
        print("Content:", result.page_content)
        print("Metadata:", result.metadata)
        print("-" * 50)
