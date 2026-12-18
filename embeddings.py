
from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model only once
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def generate_embeddings(chunks):
    """
    Generate embeddings for document chunks.
    """

    texts = [chunk.page_content for chunk in chunks]

    vectors = embeddings.embed_documents(texts)

    print("Total chunks:", len(chunks))
    print("Total vectors:", len(vectors))

    if vectors:
        print("Vector dimensions:", len(vectors[0]))

    return vectors
