
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Step 3: User query
query = "What is Artificial Intelligence?"

# Step 4: Retrieve relevant chunks
results = vector_store.similarity_search(
    query,
    k=2
)

# Step 5: Display results
for i, result in enumerate(results):
    print(f"\nResult {i+1}")
    print("Content:", result.page_content)
    print("Metadata:", result.metadata)
    print("-" * 50)
