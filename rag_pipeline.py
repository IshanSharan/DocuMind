
import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


# STEP 1: Load environment variables
load_dotenv()


# STEP 2: Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 3: Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# STEP 4: User query
query = "What is Artificial Intelligence?"


# STEP 5: Get existing documents from ChromaDB
collection_data = vector_store.get(
    include=["documents", "metadatas"]
)

documents = [
    Document(
        page_content=content,
        metadata=metadata or {}
    )
    for content, metadata in zip(
        collection_data["documents"],
        collection_data["metadatas"]
    )
]

if not documents:
    print("No documents found in ChromaDB.")
    raise SystemExit


# STEP 6: BM25 Keyword Search
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 4

bm25_results = bm25_retriever.invoke(query)

print("\n========== BM25 SEARCH ==========")
print("Total chunks:", len(bm25_results))

for i, document in enumerate(bm25_results):
    print(f"\nChunk {i + 1}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 7: Vector Semantic Search
vector_results = vector_store.similarity_search(
    query,
    k=4
)

print("\n========== VECTOR SEARCH ==========")
print("Total chunks:", len(vector_results))

for i, document in enumerate(vector_results):
    print(f"\nChunk {i + 1}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 8: Reciprocal Rank Fusion (RRF)
fused_scores = {}
document_map = {}

retrieval_lists = [
    bm25_results,
    vector_results
]

rrf_constant = 60

for result_list in retrieval_lists:

    for rank, document in enumerate(result_list, start=1):

        key = document.page_content

        if key not in fused_scores:
            fused_scores[key] = 0
            document_map[key] = document

        fused_scores[key] += 1 / (rrf_constant + rank)


# STEP 9: Sort documents using combined scores
ranked_documents = sorted(
    fused_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

hybrid_results = [
    document_map[key]
    for key, score in ranked_documents[:4]
]


# STEP 10: Display Hybrid Search results
print("\n========== HYBRID SEARCH ==========")
print("Total chunks:", len(hybrid_results))

for i, document in enumerate(hybrid_results):
    print(f"\nChunk {i + 1}")
    print("RRF Score:", fused_scores[document.page_content])
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 11: Check results
if not hybrid_results:
    print("\nAnswer: No relevant documents found.")
    raise SystemExit


# STEP 12: Create context
context = "\n\n".join(
    document.page_content
    for document in hybrid_results
)


# STEP 13: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# STEP 14: Create prompt
prompt = f"""
Answer the question using ONLY the context provided below.

If the answer is not available in the context,
clearly say that the information is not available in the document.

Context:
{context}

Question:
{query}

Answer:
"""


# STEP 15: Generate answer
response = llm.invoke(prompt)


# STEP 16: Display final answer
print("\n========== FINAL ANSWER ==========")
print("\nQuestion:", query)
print("\nAnswer:", response.text)
