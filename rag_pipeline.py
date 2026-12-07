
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


# STEP 5: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# STEP 6: Query Rewriting
rewrite_prompt = f"""
You are an expert search query optimizer.

Rewrite the following question into a clear,
specific search query suitable for document retrieval.

Preserve the original meaning.
Do not answer the question.
Return only the rewritten query.

Original Question:
{query}
"""

rewritten_response = llm.invoke(rewrite_prompt)

search_query = rewritten_response.text.strip()

print("\n========== QUERY REWRITING ==========")
print("Original Query:", query)
print("Rewritten Query:", search_query)


# STEP 7: Get existing documents from ChromaDB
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


# STEP 8: BM25 Keyword Search
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 4

bm25_results = bm25_retriever.invoke(search_query)

print("\n========== BM25 SEARCH ==========")
print("Total chunks:", len(bm25_results))

for i, document in enumerate(bm25_results):
    print(f"\nChunk {i + 1}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 9: Vector Semantic Search
vector_results = vector_store.similarity_search(
    search_query,
    k=4
)

print("\n========== VECTOR SEARCH ==========")
print("Total chunks:", len(vector_results))

for i, document in enumerate(vector_results):
    print(f"\nChunk {i + 1}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 10: Reciprocal Rank Fusion (RRF)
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


# STEP 11: Sort documents using combined scores
ranked_documents = sorted(
    fused_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

hybrid_results = [
    document_map[key]
    for key, score in ranked_documents[:4]
]


# STEP 12: Display Hybrid Search results
print("\n========== HYBRID SEARCH ==========")
print("Total chunks:", len(hybrid_results))

for i, document in enumerate(hybrid_results):
    print(f"\nChunk {i + 1}")
    print("RRF Score:", fused_scores[document.page_content])
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)


# STEP 13: Check results
if not hybrid_results:
    print("\nAnswer: No relevant documents found.")
    raise SystemExit



# STEP 14: Contextual Compression

compressed_results = []

print("\n========== CONTEXTUAL COMPRESSION ==========")

for i, document in enumerate(hybrid_results):

    compression_prompt = f"""
You are a precise information extraction system.

Extract ONLY the information relevant to answering
the user's question from the given document chunk.

Rules:
1. Use only information present in the chunk.
2. Do not add outside knowledge.
3. Do not generate an answer to the question.
4. Preserve important facts and meaning.
5. If the chunk contains no relevant information,
   return exactly: NOT_RELEVANT

User Question:
{query}

Document Chunk:
{document.page_content}

Relevant Information:
"""

    compression_response = llm.invoke(compression_prompt)

    compressed_text = compression_response.text.strip()

    if compressed_text != "NOT_RELEVANT" and compressed_text:

        compressed_results.append(
            Document(
                page_content=compressed_text,
                metadata=document.metadata
            )
        )

        print(f"\nChunk {i + 1}: Relevant information extracted")
        print("Compressed Content:", compressed_text)

    else:
        print(f"\nChunk {i + 1}: No relevant information found")


# STEP 15: Check compressed results
if not compressed_results:
    print("\nAnswer: No relevant information found in the document.")
    raise SystemExit


# STEP 16: Create compressed context
context = "\n\n".join(
    document.page_content
    for document in compressed_results
)

print("\nOriginal chunks:", len(hybrid_results))
print("Compressed chunks:", len(compressed_results))
print("Compressed context created successfully.")

# STEP 17: Create final answer prompt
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

# STEP 18: Generate answer
response = llm.invoke(prompt)

# STEP 19: Display final answer
print("\n========== FINAL ANSWER ==========")
print("\nQuestion:", query)
print("\nAnswer:", response.text)




