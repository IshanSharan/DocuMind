
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from embeddings import embeddings


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()


# ==========================================
# STEP 2: CONNECT TO CHROMADB
# ==========================================

vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# ==========================================
# STEP 3: INITIALIZE GEMINI
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


def ask_document(query, document_id, k=8):

    print("\n========================================")
    print("          DOCUMIND RAG PIPELINE")
    print("========================================")

    # ======================================
    # STEP 4: QUERY REWRITING
    # ======================================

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


    # ======================================
    # STEP 5: GET SELECTED DOCUMENT CHUNKS
    # ======================================

    collection_data = vector_store.get(
        where={"document_id": document_id},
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

    print("\n========== DOCUMENT FILTER ==========")
    print("Document ID:", document_id)
    print("Total indexed chunks:", len(documents))

    if not documents:
        return {
            "answer": "No indexed chunks found for this document.",
            "sources": []
        }


    # ======================================
    # STEP 6: BM25 KEYWORD SEARCH
    # ======================================

    bm25_retriever = BM25Retriever.from_documents(documents)

    bm25_retriever.k = k

    bm25_results = bm25_retriever.invoke(search_query)

    print("\n========== BM25 SEARCH ==========")
    print("Total chunks:", len(bm25_results))

    for i, doc in enumerate(bm25_results):

        print(f"\nBM25 Chunk {i + 1}")
        print("Content:", doc.page_content[:500])
        print("Metadata:", doc.metadata)
        print("-" * 60)


    # ======================================
    # STEP 7: VECTOR SEMANTIC SEARCH
    # ======================================

    vector_results = vector_store.similarity_search(
        search_query,
        k=k,
        filter={"document_id": document_id}
    )

    print("\n========== VECTOR SEARCH ==========")
    print("Total chunks:", len(vector_results))

    for i, doc in enumerate(vector_results):

        print(f"\nVector Chunk {i + 1}")
        print("Content:", doc.page_content[:500])
        print("Metadata:", doc.metadata)
        print("-" * 60)


    # ======================================
    # STEP 8: RECIPROCAL RANK FUSION
    # ======================================

    fused_scores = {}
    document_map = {}

    retrieval_lists = [
        bm25_results,
        vector_results
    ]

    rrf_constant = 60

    for result_list in retrieval_lists:

        for rank, document in enumerate(result_list, start=1):

            key = (
                document.page_content,
                document.metadata.get("source"),
                document.metadata.get("page")
            )

            if key not in fused_scores:

                fused_scores[key] = 0
                document_map[key] = document

            fused_scores[key] += 1 / (rrf_constant + rank)


    # ======================================
    # STEP 9: RANK HYBRID RESULTS
    # ======================================

    ranked_documents = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    hybrid_results = [
        document_map[key]
        for key, score in ranked_documents[:k]
    ]

    print("\n========== HYBRID SEARCH ==========")
    print("Total chunks:", len(hybrid_results))

    for i, document in enumerate(hybrid_results):

        key = (
            document.page_content,
            document.metadata.get("source"),
            document.metadata.get("page")
        )

        print(f"\nHybrid Chunk {i + 1}")
        print("RRF Score:", fused_scores[key])
        print("Content:", document.page_content[:500])
        print("Metadata:", document.metadata)
        print("-" * 60)


    if not hybrid_results:

        return {
            "answer": "No relevant documents found.",
            "sources": []
        }


    # ======================================
    # STEP 10: BYPASS CONTEXTUAL COMPRESSION
    # ======================================

    print("\n========== COMPRESSION BYPASSED ==========")

    # Directly use hybrid search results
    compressed_results = hybrid_results

    print("Original chunks:", len(hybrid_results))
    print("Context chunks:", len(compressed_results))

    for i, document in enumerate(compressed_results):

        print(f"\nContext Chunk {i + 1}")
        print("Content:", document.page_content[:500])
        print("Metadata:", document.metadata)


    # ======================================
    # STEP 11: CREATE CONTEXT
    # ======================================

    context = "\n\n".join(
        document.page_content
        for document in compressed_results
    )

    print("\n========== FINAL CONTEXT ==========")
    print(context)


    # ======================================
    # STEP 12: FINAL ANSWER PROMPT
    # ======================================

    prompt = f"""
    You are a helpful PDF document assistant.

    Answer the user's question using ONLY the
    information available in the provided context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent facts or figures.
    3. If the context contains relevant information,
       explain it clearly.
    4. If the context is insufficient, explicitly
       mention what information is missing.
    5. If the context only contains a figure caption,
       do not invent the values or trends shown in the figure.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """


    # ======================================
    # STEP 13: GEMINI ANSWER GENERATION
    # ======================================

    response = llm.invoke(prompt)

    print("\n========== FINAL ANSWER GENERATED ==========")
    print(response.text)


    # ======================================
    # STEP 14: EXTRACT SOURCE INFORMATION
    # ======================================

    sources = []

    for document in compressed_results:

        source = {
            "filename": document.metadata.get("source"),
            "page": document.metadata.get("page")
        }

        if source not in sources:
            sources.append(source)


    # ======================================
    # STEP 15: RETURN RESULT
    # ======================================

    return {
        "answer": response.text,
        "sources": sources
    }


# ==========================================
# STEP 16: INDEPENDENT TEST
# ==========================================

if __name__ == "__main__":

    question = "What is the NDVI pattern for Districts of Cluster III?"

    selected_document_id = "ea4a5bba-a807-4c35-a669-6235b03c7863"

    result = ask_document(
        question,
        selected_document_id
    )

    print("\n========== FINAL RESULT ==========")
    print("Answer:", result["answer"])

    print("\n========== SOURCES ==========")

    for source in result["sources"]:

        print(
            "File:", source["filename"],
            "| Page:", source["page"]
        )
