
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from embeddings import embeddings


# STEP 1: Load environment variables
load_dotenv()


# STEP 2: Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# STEP 3: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


def ask_document(query, document_id, k=4):

    # STEP 4: Query Rewriting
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


    # STEP 5: Get only the selected document's chunks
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

    if not documents:
        return {
            "answer": "No indexed chunks found for this document.",
            "sources": []
        }


    # STEP 6: BM25 Keyword Search
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k

    bm25_results = bm25_retriever.invoke(search_query)

    print("\n========== BM25 SEARCH ==========")
    print("Total chunks:", len(bm25_results))


    # STEP 7: Vector Semantic Search
    vector_results = vector_store.similarity_search(
        search_query,
        k=k,
        filter={"document_id": document_id}
    )

    print("\n========== VECTOR SEARCH ==========")
    print("Total chunks:", len(vector_results))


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

            key = (
                document.page_content,
                document.metadata.get("source"),
                document.metadata.get("page")
            )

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
        for key, score in ranked_documents[:k]
    ]

    print("\n========== HYBRID SEARCH ==========")
    print("Total chunks:", len(hybrid_results))


    if not hybrid_results:
        return {
            "answer": "No relevant documents found.",
            "sources": []
        }


    # STEP 10: Contextual Compression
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

        if compressed_text and compressed_text != "NOT_RELEVANT":

            compressed_results.append(
                Document(
                    page_content=compressed_text,
                    metadata=document.metadata
                )
            )


    # STEP 11: Check compressed results
    if not compressed_results:
        return {
            "answer": "No relevant information found in the document.",
            "sources": []
        }


    # STEP 12: Create compressed context
    context = "\n\n".join(
        document.page_content
        for document in compressed_results
    )


    # STEP 13: Generate final answer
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

    response = llm.invoke(prompt)

    # STEP 14: Extract source information
    sources = []

    for document in compressed_results:
        source = {
            "filename": document.metadata.get("source"),
            "page": document.metadata.get("page")
        }

        if source not in sources:
            sources.append(source)


    # STEP 15: Return answer and sources
    return {
        "answer": response.text,
        "sources": sources
    }


# STEP 16: Test independently
if __name__ == "__main__":

    question = "What information is given about Kharif 2024?"
    selected_document_id = "doc_test_001"

    result = ask_document(
        question,
        selected_document_id
    )

    print("\n========== FINAL ANSWER ==========")
    print(result["answer"])

    print("\n========== SOURCES ==========")

    for source in result["sources"]:
        print(
            "File:", source["filename"],
            "| Page:", source["page"]
        )
