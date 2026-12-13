
import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from memory import (
    get_history,
    add_message,
    create_session,
    get_all_sessions,
    update_session_title
)


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()


# ==========================================
# STEP 2: INITIALIZE GEMINI
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# ==========================================
# STEP 3: LOAD EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# STEP 4: CONNECT TO CHROMADB
# ==========================================

vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# ==========================================
# STEP 5: LOAD DOCUMENTS FOR BM25
# ==========================================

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
    raise ValueError("No documents found in ChromaDB.")


# ==========================================
# STEP 6: INITIALIZE BM25 RETRIEVER
# ==========================================

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 4


# ==========================================
# STEP 7: CONVERSATIONAL RAG FUNCTION
# ==========================================

def chat(user_input, session_id):

    # Get previous conversation
    history = get_history(session_id)

    conversation = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    if not conversation:
        conversation = "No previous conversation."


    # ======================================
    # STEP 8: QUERY REWRITING
    # ======================================

    rewrite_prompt = f"""
You are a search query optimizer.

Use the conversation history to understand
the user's latest question.

Rewrite the latest question as a standalone
search query suitable for searching a PDF.

Rules:
1. Resolve references such as it, its, they, and them.
2. Preserve the original meaning.
3. Do not answer the question.
4. Return only the rewritten search query.

Conversation History:
{conversation}

Latest Question:
{user_input}

Standalone Search Query:
"""

    rewrite_response = llm.invoke(rewrite_prompt)

    search_query = rewrite_response.text.strip()

    print("\n========== QUERY REWRITING ==========")
    print("Original Query:", user_input)
    print("Search Query:", search_query)


    # ======================================
    # STEP 9: BM25 SEARCH
    # ======================================

    bm25_results = bm25_retriever.invoke(search_query)


    # ======================================
    # STEP 10: VECTOR SEARCH
    # ======================================

    vector_results = vector_store.similarity_search(
        search_query,
        k=4
    )


    # ======================================
    # STEP 11: RECIPROCAL RANK FUSION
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
                document.metadata.get("source", ""),
                document.metadata.get("page", "")
            )

            if key not in fused_scores:
                fused_scores[key] = 0
                document_map[key] = document

            fused_scores[key] += 1 / (rrf_constant + rank)


    ranked_documents = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    hybrid_results = [
        document_map[key]
        for key, score in ranked_documents[:4]
    ]

    print("\n========== HYBRID SEARCH ==========")
    print("Retrieved chunks:", len(hybrid_results))


    # ======================================
    # STEP 12: CONTEXTUAL COMPRESSION
    # ======================================

    compressed_results = []

    for i, document in enumerate(hybrid_results):

        compression_prompt = f"""
You are a precise information extraction system.

Extract only information relevant to the search query.

Rules:
1. Use only information from the document chunk.
2. Do not add outside knowledge.
3. Preserve important facts and meaning.
4. If nothing is relevant, return exactly NOT_RELEVANT.

Search Query:
{search_query}

Document Chunk:
{document.page_content}

Relevant Information:
"""

        compression_response = llm.invoke(compression_prompt)

        compressed_text = compression_response.text.strip()

        if (
            compressed_text
            and compressed_text != "NOT_RELEVANT"
        ):

            compressed_results.append(
                Document(
                    page_content=compressed_text,
                    metadata=document.metadata
                )
            )

            print(f"\nChunk {i + 1}: Relevant")
            print("Compressed:", compressed_text)

        else:
            print(f"\nChunk {i + 1}: Not relevant")


    # ======================================
    # STEP 13: CHECK COMPRESSED RESULTS
    # ======================================

    if not compressed_results:

        answer = (
            "I could not find relevant information "
            "in the uploaded documents to answer this question."
        )

        add_message(session_id, user_input, answer)

        # Automatically update title for first question
        if not history:
            update_session_title(
                session_id,
                user_input[:50]
            )

        return answer


    # ======================================
    # STEP 14: CREATE CONTEXT WITH CITATIONS
    # ======================================

    context_parts = []
    source_references = []

    for document in compressed_results:

        source = document.metadata.get(
            "source",
            "Unknown source"
        )

        page = document.metadata.get("page")

        if page is not None:

            # Convert zero-based page index to one-based page number
            page_number = int(page) + 1

            source_label = (
                f"{os.path.basename(source)}, "
                f"Page {page_number}"
            )

        else:
            source_label = os.path.basename(source)

        context_parts.append(
            f"[Source: {source_label}]\n"
            f"{document.page_content}"
        )

        if source_label not in source_references:
            source_references.append(source_label)


    context = "\n\n".join(context_parts)


    # ======================================
    # STEP 15: GENERATE FINAL ANSWER
    # ======================================

    answer_prompt = f"""
You are DocuMind, a conversational PDF assistant.

Answer the user's latest question using ONLY
the information in the provided PDF context.

Instructions:
1. Use conversation history to understand follow-up questions.
2. Use PDF context as the factual source for your answer.
3. Do not invent facts or use outside knowledge.
4. If the PDF context does not contain the answer,
   clearly say that the information is unavailable
   in the uploaded documents.
5. Cite factual claims using the source labels
   provided in the context.
6. Never invent a filename or page number.
7. Answer clearly and directly.
8. Do not unnecessarily repeat previous answers.

Conversation History:
{conversation}

Relevant PDF Context:
{context}

Latest User Question:
{user_input}

Answer:
"""

    response = llm.invoke(answer_prompt)

    answer = response.text.strip()


    # ======================================
    # STEP 16: ADD SOURCE REFERENCES
    # ======================================

    sources = "\n".join(
        f"- {source}"
        for source in source_references
    )

    answer += "\n\nSources:\n" + sources


    # ======================================
    # STEP 17: SAVE CONVERSATION IN MEMORY
    # ======================================

    add_message(
        session_id,
        user_input,
        answer
    )

    # Automatically update title for first question
    if not history:
        update_session_title(
            session_id,
            user_input[:50]
        )

    return answer


# ==========================================
# STEP 18: INTERACTIVE CHATBOT WITH SESSIONS
# ==========================================

if __name__ == "__main__":

    print("\n========== DOCUMIND AI ==========")

    # Retrieve all previous conversations
    sessions = get_all_sessions()

    print("\nPrevious Conversations:")

    if sessions:

        for index, session in enumerate(sessions, start=1):

            print(f"{index}. {session['title']}")

    else:

        print("No previous conversations found.")

    print("\nN. Create a new chat")

    choice = input("\nSelect a chat or enter N: ").strip()

    # Create a new session
    if choice.lower() == "n":

        session_id = create_session()

        print("\nNew chat created!")

    # Open an existing session
    else:

        try:

            session_index = int(choice) - 1

            if session_index < 0 or session_index >= len(sessions):
                raise ValueError("Invalid session number.")

            session_id = sessions[session_index]["session_id"]

            print("\nPrevious conversation opened!")

        except ValueError:

            print("\nInvalid choice. Starting a new chat.")

            session_id = create_session()


    # ======================================
    # DISPLAY SELECTED CHAT HISTORY
    # ======================================

    print("\n========== DOCUMIND CONVERSATIONAL RAG ==========")
    print("Type 'exit' to quit the chat.")
    print("------------------------------------------------")

    history = get_history(session_id)

    if history:

        print("\nPrevious Chat History:")

        for message in history:

            print(
                message["role"],
                ":",
                message["content"]
            )


    # ======================================
    # START CONVERSATION
    # ======================================

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":

            print("\nDocuMind: Goodbye!")
            break

        if not user_input:
            continue

        try:

            answer = chat(user_input, session_id)

            print("\nDocuMind:", answer)

        except Exception as e:

            print("\nError:", str(e))
