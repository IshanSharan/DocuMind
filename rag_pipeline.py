import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vector_store = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)


query = "What is the capital of india?"


results = vector_store.similarity_search(query, k=2)


context = "\n\n".join(
    document.page_content for document in results
)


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

print("\nQuestion:", query)
answer = response.text
print("\nAnswer:", answer)