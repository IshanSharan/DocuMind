
import uuid
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ingestion import load_pdf
from chunking import split_documents
from vector_store import store_documents
from rag_pipeline import ask_document


# ==========================================
# 1. LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="DocuMind AI",
    description="Conversational PDF RAG Assistant",
    version="1.0.0"
)


# ==========================================
# 3. CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 4. CONFIGURATION
# ==========================================

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 100 * 1024 * 1024


# ==========================================
# 5. CHAT REQUEST MODEL
# ==========================================

class ChatRequest(BaseModel):
    document_id: str
    question: str


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to DocuMind AI API"
    }


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# ==========================================
# 8. PDF UPLOAD AND INDEXING ENDPOINT
# ==========================================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Generate unique document ID
    document_id = str(uuid.uuid4())

    # Save using unique filename
    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    total_size = 0

    try:

        # ----------------------------------
        # STEP 1: Save uploaded PDF
        # ----------------------------------

        with file_path.open("wb") as buffer:

            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF cannot exceed 100 MB."
                    )

                buffer.write(chunk)

        # ----------------------------------
        # STEP 2: Extract, chunk and index
        # ----------------------------------

        def index_pdf():

            # Extract PDF pages
            documents = load_pdf(
                str(file_path),
                document_id
            )

            # Preserve original filename
            for doc in documents:
                doc.metadata["source"] = file.filename

            # Split documents into chunks
            chunks = split_documents(documents)

            # Store chunks in ChromaDB
            store_documents(
                chunks,
                document_id
            )

            return len(documents), len(chunks)

        page_count, chunk_count = await run_in_threadpool(index_pdf)

        # ----------------------------------
        # STEP 3: Return upload information
        # ----------------------------------

        return {
            "message": "PDF uploaded and indexed successfully",
            "document_id": document_id,
            "filename": file.filename,
            "size_mb": round(total_size / (1024 * 1024), 2),
            "total_pages": page_count,
            "total_chunks": chunk_count
        }

    except HTTPException:

        file_path.unlink(missing_ok=True)
        raise

    except Exception:

        file_path.unlink(missing_ok=True)

        logger.exception("PDF indexing failed")

        raise HTTPException(
            status_code=500,
            detail="PDF upload or indexing failed."
        )

    finally:

        await file.close()


# ==========================================
# 9. CHAT ENDPOINT
# ==========================================

@app.post("/chat")
def chat(request: ChatRequest):

    if not request.document_id.strip():

        raise HTTPException(
            status_code=400,
            detail="Document ID cannot be empty."
        )

    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        # Run RAG pipeline
        result = ask_document(
            query=request.question,
            document_id=request.document_id
        )

        # ----------------------------------
        # Convert PDF page indexes
        # ----------------------------------

        sources = []

        for source in result["sources"]:

            page = source.get("page")

            # PyPDFLoader uses zero-based page indexes
            if isinstance(page, int):
                page = page + 1

            sources.append({
                "filename": source.get("filename"),
                "page": page
            })

        # ----------------------------------
        # Return final response
        # ----------------------------------

        return {
            "answer": result["answer"],
            "sources": sources
        }

    except Exception:

        logger.exception("Error while generating answer")

        raise HTTPException(
            status_code=500,
            detail="Something went wrong while processing your question."
        )
