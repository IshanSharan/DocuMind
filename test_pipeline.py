
from ingestion import load_pdf
from chunking import split_documents
from vector_store import store_documents, vector_store

# Unique ID for this test
document_id = "doc_test_001"

# Step 1: Load PDF
documents = load_pdf(
    "uploads/esr_Kharif_2024_haryana.pdf",
    document_id
)

# Step 2: Split into chunks
chunks = split_documents(documents)

# Step 3: Store chunks in ChromaDB
store_documents(chunks, document_id)

# Step 4: Verify storage
print("\n========== VERIFICATION ==========")

results = vector_store.get(
    where={"document_id": document_id}
)

print("Stored chunks:", len(results["ids"]))
print("Document ID:", document_id)

if results["ids"]:
    print("First chunk:", results["documents"][0][:300])
