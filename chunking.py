
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Step 2: Create splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Step 3: Split documents
chunks = text_splitter.split_documents(documents)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

# Step 4: Print chunks
for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}")
    print("Metadata:", chunk.metadata)
    print("Content:", chunk.page_content)
    print("-" * 50)
