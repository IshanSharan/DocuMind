
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("sample.pdf")

documents = loader.load()

print("Total pages:", len(documents))

for doc in documents:
    print("Metadata:", doc.metadata)
    print(doc.page_content[:500])
    print("-" * 50)
