
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    # Create splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    # Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    return chunks
