
from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


texts = [
    "Artificial Intelligence is a field of computer science.",
    "Machine Learning is a subset of Artificial Intelligence.",
    "Python is a programming language."
]

vectors = embeddings.embed_documents(texts)


print("Total vectors:", len(vectors))

for i, vector in enumerate(vectors):
    print(f"\nText {i+1}")
    print("Vector dimensions:", len(vector))
    print("First 5 values:", vector[:5])
