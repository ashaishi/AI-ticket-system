import chromadb
from sentence_transformers import SentenceTransformer
from knowledge_base import knowledge_base

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_or_create_collection(
    name="support_knowledge"
)

for index, item in enumerate(knowledge_base):

    text = (
        f"{item['category']} - "
        f"{item['issue']} - "
        f"{item['resolution']}"
    )

    embedding = model.encode(text).tolist()

    collection.add(
        ids=[item["error_code"]],
        embeddings=[embedding],
        documents=[text],
        metadatas=[{
            "error_code": item["error_code"],
            "category": item["category"],
            "issue": item["issue"]
        }]
    )

print("Knowledge successfully stored in ChromaDB.")
print("Number of documents:", collection.count())