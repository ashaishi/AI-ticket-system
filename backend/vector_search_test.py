import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_collection(
    name="support_knowledge"
)

query = "My payment failed because I did not have enough money."

query_embedding = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

print("Customer Query:")
print(query)

print("\nMost Relevant Knowledge:")
print(results["documents"][0][0])

print("\nMetadata:")
print(results["metadatas"][0][0])