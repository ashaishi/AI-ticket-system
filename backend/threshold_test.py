import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_collection(
    name="support_knowledge"
)

customer_query = "My payment is showing an unexpected technical issue after multiple attempts."

query_embedding = model.encode(customer_query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

distance = results["distances"][0][0]

THRESHOLD = 0.50

print("Customer Query:")
print(customer_query)

print("\nDistance:")
print(distance)

if distance <= THRESHOLD:

    retrieved_knowledge = results["documents"][0][0]

    print("\nReliable Knowledge Found:")
    print(retrieved_knowledge)

    print("\nDecision:")
    print("MATCH_FOUND")

else:

    print("\nReliable Knowledge Found:")
    print("NONE")

    print("\nDecision:")
    print("ESCALATE_L2")