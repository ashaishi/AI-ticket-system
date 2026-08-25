import chromadb
from sentence_transformers import SentenceTransformer
import requests

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_collection(
    name="support_knowledge"
)

customer_query = "My payment failed because I did not have enough money."

query_embedding = model.encode(customer_query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

retrieved_knowledge = results["documents"][0][0]

print("Customer Query:")
print(customer_query)

print("\nRetrieved Knowledge:")
print(retrieved_knowledge)


prompt = f"""
You are a payment application support AI.

Use ONLY the retrieved support knowledge below to answer the customer.

Retrieved Support Knowledge:
{retrieved_knowledge}

Customer Query:
{customer_query}

Rules:
1. Do not invent technical information.
2. Do not create a resolution that is not supported by the knowledge.
3. Give a concise and professional response.
4. If the knowledge does not provide enough information, say that the ticket requires further analysis.

Provide the support response.
"""


response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    }
)

result = response.json()

print("\nAI Response:")
print(result["response"])