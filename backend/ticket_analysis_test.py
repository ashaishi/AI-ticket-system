import chromadb
from sentence_transformers import SentenceTransformer
import requests

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_collection(
    name="support_knowledge"
)

customer_query = "My payment is not working."

query_embedding = model.encode(customer_query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

retrieved_knowledge = results["documents"][0][0]
retrieved_metadata = results["metadatas"][0][0]

prompt = f"""
You are an application support ticket analysis AI.

Customer ticket:
{customer_query}

Retrieved support knowledge:
{retrieved_knowledge}

Retrieved metadata:
{retrieved_metadata}

Analyze the ticket using ONLY the information provided.

Rules:
1. Do not invent a transaction ID.
2. Do not invent a customer ID.
3. Do not invent an error code.
4. Do not assume the exact technical cause.
5. If important information is missing, return NEED_MORE_INFORMATION.
6. If the retrieved knowledge is clearly applicable and enough information exists, return AUTO_RESOLVE.
7. If the issue cannot be reliably analyzed using the available knowledge, return ESCALATE_L2.

Return exactly this format:

Decision: <AUTO_RESOLVE or NEED_MORE_INFORMATION or ESCALATE_L2>
Missing Information: <list missing information or NONE>
Reason: <short explanation>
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

print("Customer Ticket:")
print(customer_query)

print("\nRetrieved Knowledge:")
print(retrieved_knowledge)

print("\nAI Ticket Analysis:")
print(result["response"])