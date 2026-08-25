import chromadb
from sentence_transformers import SentenceTransformer
from ticket_model import Ticket
from ticket_validator import find_missing_fields
import requests

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./vector_store")

collection = client.get_collection(
    name="support_knowledge"
)

ticket = Ticket(
    customer_id="CUST-1002",
    transaction_id="TXN-5002",
    transaction_date_time="2026-08-25 13:45:00",
    description="My payment is showing an unexpected technical issue after multiple attempts."
)

missing_fields = find_missing_fields(ticket)

print("Ticket Validation:")

if missing_fields:
    print("Decision: NEED_MORE_INFORMATION")
    print("Missing fields:", missing_fields)

else:
    print("Validation: PASSED")

    query_embedding = model.encode(ticket.description).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1
    )

    retrieved_knowledge = results["documents"][0][0]
    distance = results["distances"][0][0]

    print("\nRetrieved Knowledge:")
    print(retrieved_knowledge)

    print("\nSimilarity Distance:")
    print(distance)

    prompt = f"""
You are an application support ticket analysis AI.

Customer Ticket:
{ticket.description}

Retrieved Support Knowledge:
{retrieved_knowledge}

Rules:
1. Only AUTO_RESOLVE when the retrieved knowledge clearly matches
   the customer's issue.
2. Do not assume that a similar result is an exact match.
3. Do not invent a technical cause or resolution.
4. If the issue is not clearly supported by the retrieved knowledge,
   return ESCALATE_L2.

Return exactly:

Decision: <AUTO_RESOLVE or ESCALATE_L2>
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

    print("\nAI Ticket Decision:")
    print(result["response"])