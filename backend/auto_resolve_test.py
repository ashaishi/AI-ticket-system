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
    customer_id="CUST-1001",
    transaction_id="TXN-5001",
    transaction_date_time="2026-08-25 13:30:00",
    description="My payment failed because I did not have enough money."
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
    retrieved_metadata = results["metadatas"][0][0]

    prompt = f"""
You are an application support AI.

Customer Ticket:
Customer ID: {ticket.customer_id}
Transaction ID: {ticket.transaction_id}
Transaction Date/Time: {ticket.transaction_date_time}
Description: {ticket.description}

Retrieved Support Knowledge:
{retrieved_knowledge}

Rules:
1. Use only the retrieved support knowledge.
2. Do not invent a technical cause.
3. Do not invent a resolution.
4. If the retrieved knowledge clearly matches the customer issue, return AUTO_RESOLVE.
5. If it does not clearly match, return ESCALATE_L2.
6. Keep the response professional and concise.

Return exactly:

Decision: <AUTO_RESOLVE or ESCALATE_L2>
Error Code: <error code from retrieved knowledge or UNKNOWN>
Response: <customer response>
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

    print("\nRetrieved Knowledge:")
    print(retrieved_knowledge)

    print("\nAI Ticket Decision:")
    print(result["response"])