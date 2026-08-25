from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import chromadb
from sentence_transformers import SentenceTransformer
import requests

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = None


def get_embedding_model():
    global embedding_model

    if embedding_model is None:
        print("Loading embedding model...")
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    return embedding_model


client = chromadb.PersistentClient(
    path="./vector_store"
)

collection = client.get_collection(
    name="support_knowledge"
)

SIMILARITY_THRESHOLD = 0.50


class Ticket(BaseModel):
    ticket_id: str
    customer_id: Optional[str] = None
    customer_name: Optional[str] = None
    transaction_id: Optional[str] = None
    transaction_date_time: Optional[str] = None
    description: str


@app.get("/")
def home():
    return {
        "message": "AI Ticket Support API is running"
    }


@app.post("/tickets")
def create_ticket(ticket: Ticket):

    required_fields = [
        "customer_id",
        "transaction_id",
        "transaction_date_time"
    ]

    missing_fields = []

    for field in required_fields:
        value = getattr(ticket, field)

        if not value:
            missing_fields.append(field)

    if missing_fields:
        return {
            "ticket_id": ticket.ticket_id,
            "status": "NEED_MORE_INFORMATION",
            "missing_information": missing_fields,
            "message": "Additional ticket information is required before analysis."
        }

    model = get_embedding_model()

    query_embedding = model.encode(
        ticket.description
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1
    )

    distance = results["distances"][0][0]

    if distance > SIMILARITY_THRESHOLD:
        return {
            "ticket_id": ticket.ticket_id,
            "status": "ESCALATE_L2",
            "priority": "HIGH",
            "assigned_to": "L2_SUPPORT",
            "category": None,
            "error_code": "DEMO-999",
            "reason": "No reliable knowledge match was found.",
            "message": "Ticket has been escalated to L2 Support for further analysis."
        }

    retrieved_knowledge = results["documents"][0][0]
    metadata = results["metadatas"][0][0]

    prompt = f"""
You are an application support AI.

Customer Ticket:
Customer ID: {ticket.customer_id}
Transaction ID: {ticket.transaction_id}
Transaction Date/Time: {ticket.transaction_date_time}
Description: {ticket.description}

Trusted Support Knowledge:
{retrieved_knowledge}

Rules:
1. Use only the trusted support knowledge.
2. Do not invent technical information.
3. Do not expose internal error codes or internal system details.
4. Do not invent a resolution.
5. If the knowledge clearly matches the customer's issue,
   provide the approved resolution.
6. Keep the response short and professional.
7. The response must be suitable for the customer.

Return only the customer-facing response.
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

    return {
        "ticket_id": ticket.ticket_id,
        "status": "AUTO_RESOLVE",
        "category": metadata.get("category"),
        "error_code": "DEMO-001",
        "issue": metadata.get("issue"),
        "ai_response": result["response"].strip()
    }