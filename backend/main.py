from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import chromadb
from sentence_transformers import SentenceTransformer
import requests


app = FastAPI(title="AI Ticket Support API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# AI / VECTOR DATABASE CONFIGURATION
# ---------------------------------------------------------

embedding_model = None


def get_embedding_model():
    global embedding_model

    if embedding_model is None:
        print("Loading embedding model...")
        embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    return embedding_model


client = chromadb.PersistentClient(
    path="./vector_store"
)


collection = client.get_collection(
    name="support_knowledge"
)


SIMILARITY_THRESHOLD = 0.50


# ---------------------------------------------------------
# TEMPORARY TICKET DATABASE
# ---------------------------------------------------------
# This stores complete tickets while FastAPI is running.
# Later we can replace this with SQLite/PostgreSQL.

ticket_store = {}


# ---------------------------------------------------------
# TICKET MODEL
# ---------------------------------------------------------

class Ticket(BaseModel):

    ticket_id: str

    customer_id: Optional[str] = None

    customer_name: Optional[str] = None

    transaction_id: Optional[str] = None

    transaction_date_time: Optional[str] = None

    description: str


# ---------------------------------------------------------
# HOME
# ---------------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "AI Ticket Support API is running"
    }


# ---------------------------------------------------------
# CREATE + ANALYZE TICKET
# ---------------------------------------------------------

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


    # -----------------------------------------------------
    # MISSING INFORMATION
    # -----------------------------------------------------

    if missing_fields:

        result = {

            "ticket_id": ticket.ticket_id,

            "customer_id": ticket.customer_id,

            "customer_name": ticket.customer_name,

            "transaction_id": ticket.transaction_id,

            "transaction_date_time":
                ticket.transaction_date_time,

            "description":
                ticket.description,

            "status":
                "NEED_MORE_INFORMATION",

            "priority":
                "MEDIUM",

            "assigned_to":
                "L1_SUPPORT",

            "category":
                None,

            "error_code":
                None,

            "issue":
                ticket.description,

            "reason":
                "Required ticket information is missing.",

            "message":
                "Additional ticket information is required before analysis.",

            "missing_information":
                missing_fields

        }

        ticket_store[ticket.ticket_id] = result

        return result


    # -----------------------------------------------------
    # CREATE EMBEDDING
    # -----------------------------------------------------

    model = get_embedding_model()

    query_embedding = model.encode(
        ticket.description
    ).tolist()


    # -----------------------------------------------------
    # SEARCH CHROMADB
    # -----------------------------------------------------

    results = collection.query(

        query_embeddings=[
            query_embedding
        ],

        n_results=1
    )


    # Safety check

    if not results.get("distances"):

        result = {

            "ticket_id": ticket.ticket_id,

            "customer_id": ticket.customer_id,

            "customer_name": ticket.customer_name,

            "transaction_id": ticket.transaction_id,

            "transaction_date_time":
                ticket.transaction_date_time,

            "description":
                ticket.description,

            "status":
                "ESCALATE_L2",

            "priority":
                "HIGH",

            "assigned_to":
                "L2_SUPPORT",

            "category":
                "Unknown",

            "error_code":
                "DEMO-999",

            "issue":
                ticket.description,

            "rag_distance":
                None,

            "reason":
                "No knowledge-base result was found.",

            "message":
                "Ticket has been escalated to L2 Support for further analysis."

        }

        ticket_store[ticket.ticket_id] = result

        return result


    distance = results["distances"][0][0]


    # -----------------------------------------------------
    # UNKNOWN / LOW CONFIDENCE TICKET
    # -----------------------------------------------------

    if distance > SIMILARITY_THRESHOLD:

        result = {

            "ticket_id":
                ticket.ticket_id,

            "customer_id":
                ticket.customer_id,

            "customer_name":
                ticket.customer_name,

            "transaction_id":
                ticket.transaction_id,

            "transaction_date_time":
                ticket.transaction_date_time,

            "description":
                ticket.description,

            "status":
                "ESCALATE_L2",

            "priority":
                "HIGH",

            "assigned_to":
                "L2_SUPPORT",

            "category":
                "Unknown",

            "error_code":
                "DEMO-999",

            "issue":
                ticket.description,

            "rag_distance":
                round(distance, 4),

            "reason":
                "No reliable knowledge match was found.",

            "message":
                "Ticket has been escalated to L2 Support for further analysis."

        }


        ticket_store[ticket.ticket_id] = result

        return result


    # -----------------------------------------------------
    # RAG MATCH FOUND
    # -----------------------------------------------------

    retrieved_knowledge = (
        results["documents"][0][0]
    )


    metadata = (
        results["metadatas"][0][0]
    )


    # -----------------------------------------------------
    # GET METADATA
    # -----------------------------------------------------

    category = metadata.get(
        "category",
        "Payment"
    )

    error_code = metadata.get(
        "error_code",
        "ERR-101"
    )

    issue = metadata.get(
        "issue",
        ticket.description
    )


    # -----------------------------------------------------
    # OLLAMA PROMPT
    # -----------------------------------------------------

    prompt = f"""

You are an application support AI.

Customer Ticket:

Customer ID:
{ticket.customer_id}

Transaction ID:
{ticket.transaction_id}

Transaction Date/Time:
{ticket.transaction_date_time}

Customer Issue:
{ticket.description}


Trusted Support Knowledge:

{retrieved_knowledge}


Rules:

1. Use only the trusted support knowledge.
2. Do not invent technical information.
3. Do not expose internal system details.
4. Do not invent a resolution.
5. If the knowledge clearly matches the customer's issue,
   provide the approved resolution.
6. Keep the response short and professional.
7. The response must be suitable for the customer.

Return only the customer-facing response.

"""


    # -----------------------------------------------------
    # CALL OLLAMA
    # -----------------------------------------------------

    try:

        response = requests.post(

            "http://localhost:11434/api/generate",

            json={

                "model":
                    "llama3.2:3b",

                "prompt":
                    prompt,

                "stream":
                    False

            },

            timeout=120

        )

        response.raise_for_status()

        ollama_result = response.json()

        ai_response = (
            ollama_result
            .get("response", "")
            .strip()
        )


    except Exception as error:

        print(
            "Ollama error:",
            error
        )

        ai_response = (
            "The ticket matched the support "
            "knowledge base, but the AI response "
            "could not be generated."
        )


    # -----------------------------------------------------
    # AUTO RESOLVE RESULT
    # -----------------------------------------------------

    result = {

        "ticket_id":
            ticket.ticket_id,

        "customer_id":
            ticket.customer_id,

        "customer_name":
            ticket.customer_name,

        "transaction_id":
            ticket.transaction_id,

        "transaction_date_time":
            ticket.transaction_date_time,

        "description":
            ticket.description,

        "status":
            "AUTO_RESOLVE",

        "priority":
            "MEDIUM",

        "assigned_to":
            "AUTO_RESOLUTION",

        "category":
            category,

        "error_code":
            error_code,

        "issue":
            issue,

        "rag_distance":
            round(distance, 4),

        "reason":
            "Ticket matched an approved knowledge-base resolution.",

        "ai_response":
            ai_response,

        "message":
            "Ticket automatically resolved using the support knowledge base."

    }


    # -----------------------------------------------------
    # SAVE COMPLETE TICKET
    # -----------------------------------------------------

    ticket_store[ticket.ticket_id] = result


    return result


# ---------------------------------------------------------
# GET ALL TICKETS
# ---------------------------------------------------------

@app.get("/tickets")
def get_all_tickets():

    return list(
        ticket_store.values()
    )


# ---------------------------------------------------------
# GET ONE COMPLETE TICKET
# ---------------------------------------------------------

@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str):

    ticket = ticket_store.get(
        ticket_id
    )

    if not ticket:

        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    return ticket


# ---------------------------------------------------------
# DELETE ALL TICKETS
# ---------------------------------------------------------

@app.delete("/tickets")
def delete_all_tickets():

    ticket_store.clear()

    return {
        "message":
            "Ticket history cleared"
    }