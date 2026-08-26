from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import chromadb
import re


app = FastAPI(title="AI Ticket Support API")


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# CHROMADB
# =========================================================

client = chromadb.PersistentClient(
    path="./vector_store"
)

collection = client.get_or_create_collection(
    name="support_knowledge"
)


# =========================================================
# APPROVED KNOWLEDGE BASE
# =========================================================

knowledge_base = [
    {
        "error_code": "ERR-101",
        "category": "Payment",
        "issue": "Insufficient Balance",
        "resolution": "Ensure sufficient balance and retry the payment."
    },
    {
        "error_code": "ERR-202",
        "category": "Authentication",
        "issue": "Authentication Failed",
        "resolution": "Verify the credentials and retry the operation."
    },
    {
        "error_code": "ERR-303",
        "category": "Service",
        "issue": "Service Temporarily Unavailable",
        "resolution": "Wait for the service to become available and retry."
    }
]


# =========================================================
# LOAD KNOWLEDGE BASE
# =========================================================
# If the ChromaDB collection is empty, load the approved
# knowledge automatically.
#
# This is important for Render because the local
# vector_store does not exist on the Render server.
# =========================================================

if collection.count() == 0:

    for item in knowledge_base:

        text = (
            f"{item['category']} - "
            f"{item['issue']} - "
            f"{item['resolution']}"
        )

        collection.add(
            ids=[item["error_code"]],
            documents=[text],
            metadatas=[{
                "error_code": item["error_code"],
                "category": item["category"],
                "issue": item["issue"],
                "resolution": item["resolution"]
            }]
        )

    print("Knowledge base loaded successfully.")
    print(
        "Knowledge documents:",
        collection.count()
    )


# =========================================================
# CONFIGURATION
# =========================================================

SIMILARITY_THRESHOLD = 0.50

ticket_store = {}


# =========================================================
# TICKET MODEL
# =========================================================

class Ticket(BaseModel):

    ticket_id: str

    customer_id: Optional[str] = None

    customer_name: Optional[str] = None

    transaction_id: Optional[str] = None

    transaction_date_time: Optional[str] = None

    description: str


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "AI Ticket Support API is running",
        "status": "online",
        "service": "AI Ticket Support System"
    }


# =========================================================
# NORMALIZE TEXT
# =========================================================

def normalize_text(text: str):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return text


# =========================================================
# KNOWLEDGE RETRIEVAL
# =========================================================

def retrieve_knowledge(ticket_description: str):

    try:

        data = collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )

    except Exception as error:

        print(
            "ChromaDB retrieval error:",
            error
        )

        return None


    documents = data.get(
        "documents",
        []
    )

    metadatas = data.get(
        "metadatas",
        []
    )


    if not documents:

        return None


    query_words = set(
        normalize_text(
            ticket_description
        ).split()
    )


    # =====================================================
    # GENERIC WORDS
    # =====================================================

    stop_words = {

        "i",
        "my",
        "me",
        "the",
        "a",
        "an",
        "is",
        "was",
        "were",
        "am",
        "to",
        "for",
        "and",
        "or",
        "of",
        "in",
        "on",
        "with",
        "please",
        "help",
        "check",
        "what",
        "happened",
        "transaction",
        "issue",
        "problem",
        "failed",
        "failure",
        "make",
        "made",
        "tried",
        "try",
        "want",
        "need",
        "can",
        "you",
        "me",
        "this",
        "that",
        "not",
        "do",
        "does",
        "did",
        "was",
        "were"

    }


    meaningful_words = (
        query_words - stop_words
    )


    # =====================================================
    # APPROVED KEYWORDS
    # =====================================================

    knowledge_keywords = {

        "ERR-101": {

            "payment",
            "balance",
            "insufficient",
            "funds",
            "declined",
            "decline"

        },

        "ERR-202": {

            "authentication",
            "authenticated",
            "credential",
            "credentials",
            "login",
            "password",
            "username",
            "signin",
            "sign",
            "access"

        },

        "ERR-303": {

            "service",
            "unavailable",
            "outage",
            "down",
            "temporarily",
            "server",
            "technical",
            "maintenance"

        }

    }


    best_match = None

    best_score = 0


    # =====================================================
    # SEARCH KNOWLEDGE
    # =====================================================

    for index, document in enumerate(documents):

        metadata = {}

        if index < len(metadatas):

            metadata = (
                metadatas[index]
                or {}
            )


        error_code = metadata.get(
            "error_code",
            "DEMO-999"
        )


        allowed_keywords = (
            knowledge_keywords.get(
                error_code,
                set()
            )
        )


        keyword_matches = (
            meaningful_words.intersection(
                allowed_keywords
            )
        )


        keyword_score = len(
            keyword_matches
        )


        document_words = set(
            normalize_text(
                document
            ).split()
        )


        document_matches = (
            meaningful_words.intersection(
                document_words
            )
        )


        document_score = len(
            document_matches
        )


        score = max(
            keyword_score,
            document_score
        )


        if score > best_score:

            best_score = score

            best_match = {

                "document":
                    document,

                "metadata":
                    metadata,

                "score":
                    score

            }


    # =====================================================
    # NO MATCH
    # =====================================================

    if best_match is None:

        return None


    # Require at least TWO meaningful matching words.

    if best_score < 2:

        return None


    return best_match


# =========================================================
# CUSTOMER RESPONSE
# =========================================================

def generate_customer_response(
    category: str,
    issue: str,
    resolution: str
):

    return (
        f"We identified your issue as "
        f"{category} - {issue}. "
        f"{resolution}"
    )


# =========================================================
# CREATE TICKET
# =========================================================

@app.post("/tickets")
def create_ticket(ticket: Ticket):


    # =====================================================
    # REQUIRED INFORMATION
    # =====================================================

    required_fields = [

        "customer_id",
        "transaction_id",
        "transaction_date_time"

    ]


    missing_fields = []


    for field in required_fields:

        value = getattr(
            ticket,
            field
        )


        if not value:

            missing_fields.append(
                field
            )


    # =====================================================
    # NEED MORE INFORMATION
    # =====================================================

    if missing_fields:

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

            "rag_score":
                0,

            "reason":
                "Required ticket information is missing.",

            "message":
                "Additional ticket information is required before analysis.",

            "missing_information":
                missing_fields

        }


        ticket_store[
            ticket.ticket_id
        ] = result


        return result


    # =====================================================
    # RETRIEVE KNOWLEDGE
    # =====================================================

    retrieved = retrieve_knowledge(
        ticket.description
    )


    # =====================================================
    # NO MATCH → L2
    # =====================================================

    if retrieved is None:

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

            "rag_score":
                0,

            "reason":
                "No reliable approved knowledge-base match was found.",

            "message":
                "Ticket has been escalated to L2 Support for further analysis."

        }


        ticket_store[
            ticket.ticket_id
        ] = result


        return result


    # =====================================================
    # KNOWLEDGE FOUND
    # =====================================================

    retrieved_knowledge = (
        retrieved["document"]
    )


    metadata = (
        retrieved["metadata"]
    )


    rag_score = (
        retrieved["score"]
    )


    category = metadata.get(
        "category",
        "Unknown"
    )


    error_code = metadata.get(
        "error_code",
        "DEMO-999"
    )


    issue = metadata.get(
        "issue",
        ticket.description
    )


    # =====================================================
    # APPROVED RESOLUTION
    # =====================================================

    resolution = ""


    if error_code == "ERR-101":

        resolution = (
            "Ensure sufficient balance "
            "and retry the payment."
        )


    elif error_code == "ERR-202":

        resolution = (
            "Verify the credentials "
            "and retry the operation."
        )


    elif error_code == "ERR-303":

        resolution = (
            "Wait for the service to become "
            "available and retry."
        )


    else:

        # Unknown error code must go to L2.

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
                category,

            "error_code":
                error_code,

            "issue":
                issue,

            "rag_score":
                rag_score,

            "retrieved_knowledge":
                retrieved_knowledge,

            "reason":
                "Knowledge-base match does not have an approved automatic resolution.",

            "message":
                "Ticket has been escalated to L2 Support for further analysis."

        }


        ticket_store[
            ticket.ticket_id
        ] = result


        return result


    # =====================================================
    # AUTO RESOLVE
    # =====================================================

    ai_response = generate_customer_response(

        category,

        issue,

        resolution

    )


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

        "rag_score":
            rag_score,

        "retrieved_knowledge":
            retrieved_knowledge,

        "resolution":
            resolution,

        "reason":
            "Ticket matched an approved knowledge-base resolution.",

        "ai_response":
            ai_response,

        "message":
            "Ticket automatically resolved using the support knowledge base."

    }


    # =====================================================
    # SAVE TICKET
    # =====================================================

    ticket_store[
        ticket.ticket_id
    ] = result


    return result


# =========================================================
# GET ALL TICKETS
# =========================================================

@app.get("/tickets")
def get_all_tickets():

    return list(
        ticket_store.values()
    )


# =========================================================
# GET ONE TICKET
# =========================================================

@app.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str
):

    ticket = ticket_store.get(
        ticket_id
    )


    if not ticket:

        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )


    return ticket


# =========================================================
# DELETE ALL TICKETS
# =========================================================

@app.delete("/tickets")
def delete_all_tickets():

    ticket_store.clear()


    return {

        "message":
            "Ticket history cleared"

    }