from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import chromadb
import re


app = FastAPI(title="AI Ticket Support API")


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# CHROMADB CONFIGURATION
# ---------------------------------------------------------

client = chromadb.PersistentClient(
    path="./vector_store"
)

collection = client.get_collection(
    name="support_knowledge"
)


# ---------------------------------------------------------
# SIMILARITY / MATCHING CONFIGURATION
# ---------------------------------------------------------

SIMILARITY_THRESHOLD = 0.50


# ---------------------------------------------------------
# TEMPORARY TICKET DATABASE
# ---------------------------------------------------------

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
        "message": "AI Ticket Support API is running",
        "status": "online",
        "service": "AI Ticket Support System"
    }


# ---------------------------------------------------------
# NORMALIZE TEXT
# ---------------------------------------------------------

def normalize_text(text: str):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return text


# ---------------------------------------------------------
# LIGHTWEIGHT RAG RETRIEVAL
# ---------------------------------------------------------
#
# Instead of loading SentenceTransformer/PyTorch,
# this deployment retrieves the most relevant document
# from the ChromaDB knowledge base using keyword matching.
#
# This keeps the public Render service lightweight.
# ---------------------------------------------------------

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


    best_match = None
    best_score = 0


    for index, document in enumerate(documents):

        document_words = set(
            normalize_text(
                document
            ).split()
        )


        common_words = (
            query_words
            .intersection(document_words)
        )


        score = len(common_words)


        if score > best_score:

            best_score = score

            metadata = {}

            if index < len(metadatas):

                metadata = (
                    metadatas[index]
                    or {}
                )


            best_match = {

                "document":
                    document,

                "metadata":
                    metadata,

                "score":
                    score

            }


    if best_match is None:

        return None


    # Require at least one meaningful match

    if best_score == 0:

        return None


    return best_match


# ---------------------------------------------------------
# GENERATE CUSTOMER RESPONSE
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# CREATE + ANALYZE TICKET
# ---------------------------------------------------------

@app.post("/tickets")
def create_ticket(ticket: Ticket):


    # -----------------------------------------------------
    # REQUIRED INFORMATION
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # NEED MORE INFORMATION
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # RETRIEVE KNOWLEDGE
    # -----------------------------------------------------

    retrieved = retrieve_knowledge(
        ticket.description
    )


    # -----------------------------------------------------
    # NO KNOWLEDGE MATCH
    # -----------------------------------------------------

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
                "No reliable knowledge-base match was found.",

            "message":
                "Ticket has been escalated to L2 Support for further analysis."

        }


        ticket_store[
            ticket.ticket_id
        ] = result


        return result


    # -----------------------------------------------------
    # RETRIEVED KNOWLEDGE
    # -----------------------------------------------------

    retrieved_knowledge = (
        retrieved["document"]
    )


    metadata = (
        retrieved["metadata"]
    )


    rag_score = (
        retrieved["score"]
    )


    # -----------------------------------------------------
    # GET METADATA
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # APPROVED RESOLUTION
    # -----------------------------------------------------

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

        resolution = (
            "Please contact support "
            "for further assistance."
        )


    # -----------------------------------------------------
    # AUTO RESOLUTION
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # SAVE TICKET
    # -----------------------------------------------------

    ticket_store[
        ticket.ticket_id
    ] = result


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
# GET ONE TICKET
# ---------------------------------------------------------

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
