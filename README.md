\# AI Ticket Support System



An AI-assisted application support system using RAG, ChromaDB, Sentence Transformers, Ollama, FastAPI, and a web-based support console.



\## Features



\- RAG-based ticket analysis

\- ChromaDB vector search

\- Sentence Transformer embeddings

\- Ollama LLM integration

\- Automatic resolution of known issues

\- L2 escalation for unknown issues

\- Missing-information validation

\- Ticket dashboard

\- Automatic sample ticket generation

\- FastAPI REST API

\- Swagger API documentation



\## Workflow



Customer Ticket  

→ FastAPI  

→ Validation  

→ Embeddings  

→ ChromaDB  

→ Similarity Decision  

→ Ollama  

→ AUTO\_RESOLVE / ESCALATE\_L2 / NEED\_MORE\_INFORMATION



\## Technologies



\- Python

\- FastAPI

\- ChromaDB

\- Sentence Transformers

\- Ollama

\- HTML

\- JavaScript



\## Project Structure



```text

AI-ticket-system/

├── backend/

│   ├── main.py

│   ├── requirements.txt

│   ├── knowledge\_base.py

│   ├── vector\_database.py

│   ├── create\_embeddings.py

│   └── ...

├── frontend/

│   └── index.html

├── README.md

└── .gitignore

