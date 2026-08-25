from sentence_transformers import SentenceTransformer
from knowledge_base import knowledge_base

model = SentenceTransformer("all-MiniLM-L6-v2")

for item in knowledge_base:
    text = (
        f"{item['category']} - "
        f"{item['issue']} - "
        f"{item['resolution']}"
    )

    embedding = model.encode(text)

    print("Error Code:", item["error_code"])
    print("Knowledge Text:", text)
    print("Vector Size:", len(embedding))
    print()