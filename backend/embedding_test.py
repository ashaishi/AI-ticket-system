from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

text = "My payment failed because I did not have enough money."

embedding = model.encode(text)

print(embedding)
print("Number of values:", len(embedding))