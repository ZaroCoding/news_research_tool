"""
Sanity check for the embedding model.

Embeds three sentences and prints their cosine similarities. Two sentences
with the same meaning (but different words) should score much higher than an
unrelated sentence.

Run with:  python embed_test.py
"""

import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

# Same embedding model as the main app. Normalized vectors mean the dot
# product below is the cosine similarity.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

v1 = np.array(embeddings.embed_query("Nvidia quarterly revenue beat estimates"))
v2 = np.array(embeddings.embed_query("The chipmaker's sales were higher than analysts expected"))
v3 = np.array(embeddings.embed_query("How to bake a chocolate cake"))

print("Vector length:", len(v1))
print("v1 vs v2:", round(float(v1 @ v2), 3))  # similar meaning -> high score
print("v1 vs v3:", round(float(v1 @ v3), 3))  # unrelated -> low score
