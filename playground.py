"""
Playground: step-by-step walkthrough of the indexing pipeline.

Loads two sample articles, splits them into chunks, embeds them into a FAISS
index, saves it to disk, reloads it and runs a test similarity search.
This is the scratch version of rag_helper.build_index().

Run with:  python playground.py
"""

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- 1. Load sample news articles -------------------------------------------
urls = [
    "https://www.axios.com/2026/05/20/nvidia-earnings-shows-ai-demand-is-still-roaring",
    "https://www.fool.com/investing/2025/06/13/why-tesla-stock-soared-this-week",
]

loader = WebBaseLoader(urls)
docs = loader.load()

# --- 2. Split into overlapping chunks ---------------------------------------
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ".", " "],
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = splitter.split_documents(docs)

# --- 3. Embed chunks and build the FAISS index ------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.from_documents(chunks, embeddings)

# results = vectorstore.similarity_search("What was Nvidia's revenue?", k=2)

# --- 4. Save to disk, reload, and verify ------------------------------------
vectorstore.save_local("faiss_index")

loaded_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,  # safe: we created this index
)

check = loaded_store.similarity_search("Why did Tesla stock rise?", k=1)
print("Loaded store says:", check[0].metadata["source"])
