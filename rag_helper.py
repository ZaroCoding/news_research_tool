"""
RAG (Retrieval-Augmented Generation) helpers for the News Research Tool.

Pipeline:
    1. build_index(urls)        - load articles -> split into chunks ->
                                  embed -> save a FAISS vector index to disk.
    2. answer_question(query)   - load the index -> retrieve the top chunks ->
                                  ask the LLM to answer using only that context.
"""

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Read GROQ_API_KEY (and any other settings) from the .env file.
load_dotenv()

# Folder where the FAISS index is saved and loaded from.
INDEX_PATH = "faiss_index"

# Local sentence-transformer model that turns text into 384-dim vectors.
# Normalizing makes the dot product equal to cosine similarity.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

# LLM served by Groq. Low temperature keeps answers factual and consistent.
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)

# Prompt that restricts the model to the retrieved context to reduce
# hallucinations.
prompt = PromptTemplate.from_template(
    """Answer the question using only the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}"""
)


def format_docs(docs):
    """Join retrieved document chunks into one context string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_index(urls):
    """Load the given article URLs, chunk and embed them, and save a FAISS index.

    Returns the number of chunks stored in the index.
    """
    # Download each web page and extract its text.
    docs = WebBaseLoader(urls).load()

    # Split long articles into overlapping ~1000-character chunks, preferring
    # to break on paragraphs, then lines, then sentences, then words.
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)

    # Embed every chunk and persist the vector index so it survives restarts.
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_PATH)

    return len(chunks)


def answer_question(question):
    """Answer a question from the saved index.

    Returns a tuple of (answer_text, sorted list of source URLs).
    """
    # allow_dangerous_deserialization is needed because the index metadata is
    # stored as a pickle. Only load indexes this app created itself.
    vectorstore = FAISS.load_local(
        INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    # Retrieve the 4 chunks most similar to the question.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # LCEL chain:
    #   question -> {"docs": retrieved chunks, "question": question}
    #            -> add "context" (chunks joined into a string)
    #            -> add "answer"  (prompt -> LLM -> plain string)
    # Keeping "docs" in the output lets us report the sources afterwards.
    chain = (
        {"docs": retriever, "question": RunnablePassthrough()}
        | RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | RunnablePassthrough.assign(answer=prompt | llm | StrOutputParser())
    )

    result = chain.invoke(question)
    # Deduplicate source URLs from the retrieved chunks.
    sources = sorted({doc.metadata["source"] for doc in result["docs"]})
    return result["answer"], sources


if __name__ == "__main__":
    # Quick manual test: requires an index already built in INDEX_PATH.
    answer, sources = answer_question("What was Nvidia's revenue?")
    print(answer)
    print(sources)
