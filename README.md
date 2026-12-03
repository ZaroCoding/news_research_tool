# News Research Tool 📈

A Streamlit app that lets you ask questions about news articles. Paste a few article URLs, and the app builds a searchable index from them. Ask a question and a large language model (LLM) answers using only the text of those articles, with links to the sources.

Built with LangChain, FAISS, Hugging Face sentence-transformers and Groq.

## How it works

1. **Load:** `WebBaseLoader` downloads each URL and extracts the article text.
2. **Split:** `RecursiveCharacterTextSplitter` breaks the text into 1000-character chunks that overlap by 200 characters.
3. **Embed and store:** `all-MiniLM-L6-v2` turns each chunk into a vector, and the vectors are saved in a local FAISS index (`faiss_index/`).
4. **Retrieve and answer:** your question is embedded, the 4 most similar chunks are retrieved, and the LLM (`openai/gpt-oss-120b` on Groq) answers from that context only. If the answer isn't in the articles, it says "I don't know."

## Project structure

| File | Purpose |
| --- | --- |
| `main.py` | Streamlit UI |
| `rag_helper.py` | Indexing and question-answering logic |
| `playground.py` | Step-by-step walkthrough of the indexing pipeline |
| `embed_test.py` | Quick check that the embeddings capture meaning |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for your API key |

## Setup

```bash
git clone https://github.com/ZaroCoding/news_research_tool.git
cd news_research_tool

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your [Groq API key](https://console.groq.com/keys):

```
GROQ_API_KEY=your_groq_api_key_here
```

## Usage

```bash
streamlit run main.py
```

1. Enter up to three news article URLs in the sidebar.
2. Click **Process URLs** and wait for the index to build.
3. Type a question, such as "What was Nvidia's revenue?"

The embedding model (about 90 MB) downloads automatically the first time you run the app.

## Notes

- The FAISS index is stored with pickle, so the app loads it with `allow_dangerous_deserialization=True`. Only load indexes that this app created.
- Processing new URLs replaces the previous index.
