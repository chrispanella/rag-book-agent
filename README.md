# AI Agent – Shakespeare RAG Pipeline

A Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural-language questions about a Shakespeare corpus. Built with **LangChain**, **OpenAI**, and **Pinecone**.

## How It Works

1. **Load** – Reads `Shakespear.txt` using LangChain's `TextLoader`.
2. **Split** – Breaks the text into 1 000-character chunks with `CharacterTextSplitter`.
3. **Embed** – Converts each chunk into a vector using OpenAI's `text-embedding-3-small` model.
4. **Store** – Upserts the vectors into a Pinecone index (`shakespear-embeddings-index`).
5. **Query** – An LCEL chain retrieves the top-4 most relevant chunks and passes them, along with your question, to `gpt-4o-mini`, which answers using *only* the retrieved context.

## Prerequisites

| Requirement | Details |
|---|---|
| Python | >= 3.12, < 3.13 |
| OpenAI API key | [platform.openai.com](https://platform.openai.com/) |
| Pinecone API key | [pinecone.io](https://www.pinecone.io/) |
| Pinecone index | Named `shakespear-embeddings-index`, dimension **1536**, metric **cosine** |

## Setup

```bash
# 1. Clone the repo
git clone <repo-url> && cd ai-agent

# 2. Install dependencies (uses uv)
uv sync

# 3. Create a .env file with your API keys
cp .env.example .env   # then fill in the values
```

Your `.env` should contain:

```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pc-...
```

## Running

```bash
uv run main.py
```

On first run the script upserts all chunks into Pinecone. Subsequent runs will update existing vectors.

The default sample query is:

> *"Who says 'To be or not to be'?"*

Change the `query` variable at the bottom of `main.py` to ask your own questions.

## Project Structure

```
ai-agent/
├── main.py            # RAG pipeline (load → split → embed → store → query)
├── Shakespear.txt     # Source text (committed for learning purposes — you can add your own)
├── pyproject.toml     # Project metadata & dependencies
├── uv.lock            # Locked dependency versions
└── .env               # API keys (gitignored)
```

## Dependencies

Managed via **uv** and declared in `pyproject.toml`:

- `langchain` / `langchain-community` / `langchain-openai` / `langchain-pinecone` / `langchain-text-splitters` – LangChain ecosystem
- `pinecone[asyncio]` – Pinecone vector-database client
- `python-dotenv` – Loads `.env` variables
- `faiss-cpu` – Optional local vector similarity (not used in the current pipeline)
- `black` / `isort` – Code formatting

