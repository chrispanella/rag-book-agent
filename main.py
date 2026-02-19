"""
RAG (Retrieval-Augmented Generation) pipeline using LangChain, OpenAI, and Pinecone.

This script:
  1. Loads a text file (Shakespeare corpus).
  2. Splits it into manageable chunks.
  3. Embeds those chunks with OpenAI's embedding model.
  4. Stores / upserts the vectors into a Pinecone index.
  5. Builds an LCEL RAG chain that retrieves relevant context and answers
     questions grounded strictly in the source text.
"""

import os

# ── Document loading & splitting ─────────────────────────────────────────────
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# ── Embeddings & Chat model ──────────────────────────────────────────────────
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# ── LCEL building blocks ─────────────────────────────────────────────────────
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# ── Pinecone vector store ────────────────────────────────────────────────────
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

# ── Environment variables (.env) ─────────────────────────────────────────────
from dotenv import load_dotenv

load_dotenv()  # reads OPENAI_API_KEY and PINECONE_API_KEY from .env

if __name__ == "__main__":
    print("Starting RAG agent...")

    # ── Step 1: Load the source document ─────────────────────────────────────
    # TextLoader reads a plain-text file and wraps each file in a Document obj.
    loader = TextLoader("Shakespear.txt", encoding="utf-8")
    documents = loader.load()

    # ── Step 2: Split into chunks ────────────────────────────────────────────
    # CharacterTextSplitter breaks long text into fixed-size chunks so each
    # chunk fits within the embedding model's token limit and keeps retrieval
    # results focused.
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from the source document.")

    # ── Step 3: Create the embedding model ───────────────────────────────────
    # The embedding dimension must match the Pinecone index dimension.
    # "text-embedding-3-small" produces 1536-dimensional vectors by default.
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    # ── Step 4: Connect to Pinecone and build the vector store ───────────────
    # Pinecone client authenticates with the API key, then we reference
    # an existing index by name.
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index("shakespear-embeddings-index")

    # Wrap the Pinecone index in LangChain's vector-store abstraction so we
    # can use it as a retriever in the chain.
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    # Upsert (insert or update) all chunks into the index.
    # Safe to run repeatedly — existing vectors with the same IDs are updated.
    vectorstore.add_documents(chunks)

    # Create a retriever that returns the top-k most similar chunks for a
    # given query.  k=4 means we pull in four chunks of context.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # ── Step 5: Build the LCEL RAG chain ─────────────────────────────────────
    # The prompt instructs the LLM to answer using ONLY the retrieved context,
    # preventing hallucination outside the source material.
    prompt = ChatPromptTemplate.from_template(
        "Answer the question using ONLY the context.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )

    # The chat model that generates the final answer.
    llm = ChatOpenAI(model="gpt-4o-mini")

    # LCEL (LangChain Expression Language) chain:
    #   1. "context" key  → retriever fetches relevant chunks
    #   2. "question" key → RunnablePassthrough forwards the raw query string
    #   3. prompt          → formats context + question into the template
    #   4. llm             → generates the answer
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    # ── Run a sample query ───────────────────────────────────────────────────
    query = "Who says 'To be or not to be'?"
    response = rag_chain.invoke(query)
    print(response.content)
