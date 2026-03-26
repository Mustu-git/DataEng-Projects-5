"""
query.py — Natural language query interface over NYC Taxi data.

Flow:
  User question → Ollama embed → Pinecone search → Claude (RAG) → Answer

Run:
    python3 src/query.py
    python3 src/query.py --question "Which hour has the most trips?"
"""

import argparse
import logging
import requests
import anthropic
from pinecone import Pinecone
from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    OLLAMA_BASE_URL, EMBED_MODEL,
    ANTHROPIC_API_KEY, LLM_MODEL,
    TOP_K,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def embed(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def retrieve(index, question: str) -> list[str]:
    vector = embed(question)
    results = index.query(vector=vector, top_k=TOP_K, include_metadata=True)
    return [match["metadata"]["text"] for match in results["matches"]]


def answer(question: str, context_chunks: list[str]) -> str:
    context = "\n".join(f"- {c}" for c in context_chunks)
    prompt = f"""You are a data analyst assistant with access to NYC Yellow Taxi trip data.
Use the context below to answer the user's question. Be concise and specific.
If the context doesn't contain enough information, say so.

Context:
{context}

Question: {question}
"""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=LLM_MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def ask(question: str) -> str:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    log.info(f"Question: {question}")
    chunks = retrieve(index, question)
    log.info(f"Retrieved {len(chunks)} context chunks from Pinecone.")

    response = answer(question, chunks)
    return response


def interactive_loop():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    print("\nNYC Taxi RAG — Ask anything about the taxi data. Type 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        chunks = retrieve(index, question)
        log.info(f"Retrieved {len(chunks)} chunks.")
        response = answer(question, chunks)
        print(f"\nClaude: {response}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, help="Single question mode")
    args = parser.parse_args()

    if args.question:
        print(ask(args.question))
    else:
        interactive_loop()
