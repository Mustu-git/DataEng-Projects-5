"""
Shared configuration for the RAG pipeline.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# PostgreSQL (shared with Projects 1-4)
DB_URL = "postgresql://taxi_user:taxi_pass@localhost:5433/taxi_db"

# Pinecone
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "nyc-taxi-rag"
PINECONE_DIMENSION = 768        # nomic-embed-text output dimension
PINECONE_METRIC = "cosine"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"  # ollama pull nomic-embed-text

# Anthropic / Claude
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = "claude-haiku-4-5-20251001"  # fast + cheap for Q&A

# RAG
TOP_K = 5  # number of Pinecone chunks to inject as context
