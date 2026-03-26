# NYC Taxi RAG Pipeline

Natural language query engine over NYC Yellow Taxi data using Retrieval-Augmented Generation (RAG).

## Architecture

```
Postgres gold tables (Projects 1-3)
        │
        ▼
[ src/embed.py ]
  Converts rows to text chunks
  Embeds via Ollama (nomic-embed-text)
  Upserts into Pinecone
        │
        ▼
Pinecone vector index (nyc-taxi-rag)
        ▲
        │  similarity search
        │
[ src/query.py ]
  Embeds user question via Ollama
  Retrieves top-5 chunks from Pinecone
  Sends context + question to Claude
        │
        ▼
Claude (claude-3-5-haiku) → Answer
```

## Stack

- **Ollama** (`nomic-embed-text`) — local embeddings
- **Pinecone** — vector store
- **Claude** (Anthropic) — LLM for Q&A
- **PostgreSQL 15** — source of gold-layer data (shared with Projects 1-3)

## Setup

### 1. Install dependencies
```bash
pip3 install -r requirements.txt
```

### 2. Pull Ollama embedding model
```bash
ollama pull nomic-embed-text
```

### 3. Configure environment variables
```bash
cp .env.example .env
# Fill in PINECONE_API_KEY and ANTHROPIC_API_KEY
```

### 4. Create Pinecone index
- Name: `nyc-taxi-rag`
- Dimensions: `768`
- Metric: `Cosine`
- Cloud: AWS `us-east-1`

### 5. Embed gold data into Pinecone
```bash
python3 src/embed.py
```

### 6. Ask questions
```bash
# Interactive mode
python3 src/query.py

# Single question
python3 src/query.py --question "Which hour has the most taxi trips?"
```

## Example questions

- "Which pickup zones have the highest demand?"
- "How does rain affect taxi trip volume?"
- "What time of day are fares highest?"
- "What was the busiest day in January 2023?"
