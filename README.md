# RAG Chatbot — IPCC/IEA Document Retrieval

A FastAPI application that implements Retrieval-Augmented Generation (RAG) using FAISS for semantic document retrieval over IPCC and IEA climate reports.

## How It Works

1. On startup, 7 sample paragraphs from IPCC and IEA reports are embedded using `all-MiniLM-L6-v2`
2. Embeddings are indexed in a FAISS flat inner-product index (cosine similarity)
3. A POST request to `/chatbot-query` embeds the query and retrieves the top-k most relevant document chunks

## Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd rag-chatbot

# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload
```

## Usage

### Query the chatbot

```bash
curl -X POST "http://localhost:8000/chatbot-query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main causes of climate change?", "top_k": 3}'
```

### Example Response

```json
{
  "question": "What are the main causes of climate change?",
  "retrieved_chunks": [
    {
      "rank": 1,
      "text": "The Intergovernmental Panel on Climate Change (IPCC) has concluded...",
      "similarity_score": 0.8423
    },
    {
      "rank": 2,
      "text": "Global CO2 emissions from energy combustion...",
      "similarity_score": 0.7891
    },
    {
      "rank": 3,
      "text": "Extreme weather events, including heatwaves...",
      "similarity_score": 0.7654
    }
  ]
}
```

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API root and status |
| GET | `/health` | Health check and document count |
| POST | `/chatbot-query` | Query the RAG pipeline |

## Interactive Docs

Once running, visit `http://localhost:8000/docs` for the auto-generated Swagger UI.
