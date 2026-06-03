
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

app = FastAPI(title="RAG Chatbot - IPCC/IEA Document Retrieval")

# ── Sample Documents ──────────────────────────────────────────────────────────
DOCUMENTS = [
    "The Intergovernmental Panel on Climate Change (IPCC) has concluded that human influence has warmed the atmosphere, ocean, and land. Widespread and rapid changes in the atmosphere, ocean, cryosphere, and biosphere have occurred. Global surface temperature increased faster since 1970 than in any other 50-year period over at least the last 2000 years.",

    "According to the IEA, global CO2 emissions from energy combustion and industrial processes rebounded to 36.8 Gt in 2021, their highest ever level. This was driven by the global economy growing by 5.9% in 2021 as it rebounded from the COVID-19 pandemic, with most of the emissions growth coming from coal combustion.",

    "Limiting global warming to 1.5°C requires rapid, far-reaching and unprecedented changes in all aspects of society, according to the IPCC. With clear benefits to people and natural ecosystems, limiting global warming to 1.5°C compared to 2°C could go hand in hand with ensuring a more sustainable and equitable society.",

    "The IEA Net Zero by 2050 roadmap shows that the pathway to net zero emissions globally by 2050 is narrow but still achievable. It requires a historic clean energy expansion, including solar and wind capacity additions of over 1,000 GW per year by 2030, alongside rapid deployment of energy efficiency measures across buildings, transport, and industry.",

    "Renewable energy sources, including solar, wind, hydro, and geothermal, are central to decarbonizing the global energy system. The IPCC reports that renewable energy technologies have seen dramatic cost reductions over the past decade, with solar PV costs falling by around 90% since 2010, making them competitive with fossil fuels in many markets.",

    "Extreme weather events, including heatwaves, heavy precipitation, droughts, and tropical cyclones, have become more frequent and intense due to climate change. The IPCC Sixth Assessment Report states that climate change has already caused substantial damages and increasingly irreversible losses in terrestrial, freshwater, and coastal and open ocean marine ecosystems.",

    "Carbon capture and storage (CCS) technologies, alongside nature-based solutions such as reforestation and soil carbon sequestration, are identified by both the IPCC and IEA as necessary components of achieving net zero emissions. The scale of deployment required is significant, with the IEA estimating that CCS will need to capture over 1.6 Gt of CO2 per year by 2030 in the net zero scenario."
]

# ── Load Model and Build FAISS Index on Startup ───────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Building FAISS index from documents...")
doc_embeddings = model.encode(DOCUMENTS, convert_to_numpy=True)
doc_embeddings = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity on normalized vectors
index.add(doc_embeddings)
print(f"FAISS index built with {index.ntotal} documents.")

# ── Request/Response Models ───────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class DocumentChunk(BaseModel):
    rank: int
    text: str
    similarity_score: float

class QueryResponse(BaseModel):
    question: str
    retrieved_chunks: list[DocumentChunk]

# ── Endpoint ──────────────────────────────────────────────────────────────────
@app.post("/chatbot-query", response_model=QueryResponse)
async def chatbot_query(request: QueryRequest):
    query_embedding = model.encode([request.question], convert_to_numpy=True)
    query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)

    scores, indices = index.search(query_embedding, request.top_k)

    chunks = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        chunks.append(DocumentChunk(
            rank=rank + 1,
            text=DOCUMENTS[idx],
            similarity_score=round(float(score), 4)
        ))

    return QueryResponse(question=request.question, retrieved_chunks=chunks)

@app.get("/")
async def root():
    return {"message": "RAG Chatbot API is running. POST to /chatbot-query with a question."}

@app.get("/health")
async def health():
    return {"status": "healthy", "documents_indexed": index.ntotal}
