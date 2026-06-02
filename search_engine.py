"""
search_engine.py — Buscador semántico (Gemma ONNX instancia 2)
==============================================================
Proceso Python independiente del pipeline. Expone un único endpoint
POST /embed que recibe una query en texto, la embeda con Gemma ONNX
y devuelve el vector para que Next.js llame a Convex vectorSearch.

NO hace Late Chunking — la query es una sola oración.
NO comparte modelo ni memoria con pipeline.py.

Variables de entorno (.env.search):
  GEMMA_ONNX_PATH   /home/ubuntu/lobby-logic/models/gemma_onnx
  API_HOST          127.0.0.1
  API_PORT          8003
  API_SECRET        misma clave que los otros motores
"""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from optimum.onnxruntime import ORTModelForFeatureExtraction
from pydantic import BaseModel
from transformers import AutoTokenizer

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────

load_dotenv(os.getenv("ENV_FILE", ".env.search"))

GEMMA_ONNX_PATH = os.getenv("GEMMA_ONNX_PATH", "./models/gemma_onnx")
API_HOST        = os.getenv("API_HOST", "127.0.0.1")
API_PORT        = int(os.getenv("API_PORT", "8003"))
API_SECRET      = os.getenv("API_SECRET", "")
CORS_ORIGINS    = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("search-engine")

# ─────────────────────────────────────────────────────────────────
# Carga del modelo (una sola vez al arrancar)
# ─────────────────────────────────────────────────────────────────

logger.info("Cargando Gemma ONNX instancia 2 desde '%s'...", GEMMA_ONNX_PATH)
tokenizer = AutoTokenizer.from_pretrained(GEMMA_ONNX_PATH)
model     = ORTModelForFeatureExtraction.from_pretrained(GEMMA_ONNX_PATH)
logger.info("Gemma ONNX instancia 2: OK — motor de búsqueda listo")

# ─────────────────────────────────────────────────────────────────
# FastAPI
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title="search-engine", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    key = request.headers.get("X-API-Key", "")
    if API_SECRET and key != API_SECRET:
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


# ─────────────────────────────────────────────────────────────────
# Modelos de request / response
# ─────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query:   str
    game_id: int   # numeric_id del juego — para filtrar en Convex

class SearchResponse(BaseModel):
    query:   str
    vector:  list[float]   # 768 dimensiones
    game_id: int


# ─────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "search-engine"}


@app.post("/embed", response_model=SearchResponse)
def embed(body: SearchRequest):
    """
    Recibe una query en texto y devuelve su vector de 768 dimensiones.

    La query es una sola oración — no se hace Late Chunking.
    Se usa mean pooling sobre todos los tokens (excluidos los especiales).

    Next.js recibe el vector y llama a Convex vectorSearch directamente.
    """
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=422, detail="La query no puede estar vacía")

    query_text = body.query.strip()

    # Tokenizar
    inputs = tokenizer(
        query_text,
        return_tensors="pt",
        truncation=True,
        max_length=128,          # queries cortas — 128 es suficiente
        return_offsets_mapping=True,
    )
    offsets = inputs.pop("offset_mapping")[0].tolist()

    # Forward pass ONNX — devuelve numpy array (seq_len, 768)
    output           = model(**inputs)
    token_embeddings = output.last_hidden_state[0]  # numpy (seq_len, 768)

    # Mean pooling excluyendo tokens especiales (offset == (0,0))
    mask = [
        i for i, (tok_start, tok_end) in enumerate(offsets)
        if tok_end > 0
    ]
    if not mask:
        raise HTTPException(status_code=500, detail="No se pudieron extraer tokens")

    vector = token_embeddings[mask].mean(axis=0).tolist()  # (768,)

    logger.info("Embed OK — query='%s...' game_id=%d", query_text[:40], body.game_id)

    return SearchResponse(
        query=query_text,
        vector=vector,
        game_id=body.game_id,
    )


# ─────────────────────────────────────────────────────────────────
# Clustering acotado (Fase 0)
# ─────────────────────────────────────────────────────────────────
from clustering_core import bounded_cluster

class ClusterRequest(BaseModel):
    chunks: list[dict]
    eps: float = 0.18
    min_samples: int = 3
    max_clusters: int = 20
    target_max_size: int = 30
    prune_junk: bool = False
    use_hdbscan: bool = True

class ClusterResponse(BaseModel):
    clusters: list[dict]

@app.post("/cluster", response_model=ClusterResponse)
def cluster(body: ClusterRequest):
    if len(body.chunks) < body.min_samples:
        return ClusterResponse(clusters=[])
    clusters = bounded_cluster(
        chunks=body.chunks,
        eps=body.eps,
        min_samples=body.min_samples,
        target_max_size=body.target_max_size,
        max_clusters=body.max_clusters,
        prune_junk=body.prune_junk,
        use_hdbscan=body.use_hdbscan,
    )
    logger.info("CLUSTER OK — %d chunks → %d clusters (≤%d c/u)",
                len(body.chunks), len(clusters), body.target_max_size)
    return ClusterResponse(clusters=clusters)


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")

