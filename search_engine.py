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

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize as sk_normalize

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────

load_dotenv(os.getenv("ENV_FILE", ".env.search"))

GEMMA_ONNX_PATH = os.getenv("GEMMA_ONNX_PATH", "./models/gemma_onnx")
API_HOST        = os.getenv("API_HOST", "127.0.0.1")
API_PORT        = int(os.getenv("API_PORT", "8003"))
API_SECRET      = os.getenv("API_SECRET", "")
DBSCAN_EPS      = float(os.getenv("DBSCAN_EPS", "0.18"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("search-engine")

ENV = os.getenv("ENV", "development")
CORS_ORIGINS_RAW = os.getenv("CORS_ORIGINS", "")
if ENV == "production" and not CORS_ORIGINS_RAW:
    logger.critical(
        "CORS_ORIGINS no está definida. En producción es obligatoria. "
        "Ejemplo: CORS_ORIGINS=https://www.lobbylogic.qzz.io"
    )
    sys.exit(1)
CORS_ORIGINS = CORS_ORIGINS_RAW.split(",") if CORS_ORIGINS_RAW else ["http://localhost:3000"]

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
    if ENV == "production" and not API_SECRET:
        logger.critical("API_SECRET obligatorio en produccion")
        sys.exit(1)
    if request.url.path != "/health":
        key = request.headers.get("X-API-Key", "")
        if key != API_SECRET:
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
    prompted_query = f"task: search result | query:{query_text}"
    # Tokenizar
    inputs = tokenizer(
        prompted_query,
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


class ClusterRequest(BaseModel):
    chunks: list[dict]          # [{id, chunk_text, message_id, labels, embedding}]
    eps: float = DBSCAN_EPS     # radio DBSCAN — configurable via DBSCAN_EPS en .env.search
    min_samples: int = 3        # mínimo de puntos para formar cluster
    max_clusters: int = 10      # limitar output

class ClusterResponse(BaseModel):
    clusters: list[dict]

@app.post("/cluster", response_model=ClusterResponse)
def cluster(body: ClusterRequest):
    """
    Recibe chunks con embeddings, corre DBSCAN en espacio coseno,
    devuelve clusters ordenados por tamaño descendente.
    """
    if len(body.chunks) < body.min_samples:
        return ClusterResponse(clusters=[])

    # Matriz numpy (N, 768)
    ids      = [c["id"] for c in body.chunks]
    texts    = [c["chunk_text"] for c in body.chunks]
    msg_ids  = [c["message_id"] for c in body.chunks]
    labels_l = [c["labels"] for c in body.chunks]
    X = np.array([c["embedding"] for c in body.chunks], dtype=np.float32)

    # Mitigar anisotropía (Representation Degeneration) mediante Mean Centering.
    # Los modelos compactos (Gemma, BERT) tienden a apiñar sus vectores de salida
    # en un cono hiperdimensional estrecho. Al sustraer la media global,
    # expandimos la nube de puntos y calibramos la similitud coseno.
    X_mean = X.mean(axis=0)
    X_centered = X - X_mean

    # Normalizar los vectores centrados a norma L2 de forma segura
    # (previniendo divisiones por cero si los inputs son idénticos).
    norms = np.linalg.norm(X_centered, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    X_norm = X_centered / norms

    # DBSCAN con métrica euclidiana sobre vectores centrados y normalizados.
    # En el espacio calibrado, las distancias coinciden perfectamente con los cosenos centrados.
    db = DBSCAN(eps=body.eps, min_samples=body.min_samples, metric="euclidean", n_jobs=1)
    db.fit(X_norm)
    cluster_labels = db.labels_  # -1 = ruido (no pertenece a ningún cluster)

    # Agrupar índices por cluster
    cluster_map: dict[int, list[int]] = {}
    for idx, label in enumerate(cluster_labels):
        if label == -1:
            continue
        cluster_map.setdefault(label, []).append(idx)

    # Ordenar por tamaño y limitar
    sorted_clusters = sorted(cluster_map.items(), key=lambda x: len(x[1]), reverse=True)
    sorted_clusters = sorted_clusters[:body.max_clusters]

    result = []
    for cluster_id, indices in sorted_clusters:
        # Centroide — chunk más cercano al centro del cluster en el espacio calibrado
        vecs = X_norm[indices]
        centroid = vecs.mean(axis=0)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm > 1e-9:
            centroid /= centroid_norm
        similarities = vecs @ centroid
        center_idx = indices[int(similarities.argmax())]

        # Etiquetas más frecuentes del cluster
        label_counts: dict[str, int] = {}
        for i in indices:
            for lbl in labels_l[i]:
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
        top_labels = sorted(label_counts, key=label_counts.__getitem__, reverse=True)[:3]

        # Top 5 ejemplos más cercanos al centroide
        ranked = sorted(zip(indices, similarities.tolist()), key=lambda x: x[1], reverse=True)
        examples = [
            {
                "id": ids[i],
                "text": texts[i],
                "message_id": msg_ids[i],
                "score": round(float(s), 4),
            }
            for i, s in ranked[:5]
        ]

        result.append({
            "cluster_id": int(cluster_id),
            "size": len(indices),
            "centroid_text": texts[center_idx],
            "labels": top_labels,
            "examples": examples,
        })

    logger.info("DBSCAN OK — %d chunks → %d clusters", len(body.chunks), len(result))
    return ClusterResponse(clusters=result)

# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
