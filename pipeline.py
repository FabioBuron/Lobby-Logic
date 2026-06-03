"""
pipeline.py — Pipeline central de procesamiento
================================================
Consume las tres colas Redis (discord:messages, steam:messages, reddit:messages),
ejecuta las 7 fases de la arquitectura y escribe resultados a Convex.

Fases:
  0 — Ingesta y deserialización
  1 — Firewall heurístico
  2 — Reconstrucción de contexto
  3 — Late Chunking con Gemma-300m ONNX
  4 — Caché semántica con Qdrant
  5 — Clasificación multi-label con mmBERT
  6 — Batching transaccional a Convex
  7 — Evaluación de alertas (best-effort, tras confirmación de Convex)

Variables de entorno (.env.pipeline):
  REDIS_URL                 redis://localhost:6379
  REDIS_QUEUES              discord:messages,steam:messages,reddit:messages
  REDIS_BLPOP_TIMEOUT       5
  GEMMA_ONNX_PATH           /home/ubuntu/lobby-logic/models/gemma_onnx
  MMBERT_PATH               /home/ubuntu/lobby-logic/models/mmbert
  SPACY_MODEL               en_core_web_sm
  QDRANT_URL                http://localhost:6333
  QDRANT_COLLECTION         chunks
  QDRANT_SCORE_THRESHOLD    0.88
  CONVEX_URL                https://TU_DEPLOYMENT.convex.cloud
  CONVEX_SITE_URL     = os.getenv("CONVEX_SITE_URL", "")
  BATCH_SIZE                5
  LOW_CONFIDENCE_THRESHOLD  0.46
  THRESHOLD_BUG             0.77
  THRESHOLD_BALANCE         0.61
  THRESHOLD_CRITICISM       0.47
  THRESHOLD_SUGGESTION      0.54
  THRESHOLD_APPRECIATION    0.78
  THRESHOLD_PERFORMANCE     0.76
  THRESHOLD_JUNK            0.68
  THRESHOLD_GENERIC         0.65
  API_SECRET
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import httpx
import redis
import spacy
from spacy.language import Language
import torch
from dotenv import load_dotenv
from optimum.onnxruntime import ORTModelForFeatureExtraction
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Configuración de logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("pipeline")

# ─────────────────────────────────────────────────────────────────────────────
# Carga de variables de entorno
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv(os.getenv("ENV_FILE", ".env.pipeline"))

API_SECRET          = os.getenv("API_SECRET", "")

REDIS_URL               = os.getenv("REDIS_URL", "redis://localhost:6379")
REDIS_QUEUES_RAW        = os.getenv("REDIS_QUEUES", "discord:messages,steam:messages,reddit:messages")
REDIS_QUEUES            = [q.strip() for q in REDIS_QUEUES_RAW.split(",")]
REDIS_BLPOP_TIMEOUT     = int(os.getenv("REDIS_BLPOP_TIMEOUT", "5"))

GEMMA_ONNX_PATH         = os.getenv("GEMMA_ONNX_PATH", "./models/gemma_onnx")
MMBERT_PATH             = os.getenv("MMBERT_PATH", "./models/mmbert")
SPACY_MODEL             = os.getenv("SPACY_MODEL", "xx_sent_ud_sm")
# xx_sent_ud_sm = modelo multilingual de spaCy — cubre español e inglés
# El sistema procesa mensajes en ambos idiomas (Steam EN, Discord/Reddit ES+EN)
# en_core_web_sm solo cubre inglés — incorrecto para este sistema

QDRANT_URL              = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION       = os.getenv("QDRANT_COLLECTION", "chunks")
QDRANT_SCORE_THRESHOLD  = float(os.getenv("QDRANT_SCORE_THRESHOLD", "0.88"))

CONVEX_URL              = os.getenv("CONVEX_URL", "")
CONVEX_SITE_URL         = os.getenv("CONVEX_SITE_URL", "")


BATCH_SIZE              = int(os.getenv("BATCH_SIZE", "5"))
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.46"))
MAX_LABELS_PER_CHUNK = int(os.getenv("MAX_LABELS_PER_CHUNK", "3"))
AMBIGUITY_MAX_ACTIVE = int(os.getenv("AMBIGUITY_MAX_ACTIVE", "3"))

CACHE_MIN_SCORE     = float(os.getenv("CACHE_MIN_SCORE", "0.97"))
CACHE_MIN_WORDS     = int(os.getenv("CACHE_MIN_WORDS", "4"))
CACHE_MIN_JACCARD   = float(os.getenv("CACHE_MIN_JACCARD", "0.8"))

# Umbrales por etiqueta optimizados en validación (F1 máximo por clase)
# Reemplaza el umbral global 0.5 — cada etiqueta tiene su distribución propia
MMBERT_THRESHOLDS: dict[str, float] = {
    "Bug": float(os.getenv("THRESHOLD_BUG",          "0.77")),
    "Balance": float(os.getenv("THRESHOLD_BALANCE",       "0.61")),
    "Criticism": float(os.getenv("THRESHOLD_CRITICISM",     "0.47")),
    "Suggestion": float(os.getenv("THRESHOLD_SUGGESTION",    "0.54")),
    "Appreciation": float(os.getenv("THRESHOLD_APPRECIATION",  "0.78")),
    "Performance": float(os.getenv("THRESHOLD_PERFORMANCE",   "0.76")),
    "Junk": float(os.getenv("THRESHOLD_JUNK",          "0.68")),
    "Generic":    float(os.getenv("THRESHOLD_GENERIC",   "0.65")),
}

LABEL_NAMES = ["bug", "balance", "criticism", "suggestion", "appreciation", "performance", "junk", "generic"]

LABEL_MAP_TO_CONVEX = {
    "bug": "Bug",
    "balance": "Balance",
    "criticism": "Criticism",
    "suggestion": "Suggestion",
    "appreciation": "Appreciation",
    "performance": "Performance",
    "junk": "Junk",
    "generic": "Generic"
}


# ─────────────────────────────────────────────────────────────────────────────
# Firewall: datos de la Fase 1
# ─────────────────────────────────────────────────────────────────────────────

JUNK_TERMS: set[str] = {
    "gg", "ggs", "ok", "okay", "lol", "lmao", "xd", "xdd", "lmfao",
    "kek", "rofl", "omg", "omfg", "wtf", "bruh", "bro", "dude",
    "yes", "no", "yep", "nope", "nah", "yea", "yeah", "hmm",
    "haha", "hehe", "hihi", "jaja", "lel", "poggers", "pog",
    "noice", "nice", "cool", "great", "good", "bad", "meh",
    "trash", "garbage", "cope", "seethe", "based", "cringe",
    "f", "rip", "oof", "ez", "ezpz", "izi", "+1", "-1",
    "same", "this", "true", "facts", "real",
}

# Emoji unicode regex
_EMOJI_RE = re.compile(
    "[\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"
    "\u3030"
    "]+",
    flags=re.UNICODE,
)


# ─────────────────────────────────────────────────────────────────────────────
# Tipos de resultado interno
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_text: str
    vector: list[float]          # 768 dim
    char_start: int
    char_end: int
    embedding_method: str = "late"
    labels: list[str] = field(default_factory=list)
    confidence_scores: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    low_confidence: bool | None = None
    low_confidence_reason: str | None = None


@dataclass
class ProcessedMessage:
    message: dict[str, Any]      # payload completo del scraper
    chunks: list[Chunk]
    low_confidence: bool = False
    pipeline_phase: int = 6      # 6 = completado

# ─────────────────────────────────────────────────────────────────────────────
# Clase helper
# ─────────────────────────────────────────────────────────────────────────────
def _drop_none(d: dict) -> dict:
    """Elimina claves con valor None para que Convex no reciba null en campos opcionales."""
    return {k: v for k, v in d.items() if v is not None}
# ─────────────────────────────────────────────────────────────────────────────
# Componente spaCy para segmentación de oraciones robusta y determinista
# ─────────────────────────────────────────────────────────────────────────────
@Language.component("custom_sentencizer")
def custom_sentencizer(doc):
    """
    Segmentador de oraciones rule-based altamente robusto para chat informal.
    Establece límites de oración en el token inmediatamente posterior a cualquier token
    que termine con '.', '!' o '?'. Esto maneja casos como 'run..' o 'ryze. con'
    sin importar la capitalización de la siguiente palabra.
    """
    if len(doc) > 0:
        doc[0].is_sent_start = True
    for i, token in enumerate(doc[:-1]):
        text = token.text.strip()
        if any(text.endswith(c) for c in (".", "!", "?")):
            doc[i+1].is_sent_start = True
        else:
            if doc[i+1].is_sent_start is None:
                doc[i+1].is_sent_start = False
    return doc

# ─────────────────────────────────────────────────────────────────────────────
# Clase principal del pipeline
# ─────────────────────────────────────────────────────────────────────────────


class Pipeline:
    def __init__(self) -> None:
        self._running = True
        self._batch_buffer: list[ProcessedMessage] = []

        # Conexiones — se inicializan en setup()
        self.redis_client: redis.Redis | None = None
        self.qdrant_client: QdrantClient | None = None
        self.http_client: httpx.Client | None = None

        # Modelos
        self.gemma_tokenizer = None
        self.gemma_model = None
        self.mmbert_tokenizer = None
        self.mmbert_model = None
        self.nlp = None          # spaCy

        # Señales
        signal.signal(signal.SIGTERM, self._handle_sigterm)
        signal.signal(signal.SIGINT, self._handle_sigterm)

    # ── Ciclo de vida ─────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Inicializa todas las conexiones y carga los modelos en memoria."""

        # Redis
        logger.info("Conectando a Redis...")
        self.redis_client = redis.from_url(REDIS_URL, decode_responses=True)
        self.redis_client.ping()
        logger.info("Redis: OK")

        # Qdrant
        logger.info("Conectando a Qdrant...")
        self.qdrant_client = QdrantClient(url=QDRANT_URL)
        collections = [c.name for c in self.qdrant_client.get_collections().collections]
        if QDRANT_COLLECTION not in collections:
            raise RuntimeError(
                f"Colección '{QDRANT_COLLECTION}' no existe en Qdrant. "
                "Ejecútala antes: ver Paso 3.4 de la guía."
            )
        logger.info("Qdrant: OK (colección '%s' encontrada)", QDRANT_COLLECTION)

        # HTTP client para Convex
        if not CONVEX_SITE_URL:
            logger.warning(
                "CONVEX_SITE_URL  vacíos — "
                "los datos procesados NO se enviarán a Convex."
            )
        self.http_client = httpx.Client(
            timeout=30.0,
            headers={
                "Content-Type": "application/json",
            },
        )

        # spaCy: usar modelo en blanco con sentencizer personalizado para máxima rapidez y robustez
        logger.info("Cargando spaCy sentencizer (blank)...")
        self.nlp = spacy.blank("xx")
        self.nlp.add_pipe("custom_sentencizer")
        logger.info("spaCy sentencizer: OK")

        # Gemma ONNX
        logger.info("Cargando Gemma ONNX desde '%s'...", GEMMA_ONNX_PATH)
        self.gemma_tokenizer = AutoTokenizer.from_pretrained(GEMMA_ONNX_PATH)
        self.gemma_model = ORTModelForFeatureExtraction.from_pretrained(GEMMA_ONNX_PATH)
        logger.info("Gemma ONNX: OK")

        # mmBERT
        logger.info("Cargando mmBERT desde '%s'...", MMBERT_PATH)
        self.mmbert_tokenizer = AutoTokenizer.from_pretrained(MMBERT_PATH)
        self.mmbert_model = AutoModelForSequenceClassification.from_pretrained(MMBERT_PATH)
        self.mmbert_model.eval()
        
        # Alineación de etiquetas
        from label_core import resolve_index_map
        id2label = getattr(self.mmbert_model.config, "id2label", None)
        self.idx_to_convex = resolve_index_map(id2label)         # orden REAL del modelo
        if self.mmbert_model.config.num_labels != len(self.idx_to_convex):
            raise RuntimeError("num_labels del modelo no coincide con las etiquetas esperadas")
        logger.info("Orden de etiquetas mmBERT: %s", self.idx_to_convex)
        # Cuantización dinámica int8 — reduce el modelo 4x y latencia ~2x en CPU
        # con pérdida típica <1% F1. Si notas degradación, comentar este bloque.
        #try:
        #    self.mmbert_model = torch.quantization.quantize_dynamic(
        #        self.mmbert_model,
        #        {torch.nn.Linear},
        #        dtype=torch.qint8,
        #    )
        #    logger.info("mmBERT cuantizado a int8")
        #except Exception as e:
        #    logger.warning("No se pudo cuantizar mmBERT, sigo con fp32:%s", e)
        logger.info("mmBERT: OK")

        logger.info("Pipeline listo. Esperando mensajes en Redis...")

    def run(self) -> None:
        """Bucle principal de consumo de Redis."""
        while self._running:
            try:
                # blpop rotatorio sobre las 3 colas, timeout configurable
                result = self.redis_client.blpop(REDIS_QUEUES, timeout=REDIS_BLPOP_TIMEOUT)
                if result is None:
                    # Timeout — no había mensajes, aprovechar para flush
                    if self._batch_buffer:
                        self._flush_batch()
                    continue

                _queue_, raw_json = result
                self._process_one(raw_json)

            except redis.exceptions.RedisError as exc:
                logger.error("Error Redis: %s — reintentando en 5s", exc)
                time.sleep(5)
            except Exception as exc:
                logger.exception("Error inesperado procesando mensaje: %s", exc)

        # Al salir del bucle, flush del buffer pendiente
        if self._batch_buffer:
            logger.info("Flush final del buffer antes de salir...")
            self._flush_batch()

    def teardown(self) -> None:
        if self.http_client:
            self.http_client.close()
        logger.info("Pipeline detenido limpiamente.")

    def _handle_sigterm(self, _sig, _frame) -> None:
        logger.info("Señal de parada recibida — terminando tras el mensaje actual...")
        self._running = False

    # ── Procesamiento de un único mensaje ────────────────────────────────────

    def _process_one(self, raw_json: str) -> None:
        # FASE 0 — Ingesta y deserialización
        try:
            msg = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            logger.warning("JSON inválido, descartando: %s", exc)
            return

        source_type = self._detect_source(msg)
        if source_type == "unknown":
            logger.warning("Descartando mensaje con tipo de origen desconocido: %s", msg)
            return

        message_id = self._make_message_id(msg, source_type)
        logger.debug("Procesando %s %s", source_type, message_id)

        # FASE 1 — Firewall heurístico
        if not self._firewall(msg.get("text", "")):
            logger.info(f"DROP firewall: {message_id} texto: {msg.get('text', '')[:80]}")
            return

        # FASE 2 — Reconstrucción de contexto
        full_text = self._build_full_text(msg)

        # FASE 3 — Late Chunking
        chunks = self._late_chunking(full_text)
        if not chunks:
            logger.debug("Sin chunks tras Late Chunking: %s", message_id)
            return

        # FASES 4 + 5 — Caché Qdrant + mmBERT
        chunks = self._classify_chunks(
            chunks,
            game_id=int(msg.get("game_id") or 0),
            message_id=message_id,
            full_text=full_text,
        )

        # Calcular low_confidence a nivel de mensaje: OR de sus chunks
        low_confidence = any(c.low_confidence for c in chunks)

        processed = ProcessedMessage(
            message=msg,
            chunks=chunks,
            low_confidence=low_confidence,
        )

        # FASE 6 — Batching
        self._batch_buffer.append(processed)
        if len(self._batch_buffer) >= BATCH_SIZE:
            self._flush_batch()

    # ── Fase 0 helpers ───────────────────────────────────────────────────────

    def _detect_source(self, msg: dict) -> str:
        t = msg.get("type", "")
        if t == "message":
            return "discord"
        if t == "review":
            return "steam"
        if t in ("post", "comment"):
            return "reddit"
        return "unknown"

    def _make_message_id(self, msg: dict, source_type: str) -> str:
        raw = msg.get("message_id") or msg.get("id") or str(uuid4())
        return f"{source_type}:{raw}"

    # ── Fase 1 — Firewall heurístico ─────────────────────────────────────────

    def _firewall(self, text: str) -> bool:
        """
        Devuelve True si el mensaje PASA el firewall (debe procesarse).
        Devuelve False si debe descartarse (DROP).
        """
        if not text or not text.strip():
            return False

        # Regla 1: Longitud mínima de 3 palabras
        words = text.split()
        if len(words) < 3:
            return False

        # Regla 2: Texto compuesto solo por términos de basura
        lower_words = {w.lower().strip(".,!?;:\"'()[]") for w in words}
        if lower_words.issubset(JUNK_TERMS):
            return False

        # Regla 3: Solo emojis (tras eliminar espacios y emojis, queda vacío)
        stripped = _EMOJI_RE.sub("", text).strip()
        if not stripped:
            return False

        # Regla 4: Sin palabras alfanuméricas reconocibles
        # (al menos 1 token con 2+ letras)
        has_word = any(
            sum(1 for c in w if c.isalpha()) >= 2
            for w in words
        )
        if not has_word:
            return False

        return True

    # ── Fase 2 — Reconstrucción de contexto ──────────────────────────────────

    def _build_full_text(self, msg: dict) -> str:
        """
        Concatena el contexto previo al texto principal.
        Si el mensaje Discord incluye channel_name (use_name_as_context=True
        en el scraper), se añade como prefijo antes de embedar y clasificar.
        El campo text de Convex se preserva limpio — el prefijo solo entra
        en el texto que va a Gemma y mmBERT.
        """
        context: list[dict] = msg.get("context") or []
        text: str = msg.get("text", "").strip()

        parts = []

        # Prefijo de canal — solo si el scraper lo envía explícitamente
        # (use_name_as_context=True para ese canal en discord_monitor.db)
        channel_name = msg.get("channel_name")
        if channel_name:
            parts.append(f"[#{channel_name}]")

        # Contexto previo ordenado del más antiguo al más reciente
        if context:
            context_parts = [
                c.get("text", "").strip()
                for c in context
                if c.get("text", "").strip()
            ]
            if context_parts:
                parts.extend(context_parts)

        parts.append(text)
        return "\n---MSG_SEP---\n".join(parts)

    # ── Fase 3 — Late Chunking ────────────────────────────────────────────────

    def _late_chunking(self, full_text: str) -> list[Chunk]:
        """
        Implementa Late Chunking:
          1. Forward pass global de Gemma ONNX para obtener token embeddings
             con atención sobre todo el documento.
          2. Segmentación de oraciones con spaCy (solo detecta límites char).
          3. Cruce por offset_mapping para seleccionar tokens de cada oración.
          4. Mean pooling por oración → vector 768 dim con contexto heredado.

        Caso especial: si el texto supera ~480 tokens, se divide por párrafos
        y cada párrafo se procesa de forma independiente.
        """
        # Heurística barata antes de tokenizar: ~1.3 tokens por palabra.
        # Evita tokenizar sin límite textos enormes (reviews con markdown, etc.)
        sep = "\n---MSG_SEP---\n"
        real_text_start = full_text.rfind(sep)
        real_offset = (real_text_start + len(sep)) if real_text_start != -1 else 0
        
        estimated_tokens = len(full_text.split()) * 1.3
        if estimated_tokens > 480:
            chunks = self._late_chunking_long(full_text)
        else:
            chunks = self._late_chunking_single(full_text)

        return [c for c in chunks if c.char_start >= real_offset]
      
    def _late_chunking_single(self, text: str) -> list[Chunk]:
        """Late Chunking para un único bloque de texto (≤ 480 tokens estimados)."""
        PROMPT = "title: none | text: "
        prefixed = PROMPT + text
        offset = len(PROMPT)  # desplazamiento de caracteres introducido por el prompt
        # Tokenización con offset_mapping
        inputs = self.gemma_tokenizer(
            prefixed,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
        )
        offsets = inputs.pop("offset_mapping")[0].tolist()   # (seq_len, 2)

        # Forward pass ONNX.
        # IMPORTANTE: ORTModelForFeatureExtraction devuelve numpy arrays,
        # NO tensores PyTorch. Operamos directamente con numpy para evitar
        # la conversión innecesaria numpy → list → tensor.
        output = self.gemma_model(**inputs)
        token_embeddings = output.last_hidden_state[0]       # numpy (seq_len, 768)

        # Segmentación híbrida: por líneas (\n) y luego spaCy dentro de cada línea
        sentences = []
        lines = text.split("\n")
        current_offset = 0
        for line in lines:
            line_len = len(line)
            if line.strip():
                # Segmentar con spaCy dentro de la línea
                doc = self.nlp(line)
                line_sents = [
                    (s.start_char + current_offset, s.end_char + current_offset, s.text.strip())
                    for s in doc.sents
                    if len(s.text.strip()) > 0
                ]
                # Fallback por línea: si spaCy descarta la línea pero no está vacía,
                # generamos un chunk de fallback con la línea completa.
                # Establecer el límite a 0 caracteres para que NUNCA se descarte.
                if not line_sents and len(line.strip()) > 0:
                    line_sents = [(current_offset, current_offset + line_len, line.strip())]
                sentences.extend(line_sents)
            current_offset += line_len + 1 # +1 por el \n

        # Fallback global: si no queda absolutamente nada, usar el texto completo
        if not sentences and text.strip():
            sentences = [(0, len(text), text.strip())]

        chunks: list[Chunk] = []
        for sent_start, sent_end, sent_text in sentences:
            # Desplazar los spans de oración por el prompt y excluir la región del prompt.
            abs_start = sent_start + offset
            abs_end   = sent_end + offset
            # Seleccionar tokens que caen dentro del span de la oración.
            # tok_end > 0 excluye tokens especiales [CLS]/[PAD] con offset (0, 0).
            mask = [
                i for i, (tok_start, tok_end) in enumerate(offsets)
                if tok_start >= max(0, abs_start - 1) and tok_end <= abs_end and tok_end > offset
            ]
            if not mask:
                continue

            # Mean pooling sobre numpy — más eficiente que ir a torch
            chunk_vec = token_embeddings[mask].mean(axis=0).tolist()  # (768,)

            chunks.append(Chunk(
                chunk_text=sent_text,
                vector=chunk_vec,
                char_start=sent_start,
                char_end=sent_end,
                embedding_method="late",
            ))

        return chunks

    def _late_chunking_long(self, full_text: str) -> list[Chunk]:
        """
        Documentos largos (> 480 tokens estimados): divide por párrafos y aplica
        Late Chunking independientemente a cada párrafo.
        Los vectores dentro de un párrafo heredan el contexto del párrafo.

        El char_offset se calcula con str.find() desde la posición anterior
        para ser robusto ante separadores con más de 2 newlines consecutivos.
        """
        # Primero extraer solo el texto real (después del último separador)
        sep = "\n---MSG_SEP---\n"
        last_sep = full_text.rfind(sep)
        real_offset = (last_sep + len(sep)) if last_sep != -1 else 0
        real_text = full_text[real_offset:]
        paragraphs = [p.strip() for p in real_text.split("\n\n") if p.strip()]

        if not paragraphs:
            paragraphs = [real_text]

        all_chunks: list[Chunk] = []
        search_from = real_offset  # posición en full_text desde donde buscar el párrafo

        for para in paragraphs:
            para_chunks = self._late_chunking_single(para)

            # Calcular la posición real del párrafo en el texto completo.
            # Esto es correcto aunque haya \n\n\n o espacios extra entre párrafos.
            para_start = full_text.find(para, search_from)
            if para_start == -1:
                # Fallback: si find falla (no debería), ajuste aproximado
                para_start = search_from

            for chunk in para_chunks:
                chunk.char_start += para_start
                chunk.char_end   += para_start
            all_chunks.extend(para_chunks)

            # Avanzar el cursor más allá del párrafo actual
            search_from = para_start + len(para)

        return all_chunks

    # ── Fases 4 + 5 — Caché + Clasificación ──────────────────────────────────

    def _classify_chunks(
        self,
        chunks: list[Chunk],
        game_id: int,
        message_id: str,
        full_text: str = "",
    ) -> list[Chunk]:
        """
        Para cada chunk:
          - Fase 4: busca en Qdrant. Si HIT copia las etiquetas.
          - Fase 5: si MISS, clasifica con mmBERT y hace upsert en Qdrant.
        """
        miss_indices: list[int] = []

        # Fase 4 — Búsqueda en caché Qdrant
        for i, chunk in enumerate(chunks):
            # Bypass para arte ASCII, Braille y chunks sin caracteres alfanuméricos (puros símbolos)
            text_clean = chunk.chunk_text.strip()
            is_junk = False
            if not text_clean:
                is_junk = True
            elif not any(char.isalnum() for char in text_clean):
                is_junk = True
            else:
                braille_or_block_count = sum(
                    1 for char in text_clean 
                    if ('\u2800' <= char <= '\u28FF') or ('\u2500' <= char <= '\u259F')
                )
                if braille_or_block_count > 0:
                    alnum_count = sum(1 for char in text_clean if char.isalnum())
                    total_non_space = sum(1 for char in text_clean if not char.isspace())
                    if total_non_space > 0 and (alnum_count / total_non_space) < 0.20:
                        is_junk = True
            
            if is_junk:
                chunk.labels = ["Junk"]
                chunk.confidence_scores = {
                    "Bug": 0.0, "Balance": 0.0, "Criticism": 0.0, "Suggestion": 0.0,
                    "Appreciation": 0.0, "Performance": 0.0, "Junk": 1.0, "Generic": 0.0
                }
                chunk.low_confidence = False
                chunk.low_confidence_reason = None
                chunk.cache_hit = True
                logger.info("Bypass de Junk para arte ASCII/Braille en chunk: '%s...'", chunk.chunk_text[:40])
                continue

            try:
                results = self.qdrant_client.query_points(
                    collection_name=QDRANT_COLLECTION,
                    query=chunk.vector,
                    limit=1,
                    score_threshold=QDRANT_SCORE_THRESHOLD,
                ).points
            except Exception as exc:
                logger.warning("Error consultando Qdrant (tratado como cache miss): %s", exc)
                results = []
            
            from label_core import cache_hit_acceptable
            payload = results[0].payload or {} if results else {}
            if results and "confidence_scores" in payload and cache_hit_acceptable(
                chunk.chunk_text,
                payload.get("chunk_text") or "",
                results[0].score,
                min_score=CACHE_MIN_SCORE,
                min_words=CACHE_MIN_WORDS,
                min_jaccard=CACHE_MIN_JACCARD
            ):
                # HIT — copiar etiquetas de la caché y normalizar claves a PascalCase (Warning Juez B)
                from label_core import LABEL_MAP_TO_CONVEX
                raw_labels = payload.get("labels", [])
                chunk.labels = [LABEL_MAP_TO_CONVEX.get(l.lower(), l) for l in raw_labels]
                
                raw_scores = payload.get("confidence_scores", {})
                chunk.confidence_scores = {
                    LABEL_MAP_TO_CONVEX.get(k.lower(), k): v
                    for k, v in raw_scores.items()
                }
                
                # Cargar campos de baja confianza si están en caché (fallback a cálculo local si no existen)
                if "low_confidence" in payload:
                    chunk.low_confidence = payload["low_confidence"]
                    chunk.low_confidence_reason = payload.get("low_confidence_reason")
                else:
                    from label_core import resolve_chunk_labels
                    labels, low_conf, reason = resolve_chunk_labels(
                        chunk.confidence_scores,
                        thresholds=MMBERT_THRESHOLDS,
                        max_labels=MAX_LABELS_PER_CHUNK,
                        ambiguity_max_active=AMBIGUITY_MAX_ACTIVE
                    )
                    chunk.labels = labels
                    chunk.low_confidence = low_conf
                    chunk.low_confidence_reason = reason
                    
                    # Guardar el recálculo de vuelta en Qdrant para evitar recalcular de nuevo en el futuro (Juez B)
                    try:
                        self.qdrant_client.upsert(
                            collection_name=QDRANT_COLLECTION,
                            points=[PointStruct(
                                id=results[0].id,
                                vector=chunk.vector,
                                payload={
                                    "chunk_text":        chunk.chunk_text,
                                    "labels":            chunk.labels,
                                    "confidence_scores": chunk.confidence_scores,
                                    "low_confidence":    chunk.low_confidence,
                                    "low_confidence_reason": chunk.low_confidence_reason,
                                    "message_id":        payload.get("message_id") or message_id,
                                    "game_id":           payload.get("game_id") or game_id,
                                    "embedding_method":  payload.get("embedding_method") or chunk.embedding_method,
                                },
                            )],
                        )
                        logger.info("Backfill de campos de confianza en Qdrant OK para chunk legacy: '%s...'", chunk.chunk_text[:40])
                    except Exception as exc:
                        logger.warning("Fallo al escribir backfill en Qdrant para chunk legacy: %s", exc)
                    
                chunk.cache_hit         = True
                logger.debug("Qdrant HIT para chunk: '%s...'", chunk.chunk_text[:40])
            else:
                # MISS — necesita mmBERT
                chunk.cache_hit = False
                miss_indices.append(i)

        if not miss_indices:
            return chunks

        # Fase 5 — mmBERT en batch para todos los MISS
        miss_texts = []
        real_offset = 0
        if full_text:
            sep = "\n---MSG_SEP---\n"
            real_text_start = full_text.rfind(sep)
            if real_text_start != -1:
                real_offset = real_text_start + len(sep)

        for i in miss_indices:
            c = chunks[i]
            if full_text and real_offset > 0:
                context_prefix = full_text[:real_offset].strip()
                # Limpiar los delimitadores de mensajes para mmBERT
                context_clean = " ".join([
                    p.strip() for p in context_prefix.split("---MSG_SEP---")
                    if p.strip()
                ])
                # Evitar truncar el chunk actual cortando el contexto por la izquierda si es muy largo (Warning C)
                context_words = context_clean.split()
                if len(context_words) > 250:
                    context_clean = "... " + " ".join(context_words[-250:])
                miss_texts.append(f"{context_clean} {c.chunk_text}")
            else:
                miss_texts.append(c.chunk_text)

        # Tokenizar en batch (padding + truncation)
        encoded = self.mmbert_tokenizer(
            miss_texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        with torch.no_grad():
            logits = self.mmbert_model(**encoded).logits # (n_miss, 8)

        probs = torch.sigmoid(logits).tolist()  # (n_miss, 8)

        from label_core import resolve_chunk_labels
        for idx_in_miss, chunk_idx in enumerate(miss_indices):
            chunk = chunks[chunk_idx]
            prob_row = probs[idx_in_miss]

            confidence_scores = {
                self.idx_to_convex[j]: round(prob_row[j], 4)
                for j in range(len(prob_row))
            }
            
            labels, low_conf, reason = resolve_chunk_labels(
                confidence_scores,
                thresholds=MMBERT_THRESHOLDS,
                max_labels=MAX_LABELS_PER_CHUNK,
                ambiguity_max_active=AMBIGUITY_MAX_ACTIVE
            )

            chunk.labels            = labels
            chunk.confidence_scores = confidence_scores
            chunk.low_confidence    = low_conf
            chunk.low_confidence_reason = reason

            # Upsert en Qdrant para futuros cache hits
            try:
                self.qdrant_client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=[PointStruct(
                        id=str(uuid4()),
                        vector=chunk.vector,
                        payload={
                            "chunk_text":        chunk.chunk_text,
                            "labels":            chunk.labels,
                            "confidence_scores": chunk.confidence_scores,
                            "low_confidence":    chunk.low_confidence,
                            "low_confidence_reason": chunk.low_confidence_reason,
                            "message_id":        message_id,
                            "game_id":           game_id,
                            "embedding_method":  chunk.embedding_method,
                        },
                    )],
                )
                logger.debug("Qdrant upsert OK para chunk: '%s...'", chunk.chunk_text[:40])
            except Exception as exc:
                logger.warning("Qdrant upsert falló: %s", exc)

        return chunks

    # ── Fase 6 — Batching a Convex ────────────────────────────────────────────

    def _flush_batch(self) -> None:
        """
        Envía el buffer acumulado a Convex con una única Mutation.
        El buffer se limpia siempre, aunque falle el envío, para no
        bloquear el pipeline indefinidamente.
        """
        if not self._batch_buffer:
            return

        items = []
        for pm in self._batch_buffer:
            source_type = self._detect_source(pm.message)
            game_id = int(pm.message.get("game_id") or 0)
            msg_payload = self._build_convex_message(pm.message, source_type, pm.low_confidence)
            items.append({
                "source_type": msg_payload["source_type"],
                "source_id":   msg_payload["source_id"],
                "game_id":     game_id,
                "timestamp":   msg_payload["timestamp"],
                "message": {k: v for k, v in msg_payload.items() if k not in {"source_type", "source_id", "game_id", "timestamp"}},
                "chunks": self._build_convex_chunks(pm.chunks, game_id),
            })

        logger.info("Enviando batch de %d mensajes a Convex...", len(items))

        if CONVEX_SITE_URL:
            try:
                result = self._send_to_convex(items)
                logger.info("Convex batch OK (%d mensajes)", len(items))
                self._batch_buffer.clear()
            except httpx.HTTPStatusError as exc:
                logger.error("Error HTTP enviando a Convex (%d mensajes): %s", len(items), exc)
                # Si es un error del cliente (4xx, excepto 429), limpiar buffer ya que es un error de validación/datos permanente
                if 400 <= exc.response.status_code < 500 and exc.response.status_code != 429:
                    logger.error("Error permanente 4xx detectado. Descartando lote para evitar bloqueo indefinido de la ingesta.")
                    self._batch_buffer.clear()
                # De lo contrario (5xx o 429), no limpiar para poder reintentar
            except Exception as exc:
                logger.error("Error inesperado enviando a Convex (%d mensajes NO enviados): %s", len(items), exc)
                # No limpiar para reintentar (por ejemplo, fallos de red o de conexión)
        else:
            logger.critical("CONVEX_SITE_URL vacio: no se puede enviar a Convex")
            # Modo dry-run: loguear resumen sin enviar
            if os.getenv("ENV") == "production":
                raise RuntimeError("CONVEX_SITE_URL obligatorio en produccion")
            # Solo en desarrollo dry-run explicito.  
            self._batch_buffer.clear()

    def _build_convex_message(
        self,
        msg: dict,
        source_type: str,
        low_confidence: bool,
    ) -> dict:
        """
        Construye el payload para la tabla `messages` de Convex.
        Mapea los campos del dataclass del scraper al esquema Convex.
        """
        raw_text = msg.get("text", "").strip()
        context = msg.get("context") or []

        base = {
            "source_type":     source_type,
            "source_id":       f"{msg.get('type')}:{msg.get('id')}" if source_type == "reddit" else str(msg.get("message_id") or msg.get("id") or ""),
            "game_id":         int(msg.get("game_id") or 0),
            "text":            raw_text,
            "timestamp":       int(msg.get("timestamp") or 0),
            "fetched_at":      int(msg.get("fetched_at") or 0),
            "low_confidence":  low_confidence,
            "pipeline_phase":  6,
        }

        if context:
            context_strings = [
                c.get("text", "").strip()
                for c in context
                if c.get("text", "").strip()
            ]
            if context_strings:
                base["context_json"] = json.dumps(context_strings)


          
        if source_type == "discord":
            base.update({
                "channel_id":      msg.get("channel_id"),
                "channel_name":    msg.get("channel_name"),
                "guild_id":        msg.get("guild_id"),
                "is_reply":        msg.get("is_reply", False),
                "reply_to_id":     msg.get("reply_to_id"),
                "has_attachments": msg.get("has_attachments", False),
            })

        elif source_type == "steam":
            base.update({
                "app_id":          msg.get("app_id"),
                "recommended":     msg.get("recommended"),
                "hours_played":    msg.get("hours_played"),
                "score":           msg.get("score"),
                "url":             msg.get("url"),
                "early_access":    msg.get("early_access", False),
                "language":        msg.get("language"),
            })

        elif source_type == "reddit":
            base.update({
                "parent_id":       msg.get("parent_id"),
                "reddit_type":     msg.get("type"),     # "post" | "comment"
                "url":             msg.get("url"),
                "score":           msg.get("score"),
            })

        return _drop_none(base)

    def _build_convex_chunks(self, chunks: list[Chunk], game_id: int) -> list[dict]:
        """
        Construye el payload para la tabla `chunks` de Convex.
        Incluye el vector completo de 768 dims para vectorSearch y
        game_id para el índice by_game_label y el vectorIndex filtrado.
        """
        return [
            _drop_none({
                "chunk_index":        i,
                "chunk_text":         c.chunk_text,
                "embedding":          c.vector,          # 768 floats
                "labels":             c.labels,
                "confidence_scores":  c.confidence_scores,
                "cache_hit":          c.cache_hit,
                "embedding_method":   c.embedding_method,
                "low_confidence":     c.low_confidence,
                "low_confidence_reason": c.low_confidence_reason,
                "game_id":            game_id,
            })
            for i, c in enumerate(chunks)
        ]


    def _send_to_convex(self, items: list) -> dict:
        """
        Envía el batch al httpAction POST /ingest en CONVEX_SITE_URL.
        El httpAction autentica con API_SECRET en el header y llama internamente
        a insertBatchInternal y checkAlertsInternal.
        """
        url = f"{CONVEX_SITE_URL.rstrip('/')}/ingest"
        resp = self.http_client.post(
            url,
            headers={
                "X-API-Key": API_SECRET,
                "Content-Type": "application/json",
            },
            json={"messages": items},
        )
        if not resp.is_success:
            try:
                error_body = resp.json()
                error_msg = error_body.get("message") or error_body.get("error") or resp.text
            except Exception:
                error_msg = resp.text[:500]
            raise httpx.HTTPStatusError(
                f"Convex ingest {resp.status_code}: {error_msg}",
                request=resp.request,
                response=resp,
            )
        return resp.json()



# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    pipeline = Pipeline()
    try:
        pipeline.setup()
        pipeline.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.exception("Error fatal en el pipeline: %s", exc)
        sys.exit(1)
    finally:
        pipeline.teardown()


if __name__ == "__main__":
    main()
