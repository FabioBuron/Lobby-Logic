"""
steam_monitor.py — v3
=====================
Fixes aplicados v2 (audit anterior):
  - [BUG#1]  Database._write_lock
  - [BUG#6]  last_review_utc con suelo
  - [BUG#10] Import urlencode eliminado
  - [BUG#12] Limpieza periódica de sent_reviews por antigüedad
  - [BUG#18] dotenv

Fixes aplicados v3 (audit profunda):
  - [V4#3]   _filter_unsent en chunks de 500.
  - [V4#4]   _process_app: try/finally para garantizar publish_many.
  - [V4#5]   publish_many: log con conteo ante errores.
  - [V4#7]   _first_call: tras esperar por 429, no doblar el sleep.
  - [V4#8]   success != 1 ahora se reintenta (puede ser transitorio).
  - [V4#10]  HTTPAdapter explícito con pool reducido.
  - [V4#14]  PRAGMA wal_checkpoint(TRUNCATE) tras cada ciclo.

Dependencias:
  pip install requests redis schedule fastapi uvicorn pydantic python-dotenv
"""

import json
import logging
import os
import signal
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Optional

from dotenv import load_dotenv
load_dotenv(os.getenv("ENV_FILE", ".env.steam"))

import redis
import requests
import schedule
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

# ─────────────────────────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────────────────────────

CYCLE_HOURS              = int(os.getenv("CYCLE_HOURS", "10"))
REDIS_QUEUE_KEY          = os.getenv("REDIS_QUEUE_KEY", "steam:messages")
REDIS_URL                = os.getenv("REDIS_URL", "redis://localhost:6379")
DB_PATH                  = os.getenv("DB_PATH", "steam_monitor.db")
API_HOST                 = os.getenv("API_HOST", "0.0.0.0")
API_PORT                 = int(os.getenv("API_PORT", "8001"))
STEAM_DELAY_SECONDS      = float(os.getenv("STEAM_DELAY_SECONDS", "1.5"))
STEAM_LANGUAGE           = os.getenv("STEAM_LANGUAGE", "all")
REVIEWS_PER_PAGE         = min(int(os.getenv("REVIEWS_PER_PAGE", "100")), 100)
# [BUG#12] Reviews más viejas de este umbral se purgan de sent_reviews
SENT_REVIEWS_MAX_AGE     = int(os.getenv("SENT_REVIEWS_MAX_AGE", 7 * 86400))
API_SECRET               = os.getenv("API_SECRET", "")

# ─────────────────────────────────────────────────────────────────
# Logging para PM2
# ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout, force=True,
)
sys.stdout.reconfigure(line_buffering=True)
logger = logging.getLogger("steam_monitor")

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
# Mensaje publicado en Redis
# ─────────────────────────────────────────────────────────────────

@dataclass
class SteamMessage:
    """
    type        : siempre "review"
    game_id     : ID del juego en el SaaS
    app_id      : AppID de Steam
    id          : recommendationid de Steam
    recommended : True = positiva, False = negativa
    text        : cuerpo de la review
    hours_played: horas jugadas al escribir la review
    score       : votes_up recibidos
    timestamp   : timestamp_created original de Steam
    fetched_at  : unix timestamp del scrape
    url         : enlace directo a la review
    language    : idioma de la review
    early_access: True si escrita en Early Access
    """
    type: str
    game_id: int
    app_id: int
    id: str
    recommended: bool
    text: str
    hours_played: float
    score: int
    timestamp: int
    fetched_at: int
    url: str
    language: str
    early_access: bool


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _safe_int(value, default: int = 0) -> int:
    if value is None: return default
    try: return int(value)
    except (TypeError, ValueError): return default

def _safe_float(value, default: float = 0.0) -> float:
    if value is None: return default
    try: return float(value)
    except (TypeError, ValueError): return default

def _is_empty_review(text: Optional[str]) -> bool:
    if text is None: return True
    return text.strip() == ""

def _build_review_url(app_id: int, recommendation_id: str) -> str:
    return f"https://store.steampowered.com/app/{app_id}/#app_reviews_{recommendation_id}"


# ─────────────────────────────────────────────────────────────────
# Cliente HTTP
# ─────────────────────────────────────────────────────────────────

class SteamClient:
    BASE_URL = "https://store.steampowered.com/appreviews"

    def __init__(self, delay: float = 1.5, max_retries: int = 3):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "SteamMonitor/1.0"
        # [V4#10] Pool reducido: solo un dominio, requests secuenciales.
        adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1)
        self.session.mount("https://", adapter)
        self._first_call = True

    def get_reviews(self, app_id, cursor="*", language="all", num_per_page=100):
        if not self._first_call:
            time.sleep(self.delay)
        self._first_call = False

        params = {
            "json": 1, "filter": "recent", "language": language,
            "cursor": cursor, "num_per_page": num_per_page,
            "purchase_type": "all",
        }
        url = f"{self.BASE_URL}/{app_id}"

        for attempt in range(self.max_retries):
            if attempt > 0:
                time.sleep(self.delay)
            try:
                r = self.session.get(url, params=params, timeout=15)
                if r.status_code == 200:
                    data = r.json()
                    if data.get("success") == 1:
                        return data
                    # [V4#8] success != 1 puede ser transitorio (rate limit
                    # interno de Steam, mantenimiento). Reintentar en lugar
                    # de abandonar inmediatamente.
                    logger.warning(
                        f"Steam success!=1 para app_id={app_id} "
                        f"(intento {attempt+1}/{self.max_retries})"
                    )
                    continue
                if r.status_code == 429:
                    wait = (2 ** attempt) * 30
                    logger.warning(f"Rate limited app_id={app_id}. Esperando {wait}s")
                    time.sleep(wait)
                    # [V4#7] No doblar el sleep tras backoff de 429
                    self._first_call = True
                    continue
                if r.status_code in (400, 404):
                    logger.error(f"HTTP {r.status_code} (definitivo) app_id={app_id}")
                    return None
                logger.warning(f"HTTP {r.status_code} app_id={app_id} (intento {attempt+1})")
            except requests.RequestException as e:
                logger.error(f"Error de red app_id={app_id} (intento {attempt+1}): {e}")
                time.sleep(5)
        logger.error(f"Todos los reintentos fallaron app_id={app_id}")
        return None


# ─────────────────────────────────────────────────────────────────
# Publisher → Redis
# ─────────────────────────────────────────────────────────────────

class MessagePublisher:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client

    def publish_many(self, messages: list[SteamMessage]):
        if not messages: return
        count = len(messages)
        try:
            pipe = self.redis.pipeline()
            for msg in messages:
                pipe.rpush(REDIS_QUEUE_KEY, json.dumps(asdict(msg)))
            pipe.execute()
            logger.info(f"Publicados {count} mensajes en Redis")
        except redis.RedisError as e:
            # [V4#5] Loguear cuántos se intentaron enviar para diagnóstico
            # de pérdidas parciales (los mensajes ya están sent en SQLite).
            logger.exception(f"Error publicando {count} mensajes en Redis: {e}")
            raise


def make_redis_client(url: str) -> redis.Redis:
    return redis.from_url(
        url, decode_responses=False, socket_keepalive=True,
        socket_connect_timeout=5, socket_timeout=10,
        retry_on_timeout=True, health_check_interval=30,
    )


# ─────────────────────────────────────────────────────────────────
# Fetcher de reviews
# ─────────────────────────────────────────────────────────────────

class ReviewFetcher:
    def __init__(self, client: SteamClient):
        self.client = client

    def fetch_new_reviews(self, app_id, since_utc, language="all"):
        reviews = []
        cursor = "*"
        while True:
            data = self.client.get_reviews(
                app_id=app_id, cursor=cursor,
                language=language, num_per_page=REVIEWS_PER_PAGE,
            )
            if not data: break
            batch = data.get("reviews", [])
            if not batch: break

            stop = False
            for raw in batch:
                created = _safe_int(raw.get("timestamp_created"), default=0)
                if created <= since_utc:
                    stop = True
                    break
                normalized = self._normalize(raw, app_id)
                if normalized:
                    reviews.append(normalized)

            if stop or len(batch) < REVIEWS_PER_PAGE: break
            next_cursor = data.get("cursor")
            if not next_cursor or next_cursor == cursor: break
            cursor = next_cursor
        return reviews

    def _normalize(self, raw, app_id):
        text = raw.get("review", "")
        if _is_empty_review(text): return None
        rec_id = str(raw.get("recommendationid", ""))
        if not rec_id: return None
        author = raw.get("author", {})
        minutes = _safe_int(author.get("playtime_at_review"), default=0)
        if "written_during_early_access" not in raw:
            logger.warning(
                "Steam JSON sin 'written_during_early_access' "
                "— review_id=%s app_id=%s. Posible cambio de schema.",
                rec_id, app_id
        )
        return {
            "id":           rec_id,
            "app_id":       app_id,
            "recommended":  bool(raw.get("voted_up", False)),
            "text":         text.strip(),
            "hours_played": round(minutes / 60, 1),
            "score":        _safe_int(raw.get("votes_up"), default=0),
            "timestamp":    _safe_int(raw.get("timestamp_created"), default=0),
            "language":     raw.get("language", "unknown"),
            "early_access": bool(raw.get("written_during_early_access", False)),
            "url":          _build_review_url(app_id, rec_id),
        }


# ─────────────────────────────────────────────────────────────────
# SQLite con conexión por hilo + WAL + write lock  [BUG#1]
# ─────────────────────────────────────────────────────────────────

class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        self._write_lock = threading.Lock()  # [BUG#1]
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(
            self.db_path, timeout=30.0,
            isolation_level=None, check_same_thread=True,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def conn(self):
        if not hasattr(self._local, "connection"):
            self._local.connection = self._connect()
        yield self._local.connection

    @contextmanager
    def transaction(self):
        with self._write_lock:  # [BUG#1]
            with self.conn() as c:
                try:
                    c.execute("BEGIN")
                    yield c
                    c.execute("COMMIT")
                except Exception:
                    c.execute("ROLLBACK")
                    raise

    def _init_schema(self):
        with self.conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS games (
                    game_id    INTEGER NOT NULL,
                    app_id     INTEGER NOT NULL,
                    active     BOOLEAN NOT NULL DEFAULT TRUE,
                    start_hour INTEGER NOT NULL DEFAULT 9,
                    PRIMARY KEY (game_id, app_id)
                );
                CREATE TABLE IF NOT EXISTS app_state (
                    app_id          INTEGER PRIMARY KEY,
                    last_run_at     INTEGER NOT NULL,
                    last_review_utc INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sent_reviews (
                    id         TEXT    PRIMARY KEY,
                    app_id     INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sent_reviews_app
                    ON sent_reviews(app_id);
                -- [BUG#12] Índice para limpieza por antigüedad
                CREATE INDEX IF NOT EXISTS idx_sent_reviews_created
                    ON sent_reviews(created_at);
            """)
            # Migración defensiva para BDs existentes sin start_hour
            try:
                c.execute("ALTER TABLE games ADD COLUMN start_hour INTEGER NOT NULL DEFAULT 9")
            except Exception:
                pass  # columna ya existe — OK

    def wal_checkpoint(self):
        # [V4#14] Trunca el archivo .db-wal cuando ha crecido.
        with self.conn() as c:
            try:
                c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass


# ─────────────────────────────────────────────────────────────────
# Orquestador principal
# ─────────────────────────────────────────────────────────────────

class SteamMonitor:
    def __init__(self, db: Database, publisher: MessagePublisher):
        self.db = db
        self.client = SteamClient(delay=STEAM_DELAY_SECONDS)
        self.fetcher = ReviewFetcher(self.client)
        self.publisher = publisher
        self._stop_requested = threading.Event()

    def request_stop(self):
        self._stop_requested.set()
        logger.info("Parada solicitada")

    @property
    def should_stop(self): return self._stop_requested.is_set()

    def run_cycle(self):
        if self.should_stop: return
        games = self._get_active_games()
        logger.info(f"Iniciando ciclo para {len(games)} pares game/app_id")
        for game_id, app_id in games:
            if self.should_stop: break
            try: self._process_app(game_id, app_id)
            except Exception: logger.exception(f"Error game_id={game_id} app_id={app_id}")
        # [BUG#12] Limpieza periódica de sent_reviews
        self._cleanup_old_sent_reviews()
        # [V4#14] Truncar el WAL al final del ciclo.
        self.db.wal_checkpoint()

    def _process_app(self, game_id, app_id):
        state = self._get_state(app_id)
        now = int(time.time())

        if state.get("_is_initial"):
            self._update_state(app_id, now, state["last_review_utc"])
          
        try:
            new_reviews = self.fetcher.fetch_new_reviews(
                app_id=app_id, since_utc=state["last_review_utc"],
                language=STEAM_LANGUAGE,
            )
            logger.info(f"game_id={game_id} app_id={app_id}: {len(new_reviews)} reviews nuevas")

            if not new_reviews:
                self._update_state(app_id, now, state["last_review_utc"])
                return

            unsent_ids = self._filter_unsent(new_reviews, app_id)
            unsent = [r for r in new_reviews if r["id"] in unsent_ids]

            messages = [
                SteamMessage(
                    type="review",
                    game_id=game_id,
                    app_id=app_id,
                    id=r["id"],
                    recommended=r["recommended"],
                    text=r["text"],
                    hours_played=r["hours_played"],
                    score=r["score"],
                    timestamp=r["timestamp"],
                    fetched_at=now,
                    url=r["url"],
                    language=r["language"],
                    early_access=r["early_access"],
                )
                for r in unsent
            ]
            # Si Redis falla, lanza excepción y NO marcamos sent ni avanzamos cursor.
            self.publisher.publish_many(messages)
                
            if unsent:
                self._mark_sent(unsent, app_id)
            # [BUG#6] Cursor con suelo: filtra timestamps=0 y no retrocede
            valid_utcs = [r["timestamp"] for r in new_reviews if r["timestamp"] > 0]
            latest_utc = max(valid_utcs) if valid_utcs else state["last_review_utc"]
            self._update_state(app_id, now, latest_utc)

        finally:
            # [V4#4] Publicar siempre lo construido aunque haya excepciones.
            self.publisher.publish_many(messages)
            self._mark_sent(unsent, app_id)

    # ── SQLite ───────────────────────────────────────────────────

    def _get_active_games(self):
        with self.db.conn() as c:
            rows = c.execute("SELECT game_id, app_id FROM games WHERE active=1").fetchall()
        return [(int(r["game_id"]), int(r["app_id"])) for r in rows]

    def _get_state(self, app_id):
        with self.db.conn() as c:
            row = c.execute("SELECT * FROM app_state WHERE app_id=?", (app_id,)).fetchone()
        if row: return dict(row)
        now = int(time.time())
        return {"last_run_at": now, "last_review_utc": now, "_is_initial": True}

    def _update_state(self, app_id, run_at, last_review_utc):
        with self.db.transaction() as c:
            c.execute("""
                INSERT INTO app_state (app_id, last_run_at, last_review_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(app_id) DO UPDATE SET
                    last_run_at=excluded.last_run_at,
                    last_review_utc=excluded.last_review_utc
            """, (app_id, run_at, last_review_utc))

    def _filter_unsent(self, reviews, app_id):
        # [V4#3] Procesar en chunks de 500 para evitar el límite de 999
        # parámetros SQL en SQLite. Steam puede devolver muchas reviews
        # si arrancamos desde un cursor antiguo.
        if not reviews: return set()
        sent = set()
        ids = [r["id"] for r in reviews]
        CHUNK = 500
        with self.db.conn() as c:
            for i in range(0, len(ids), CHUNK):
                chunk = ids[i:i + CHUNK]
                ph = ",".join("?" * len(chunk))
                already = c.execute(
                    f"SELECT id FROM sent_reviews WHERE id IN ({ph})", chunk
                ).fetchall()
                sent.update(r["id"] for r in already)
        return {r["id"] for r in reviews} - sent

    def _mark_sent(self, reviews, app_id):
        if not reviews: return
        
        CHUNK = 500
        rows = [(r["id"], app_id, r["timestamp"]) for r in reviews]
 
        for i in range(0, len(rows), CHUNK):
            batch = rows[i:i + CHUNK]

            with self.db.transaction() as c:
              c.executemany(
                  "INSERT OR IGNORE INTO sent_reviews (id, app_id, created_at) VALUES (?,?,?)",
                  batch
              )

    def _cleanup_old_sent_reviews(self):
        # [BUG#12] Purga reviews más viejas que SENT_REVIEWS_MAX_AGE.
        # Evita crecimiento indefinido de la tabla. Reviews de hace 7 días
        # no pueden volver a aparecer en filter=recent.
        cutoff = int(time.time()) - SENT_REVIEWS_MAX_AGE
        with self.db.transaction() as c:
            deleted = c.execute(
                "DELETE FROM sent_reviews WHERE created_at < ?", (cutoff,)
            ).rowcount
        if deleted:
            logger.info(f"Limpieza sent_reviews: {deleted} registros eliminados")

    def add_game(self, game_id, app_id, start_hour: int = 9):
        with self.db.transaction() as c:
            c.execute(
                 """
                 INSERT INTO games (game_id, app_id, active, start_hour)
                 VALUES (?, ?, 1, ?)
                 ON CONFLICT(game_id, app_id) DO UPDATE SET
                 active = 1,
                 start_hour = excluded.start_hour
                 """,
                (game_id, app_id, start_hour)
            )
        logger.info(
        f"Registrado/reactivado: game_id={game_id} -> app_id={app_id} start_hour={start_hour}"
        )    
        return True

    def remove_game(self, game_id, app_id):
        with self.db.transaction() as c:
            cur = c.execute(
                "UPDATE games SET active=0 WHERE game_id=? AND app_id=? AND active=1",
                (game_id, app_id)
            )
            deactivated = cur.rowcount > 0
        if deactivated: logger.info(f"Desactivado: game_id={game_id} → app_id={app_id}")
        return deactivated

    def list_games(self):
        with self.db.conn() as c:
            rows = c.execute(
                "SELECT game_id, app_id, active FROM games ORDER BY game_id"
            ).fetchall()
        return [{"game_id": int(r["game_id"]), "app_id": int(r["app_id"]), "active": bool(r["active"])} for r in rows]

    def list_games_with_start_hour(self):
        """Para el scheduler — devuelve game_id, active y start_hour."""
        with self.db.conn() as c:
            rows = c.execute(
                "SELECT game_id, active, start_hour FROM games"
            ).fetchall()
        return [{"game_id": int(r["game_id"]), "active": bool(r["active"]),
                 "start_hour": int(r["start_hour"])} for r in rows]

    def set_game_active(self, game_id: int, active: bool) -> bool:
        """Pausa (active=False) o reanuda (active=True) todos los app_ids de un juego."""
        with self.db.transaction() as c:
            cur = c.execute(
                "UPDATE games SET active=? WHERE game_id=?",
                (1 if active else 0, game_id)
            )
        updated = cur.rowcount > 0
        if updated:
            logger.info("game_id=%d → active=%s", game_id, active)
        return updated

    


# ─────────────────────────────────────────────────────────────────
# API FastAPI
# ─────────────────────────────────────────────────────────────────

def create_api(monitor: SteamMonitor) -> FastAPI:
    app = FastAPI(title="Steam Monitor API", version="3.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET","POST","DELETE"], allow_headers=["*"])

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

    class AddGameRequest(BaseModel):
        game_id:    int
        app_id:     int
        start_hour: int = 9   # hora UTC de primera ejecución (0–23)

        @field_validator("game_id")
        @classmethod
        def positive_game_id(cls, v):
            if v <= 0: raise ValueError("game_id debe ser positivo")
            return v

        @field_validator("app_id")
        @classmethod
        def positive_app_id(cls, v):
            if v <= 0: raise ValueError("app_id debe ser positivo")
            return v

        @field_validator("start_hour")
        @classmethod
        def valid_hour(cls, v):
            if not (0 <= v <= 23): raise ValueError("start_hour debe ser 0–23")
            return v

    class GameResponse(BaseModel):
        game_id: int; app_id: int; active: bool

    @app.get("/health")
    def health(): return {"status": "ok", "service": "steam-monitor"}

    @app.get("/games", response_model=list[GameResponse])
    def list_games(): return monitor.list_games()

    @app.post("/games", status_code=201, response_model=GameResponse)
    def add_game(body: AddGameRequest):
        if not monitor.add_game(body.game_id, body.app_id, body.start_hour):
            raise HTTPException(409, f"game_id={body.game_id} app_id={body.app_id} ya existe")
        return GameResponse(game_id=body.game_id, app_id=body.app_id, active=True)

    @app.delete("/games/{game_id}/{app_id}", status_code=204)
    def remove_game(game_id: int, app_id: int):
        if not monitor.remove_game(game_id, app_id):
            raise HTTPException(404, f"No encontrado: game_id={game_id} app_id={app_id}")

    class SetActiveRequest(BaseModel):
        active: bool

    @app.patch("/games/{game_id}/active", status_code=200)
    def set_game_active(game_id: int, body: SetActiveRequest):
        if not monitor.set_game_active(game_id, body.active):
            raise HTTPException(404, f"game_id={game_id} no encontrado")
        return {"game_id": game_id, "active": body.active}

    return app


# ─────────────────────────────────────────────────────────────────
# Scheduler + Entry point
# ─────────────────────────────────────────────────────────────────

def run_scheduler(monitor: SteamMonitor):
    """
    Scheduler basado en start_hour por juego.
    Cada juego tiene su propia hora de inicio (start_hour UTC).
    El ciclo corre cada 8h desde esa hora: start_hour, start_hour+8, start_hour+16.

    Si hay varios juegos con distintos start_hour, se programa una tarea
    por cada combinación de hora única. En la práctica la mayoría de juegos
    compartirán el mismo start_hour y habrá 3 tareas activas.
    """
    logger.info("Scheduler iniciado — modo start_hour por juego")
    time.sleep(5)

    # Primer ciclo inmediato al arrancar
    if not monitor.should_stop:
        try:
            monitor.run_cycle()
        except Exception:
            logger.exception("Error en primer ciclo")

    def _schedule_for_hour(h: int):
        """Programa run_cycle a las h:00, h+8:00 y h+16:00 UTC."""
        for offset in (0, 8, 16):
            run_at = f"{(h + offset) % 24:02d}:00"
            schedule.every().day.at(run_at, "UTC").do(monitor.run_cycle)
            logger.info(f"  Programado ciclo a las {run_at} UTC")

    def _refresh_schedule():
        """Recalcula las tareas según los start_hour actuales en la BD."""
        schedule.clear()
        games = monitor.list_games_with_start_hour()
        hours = {g["start_hour"] for g in games if g["active"]} or {9}
        for h in sorted(hours):
            _schedule_for_hour(h)

    _refresh_schedule()

    # Refrescar cada hora por si se añadió un juego con nuevo start_hour
    schedule.every().hour.do(_refresh_schedule)

    while not monitor.should_stop:
        schedule.run_pending()
        for _ in range(6):
            if monitor.should_stop:
                break
            time.sleep(10)


def main():
    logger.info("=" * 60)
    logger.info("Steam Monitor v2 — arrancando")
    logger.info(f"DB: {DB_PATH} | Redis: {REDIS_URL} | Ciclo: {CYCLE_HOURS}h | API: {API_HOST}:{API_PORT}")
    logger.info(f"Auth: {'ACTIVA (X-API-Key)' if API_SECRET else 'DESACTIVADA — configura API_SECRET en producción'}")
    logger.info("=" * 60)

    db = Database(DB_PATH)
    publisher = MessagePublisher(make_redis_client(REDIS_URL))
    monitor = SteamMonitor(db, publisher)

    def handle_sigterm(signum, _frame):
        logger.info(f"Señal {signum} — parando")
        monitor.request_stop()

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    t = threading.Thread(target=run_scheduler, args=(monitor,), daemon=True, name="scheduler")
    t.start()

    uvicorn.run(create_api(monitor), host=API_HOST, port=API_PORT, log_config=None, access_log=False)
    monitor.request_stop()
    t.join(timeout=10)
    logger.info("Steam Monitor — terminado")


if __name__ == "__main__":
    main()
