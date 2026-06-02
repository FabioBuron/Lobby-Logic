"""
reddit_monitor.py — v4
======================
Fixes aplicados v3 (audit anterior):
  - [BUG#1]  Database._write_lock: serializa escrituras concurrentes en SQLite
  - [BUG#4]  publish_many dentro de try/finally
  - [BUG#5]  last_post_utc: filtro de created_utc=0 + suelo
  - [BUG#7]  active_posts ON CONFLICT DO UPDATE para post_text
  - [BUG#11] Limpieza de respaldo en sent_comments por antigüedad
  - [BUG#18] dotenv

Fixes aplicados v4 (audit profunda):
  - [V4#3]   _filter_unsent y _cleanup_expired_posts en chunks de 500.
             Evita "too many SQL variables" si un post tiene >999 comentarios.
  - [V4#5]   publish_many: log con conteo de mensajes intentados ante errores,
             para diagnóstico de pérdidas parciales en producción.
  - [V4#7]   _first_call: tras esperar por 429, no doblar el sleep de delay.
  - [V4#10]  HTTPAdapter explícito con pool reducido (1 conexión).
  - [V4#14]  PRAGMA wal_checkpoint(TRUNCATE) tras cada ciclo: trunca el archivo
             .db-wal cuando crece. Evita que el WAL crezca a GB en juegos
             muy activos.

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

# [BUG#18] Cargar .env.reddit antes de leer os.getenv
from dotenv import load_dotenv
load_dotenv(os.getenv("ENV_FILE", ".env.reddit"))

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

ACTIVE_THRESHOLD_SECONDS = int(os.getenv("ACTIVE_THRESHOLD_SECONDS", 48 * 3600))
CYCLE_HOURS              = int(os.getenv("CYCLE_HOURS", "10"))
REDIS_QUEUE_KEY          = os.getenv("REDIS_QUEUE_KEY", "reddit:messages")
REDIS_URL                = os.getenv("REDIS_URL", "redis://localhost:6379")
DB_PATH                  = os.getenv("DB_PATH", "monitor.db")
API_HOST                 = os.getenv("API_HOST", "0.0.0.0")
API_PORT                 = int(os.getenv("API_PORT", "8000"))
REDDIT_DELAY_SECONDS     = float(os.getenv("REDDIT_DELAY_SECONDS", "2.5"))

# Antigüedad máxima de sent_comments como respaldo de limpieza (segundos)
SENT_COMMENTS_MAX_AGE    = int(os.getenv("SENT_COMMENTS_MAX_AGE", 7 * 86400))

# Clave secreta compartida con Next.js para autenticar las llamadas a la API.
# Si está vacío, el middleware de autenticación se desactiva (modo desarrollo).
# En producción: openssl rand -hex 32 → poner el resultado aquí.
API_SECRET               = os.getenv("API_SECRET", "")

# ─────────────────────────────────────────────────────────────────
# Logging para PM2
# ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
sys.stdout.reconfigure(line_buffering=True)
logger = logging.getLogger("reddit_monitor")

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
class RedditMessage:
    """
    type       : "post" | "comment"
    game_id    : ID del juego en el SaaS
    id         : ID Reddit sin prefijo
    parent_id  : ID del padre, sin prefijo. None si es post raíz.
    text       : title+selftext para posts, body para comentarios
    score      : puntuación al momento del scrape
    timestamp  : created_utc original de Reddit
    fetched_at : unix timestamp del scrape
    url        : enlace al post
    context    : [{id, type, text}, ...] del post al padre directo
    """
    type: str
    game_id: int
    id: str
    parent_id: Optional[str]
    text: str
    score: int
    timestamp: int
    fetched_at: int
    url: str
    context: list


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _strip_prefix(reddit_id: str) -> str:
    if "_" in reddit_id:
        return reddit_id.split("_", 1)[1]
    return reddit_id

def _safe_int(value, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def _is_deleted_content(text: Optional[str]) -> bool:
    if text is None:
        return True
    return text.strip() in ("[deleted]", "[removed]", "")


# ─────────────────────────────────────────────────────────────────
# Cliente HTTP
# ─────────────────────────────────────────────────────────────────

class RedditClient:
    BASE_URL = "https://old.reddit.com"

    def __init__(self, delay: float = 2.5, max_retries: int = 3):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()                                            
        self.session.headers.update({                                                
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",                                
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",                                
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",                            
            "Connection": "keep-alive",                                              
            "Upgrade-Insecure-Requests": "1"                                         
        })
        # [V4#10] Pool reducido a 1 conexión: trabajamos con un solo dominio
        # secuencialmente, no necesitamos el pool de 10 por defecto.
        adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1)
        self.session.mount("https://", adapter)
        self._first_call = True

    def get(self, path: str, params: Optional[dict] = None) -> Optional[dict]:
        if params is None:
            params = {}
        url = f"{self.BASE_URL}{path}"
        for attempt in range(self.max_retries):
            if not self._first_call:
                time.sleep(self.delay)
            self._first_call = False
            try:
                r = self.session.get(url, params=params, timeout=10)
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 429:
                    wait = (2 ** attempt) * 30
                    logger.warning(f"Rate limited en {url}. Esperando {wait}s")
                    time.sleep(wait)
                    # [V4#7] Tras esperar el backoff de 429, no doblar el sleep
                    # con el delay normal en el siguiente iter del for.
                    self._first_call = True
                    continue
                if r.status_code in (403, 404):
                    logger.error(f"HTTP {r.status_code} (definitivo): {url}")
                    return None
                logger.warning(f"HTTP {r.status_code} en {url} (intento {attempt+1})")
            except requests.RequestException as e:
                logger.error(f"Error de red en {url} (intento {attempt+1}): {e}")
                time.sleep(5)
        logger.error(f"Todos los reintentos fallaron para {url}")
        return None


# ─────────────────────────────────────────────────────────────────
# Publisher → Redis
# ─────────────────────────────────────────────────────────────────

class MessagePublisher:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client

    def publish_many(self, messages: list[RedditMessage]):
        if not messages:
            return
        count = len(messages)
        try:
            pipe = self.redis.pipeline()
            for msg in messages:
                pipe.rpush(REDIS_QUEUE_KEY, json.dumps(asdict(msg)))
            pipe.execute()
            logger.info(f"Publicados {count} mensajes en Redis")
        except redis.RedisError as e:
            # [V4#5] Loguear cuántos mensajes se intentaron enviar.
            # Útil para diagnosticar pérdidas parciales: si los mensajes ya estaban
            # marcados como sent en SQLite, este log indica cuántos se han perdido.
            logger.exception(f"Error publicando {count} mensajes en Redis: {e}")
            raise


def make_redis_client(url: str) -> redis.Redis:
    return redis.from_url(
        url,
        decode_responses=False,
        socket_keepalive=True,
        socket_connect_timeout=5,
        socket_timeout=10,
        retry_on_timeout=True,
        health_check_interval=30,
    )


# ─────────────────────────────────────────────────────────────────
# Fetcher de posts
# ─────────────────────────────────────────────────────────────────

class PostFetcher:
    def __init__(self, client: RedditClient):
        self.client = client

    def fetch_new_posts(self, subreddit: str, since_utc: int) -> list[dict]:
        posts = []
        after = None
        while True:
            params: dict = {"limit": 100, "sort": "new"}
            if after:
                params["after"] = after
            data = self.client.get(f"/r/{subreddit}/new.json", params)
            if not data:
                break
            children = data.get("data", {}).get("children", [])
            if not children:
                break
            stop = False
            for child in children:
                post = child.get("data", {})
                created = _safe_int(post.get("created_utc"), default=0)
                if created == 0:
                    continue
                if created <= since_utc:
                    stop = True
                    break
                posts.append(post)
            if stop or len(children) < 100:
                break
            after = children[-1]["data"].get("name")
            if not after:
                break
        return posts


# ─────────────────────────────────────────────────────────────────
# Fetcher de comentarios
# ─────────────────────────────────────────────────────────────────

class CommentFetcher:
    def __init__(self, client: RedditClient):
        self.client = client

    def fetch_comments(self, post_id: str, post_text: str) -> list[dict]:
        data = self.client.get(
            f"/comments/{post_id}.json",
            params={"limit": 500, "sort": "new", "depth": 10}
        )
        if not data or not isinstance(data, list) or len(data) < 2:
            return []
        root_node = {"id": post_id, "type": "post", "text": post_text}
        try:
            children = data[1]["data"]["children"]
        except (KeyError, TypeError):
            return []
        comments: list[dict] = []
        self._parse_tree(children, [root_node], post_id, comments)
        return comments

    def _parse_tree(self, children, parent_context, post_id, result):
        for child in children:
            if child.get("kind") != "t1":
                continue
            c = child.get("data", {})
            comment_id = c.get("id")
            if not comment_id:
                continue
            body = c.get("body")
            if _is_deleted_content(body):
                continue
            clean_parent_id = _strip_prefix(c.get("parent_id", ""))
            this_node = {"id": comment_id, "type": "comment", "text": body}
            result.append({
                "id":          comment_id,
                "post_id":     post_id,
                "parent_id":   clean_parent_id,
                "text":        body,
                "score":       _safe_int(c.get("score"), default=0),
                "created_utc": _safe_int(c.get("created_utc"), default=0),
                "context":     list(parent_context),
            })
            replies = c.get("replies")
            if replies and isinstance(replies, dict):
                reply_children = replies.get("data", {}).get("children", [])
                if reply_children:
                    self._parse_tree(
                        reply_children,
                        parent_context + [this_node],
                        post_id,
                        result
                    )


# ─────────────────────────────────────────────────────────────────
# SQLite con conexión por hilo + WAL + write lock  [BUG#1]
# ─────────────────────────────────────────────────────────────────

class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        # [BUG#1] Lock para serializar escrituras concurrentes
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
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
        # [BUG#1] Write lock antes del BEGIN
        with self._write_lock:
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
                    game_id   INTEGER NOT NULL,
                    subreddit TEXT    NOT NULL,
                    active    BOOLEAN NOT NULL DEFAULT TRUE,
                    start_hour INTEGER NOT NULL DEFAULT 9,
                    PRIMARY KEY (game_id, subreddit)
                );
                CREATE TABLE IF NOT EXISTS subreddit_state (
                    game_id       INTEGER NOT NULL,
                    subreddit     TEXT    NOT NULL,
                    last_run_at   INTEGER NOT NULL,
                    last_post_utc INTEGER NOT NULL,
                    PRIMARY KEY (game_id, subreddit)
                );
                CREATE TABLE IF NOT EXISTS active_posts (
                    id          TEXT    PRIMARY KEY,
                    subreddit   TEXT    NOT NULL,
                    game_id     INTEGER NOT NULL,
                    created_utc INTEGER NOT NULL,
                    expires_at  INTEGER NOT NULL,
                    post_text   TEXT    NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sent_comments (
                    id          TEXT    PRIMARY KEY,
                    post_id     TEXT    NOT NULL,
                    created_utc INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_active_posts_subreddit
                    ON active_posts(subreddit, expires_at);
                CREATE INDEX IF NOT EXISTS idx_sent_comments_post
                    ON sent_comments(post_id);
                -- [BUG#11] Índice para limpieza por antigüedad
                CREATE INDEX IF NOT EXISTS idx_sent_comments_utc
                    ON sent_comments(created_utc);
            """)
            # Migración defensiva para BDs existentes sin start_hour
            try:
                c.execute("ALTER TABLE games ADD COLUMN start_hour INTEGER NOT NULL DEFAULT 9")
            except Exception:
                pass  # columna ya existe — OK

    def wal_checkpoint(self):
        # [V4#14] Trunca el archivo .db-wal cuando ha crecido.
        # Sin esto, el WAL puede crecer a GB en juegos muy activos
        # antes de que SQLite haga checkpoint automático.
        # TRUNCATE: hace checkpoint y vacía el archivo a 0 bytes.
        with self.conn() as c:
            try:
                c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                # Si el WAL está siendo usado por otro hilo, el checkpoint
                # se salta. No es problema: el siguiente intento lo hará.
                pass


# ─────────────────────────────────────────────────────────────────
# Orquestador principal
# ─────────────────────────────────────────────────────────────────

class SubredditMonitor:
    def __init__(self, db: Database, publisher: MessagePublisher):
        self.db = db
        self.client = RedditClient(delay=REDDIT_DELAY_SECONDS)
        self.post_fetcher = PostFetcher(self.client)
        self.comment_fetcher = CommentFetcher(self.client)
        self.publisher = publisher
        self._stop_requested = threading.Event()

    def request_stop(self):
        self._stop_requested.set()
        logger.info("Parada solicitada")

    @property
    def should_stop(self) -> bool:
        return self._stop_requested.is_set()

    def run_cycle(self, start_hour: Optional[int] = None):
        if self.should_stop:
            return
        games = self._get_active_games(start_hour)
        if not games:
            return
        logger.info(f"Iniciando ciclo para {len(games)} pares game/subreddit (start_hour={start_hour})")
        for game_id, subreddit in games:
            if self.should_stop:
                break
            try:
                self._process_subreddit(game_id, subreddit)
            except Exception:
                logger.exception(f"Error en game_id={game_id} r/{subreddit}")
        self._cleanup_expired_posts()
        # [BUG#11] Limpieza de respaldo por antigüedad
        self._cleanup_old_sent_comments()
        # [V4#14] Truncar el WAL al final del ciclo. Mantiene el .db-wal
        # pequeño aunque el ciclo haya hecho miles de escrituras.
        self.db.wal_checkpoint()

    def _process_subreddit(self, game_id: int, subreddit: str):
        state = self._get_state(game_id, subreddit)
        now = int(time.time())

        if state.get("_is_initial"):
            self._update_state(game_id, subreddit, now, state["last_post_utc"])

        messages: list[RedditMessage] = []
        comments_to_mark: list[tuple[str, list[dict]]] = []

        
        
        new_posts = self.post_fetcher.fetch_new_posts(
            subreddit, since_utc=state["last_post_utc"]
        )
        logger.info(f"game_id={game_id} r/{subreddit}: {len(new_posts)} posts nuevos")

        for post in new_posts:
            post_id = post.get("id")
            if not post_id:
                continue
            title    = post.get("title", "") or ""
            selftext = post.get("selftext", "") or ""
            post_text = f"{title} {selftext}".strip()
            post_url  = self._build_post_url(post, subreddit, post_id)

            messages.append(RedditMessage(
                type="post", game_id=game_id, id=post_id,
                parent_id=None, text=post_text,
                score=_safe_int(post.get("score"), default=0),
                timestamp=_safe_int(post.get("created_utc"), default=now),
                fetched_at=now, url=post_url, context=[]
            ))

            # [BUG#7] ON CONFLICT DO UPDATE para actualizar post_text
            self._register_active_post(
                post_id, subreddit, game_id,
                _safe_int(post.get("created_utc"), default=now),
                post_text
            )
            comment_messages, unsent_comments = self._process_comments(
                post_id,
                post_text,
                game_id,
                post_url,
                now,
            )
            messages.extend(comment_messages)
            if unsent_comments:
                comments_to_mark.append((post_id, unsent_comments))

        active_posts = self._get_active_posts(subreddit)
        new_post_ids = {p["id"] for p in new_posts if p.get("id")}
        for post in active_posts:
            if post["id"] in new_post_ids:
                continue
            post_url = f"https://reddit.com/r/{subreddit}/comments/{post['id']}/"
            comment_messages, unsent_comments = self._process_comments(
                post["id"],
                post["post_text"],
                game_id,
                post_url,
                now,
            )
            messages.extend(comment_messages)
            if unsent_comments:
                comments_to_mark.append((post["id"], unsent_comments))
        # Si Redis falla, lanza excepción y NO marcamos comments ni avanzamos cursor.
        self.publisher.publish_many(messages)

        for post_id, comments in comments_to_mark:
            self._mark_sent(comments, post_id)
                  
        valid_utcs = [
            _safe_int(p.get("created_utc"))
            for p in new_posts
            if _safe_int(p.get("created_utc")) > 0
        ]
        latest_utc = max(valid_utcs) if valid_utcs else state["last_post_utc"]
        self._update_state(game_id, subreddit, now, latest_utc)



    def _process_comments(self, post_id, post_text, game_id, post_url, now):
        all_comments = self.comment_fetcher.fetch_comments(post_id, post_text)
        unsent_ids = self._filter_unsent(all_comments)
        unsent = [c for c in all_comments if c["id"] in unsent_ids]
      
        messages = [
            RedditMessage(
                type="comment", game_id=game_id, id=c["id"],
                parent_id=c["parent_id"], text=c["text"],
                score=c["score"], timestamp=c["created_utc"],
                fetched_at=now, url=post_url, context=c["context"]
            )
            for c in unsent
        ]
        return messages, unsent
    
    @staticmethod
    def _build_post_url(post, subreddit, post_id):
        permalink = post.get("permalink", "")
        if permalink:
            return f"https://reddit.com/{permalink.lstrip('/')}"
        return f"https://reddit.com/r/{subreddit}/comments/{post_id}/"

    # ── SQLite ───────────────────────────────────────────────────

    def _get_active_games(self, start_hour: Optional[int] = None):
        with self.db.conn() as c:
            if start_hour is not None:
                rows = c.execute(
                    "SELECT game_id, subreddit FROM games WHERE active = 1 AND start_hour=?",
                    (start_hour,)
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT game_id, subreddit FROM games WHERE active = 1"
                ).fetchall()
        return [(int(r["game_id"]), r["subreddit"]) for r in rows]

    def _get_state(self, game_id, subreddit):
        with self.db.conn() as c:
            row = c.execute(
                "SELECT * FROM subreddit_state WHERE game_id=? AND subreddit=?",
                (game_id, subreddit)
            ).fetchone()
        if row:
            return dict(row)
        now = int(time.time())
        return {"last_run_at": now, "last_post_utc": now, "_is_initial": True}

    def _update_state(self, game_id, subreddit, run_at, last_post_utc):
        with self.db.transaction() as c:
            c.execute("""
                INSERT INTO subreddit_state (game_id, subreddit, last_run_at, last_post_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(game_id, subreddit) DO UPDATE SET
                    last_run_at=excluded.last_run_at,
                    last_post_utc=excluded.last_post_utc
            """, (game_id, subreddit, run_at, last_post_utc))

    def _register_active_post(self, post_id, subreddit, game_id, created_utc, post_text):
        # [BUG#7] Actualiza post_text si ya existía con texto vacío
        with self.db.transaction() as c:
            c.execute("""
                INSERT INTO active_posts (id, subreddit, game_id, created_utc, expires_at, post_text)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    post_text = CASE
                        WHEN excluded.post_text != '' THEN excluded.post_text
                        ELSE active_posts.post_text
                    END
            """, (
                post_id, subreddit, game_id,
                created_utc, created_utc + ACTIVE_THRESHOLD_SECONDS, post_text
            ))

    def _get_active_posts(self, subreddit):
        now = int(time.time())
        with self.db.conn() as c:
            rows = c.execute(
                "SELECT * FROM active_posts WHERE subreddit=? AND expires_at>?",
                (subreddit, now)
            ).fetchall()
        return [dict(r) for r in rows]

    def _filter_unsent(self, comments):
        # [V4#3] Procesar en chunks de 500 para evitar el límite de 999
        # parámetros SQL en SQLite. Posts muy comentados pueden devolver
        # >500 entradas (replies anidadas que cuentan separadas).
        if not comments:
            return set()
        sent = set()
        ids = [c["id"] for c in comments]
        CHUNK = 500
        with self.db.conn() as c:
            for i in range(0, len(ids), CHUNK):
                chunk = ids[i:i + CHUNK]
                ph = ",".join("?" * len(chunk))
                already = c.execute(
                    f"SELECT id FROM sent_comments WHERE id IN ({ph})", chunk
                ).fetchall()
                sent.update(r["id"] for r in already)
        return {c["id"] for c in comments} - sent

    def _mark_sent(self, comments, post_id):
        if not comments:
            return
        with self.db.transaction() as c:
            c.executemany(
                "INSERT OR IGNORE INTO sent_comments (id, post_id, created_utc) VALUES (?,?,?)",
                [(c["id"], post_id, c["created_utc"]) for c in comments]
            )

    def _cleanup_expired_posts(self):
        # [V4#3] Borrado en chunks por la misma razón que _filter_unsent.
        # Aunque típicamente no expirarán >500 posts a la vez, lo hacemos
        # por seguridad si el cleanup se atrasa varios ciclos.
        now = int(time.time())
        with self.db.transaction() as c:
            expired = c.execute(
                "SELECT id FROM active_posts WHERE expires_at<=?", (now,)
            ).fetchall()
            ids = [r["id"] for r in expired]
            if not ids:
                return
            CHUNK = 500
            total_comments = 0
            for i in range(0, len(ids), CHUNK):
                chunk = ids[i:i + CHUNK]
                ph = ",".join("?" * len(chunk))
                total_comments += c.execute(
                    f"DELETE FROM sent_comments WHERE post_id IN ({ph})", chunk
                ).rowcount
                c.execute(f"DELETE FROM active_posts WHERE id IN ({ph})", chunk)
        logger.info(f"Limpieza: {len(ids)} posts, {total_comments} comentarios")

    def _cleanup_old_sent_comments(self):
        # [BUG#11] Limpieza de respaldo: elimina comentarios más viejos que
        # SENT_COMMENTS_MAX_AGE (7 días por defecto). Evita crecimiento
        # indefinido si _cleanup_expired_posts falla repetidamente.
        cutoff = int(time.time()) - SENT_COMMENTS_MAX_AGE
        with self.db.transaction() as c:
            deleted = c.execute(
                "DELETE FROM sent_comments WHERE created_utc < ?", (cutoff,)
            ).rowcount
        if deleted:
            logger.info(f"Limpieza por antigüedad: {deleted} sent_comments eliminados")

    def add_game(self, game_id, subreddit, start_hour: int = 9):
        with self.db.transaction() as c:
            c.execute(
                """
                INSERT INTO games (game_id, subreddit, active, start_hour)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(game_id, subreddit) DO UPDATE SET
                    active = 1,
                    start_hour = excluded.start_hour
                """,
                (game_id, subreddit, start_hour),
            )

        logger.info(
            f"Registrado/reactivado: game_id={game_id} -> r/{subreddit} start_hour={start_hour}"
        )
        return True

    def remove_game(self, game_id, subreddit):
        with self.db.transaction() as c:
            cur = c.execute(
                "UPDATE games SET active=0 WHERE game_id=? AND subreddit=? AND active=1",
                (game_id, subreddit)
            )
            deactivated = cur.rowcount > 0
        if deactivated:
            logger.info(f"Desactivado: game_id={game_id} → r/{subreddit}")
        return deactivated

    def list_games(self):
        with self.db.conn() as c:
            rows = c.execute(
                "SELECT game_id, subreddit, active FROM games ORDER BY game_id"
            ).fetchall()
        return [{"game_id": int(r["game_id"]), "subreddit": r["subreddit"], "active": bool(r["active"])} for r in rows]

    def list_games_with_start_hour(self):
        """Para el scheduler — devuelve game_id, active y start_hour."""
        with self.db.conn() as c:
            rows = c.execute(
                "SELECT game_id, active, start_hour FROM games"
            ).fetchall()
        return [{"game_id": int(r["game_id"]), "active": bool(r["active"]),
                 "start_hour": int(r["start_hour"])} for r in rows]

    def set_game_active(self, game_id: int, active: bool) -> bool:
        """Pausa o reanuda todos los subreddits de un juego."""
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

def create_api(monitor: SubredditMonitor) -> FastAPI:
    app = FastAPI(title="Reddit Monitor API", version="4.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET","POST","DELETE"], allow_headers=["*"])

    # ── Middleware de autenticación ──────────────────────────────
    # Valida el header X-API-Key en todos los endpoints excepto /health.
    # Si API_SECRET está vacío (desarrollo), el middleware pasa todo.
    # En producción DEBE estar configurado.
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
        subreddit:  str
        start_hour: int = 9   # hora UTC de primera ejecución (0–23)

        @field_validator("subreddit")
        @classmethod
        def clean_subreddit(cls, v):
            v = v.strip()
            if v.lower().startswith("r/"): v = v[2:]
            if not v: raise ValueError("subreddit vacío")
            if not all(ch.isalnum() or ch == "_" for ch in v):
                raise ValueError("subreddit: solo alfanumérico y _")
            if len(v) > 50: raise ValueError("subreddit demasiado largo")
            return v

        @field_validator("game_id")
        @classmethod
        def positive_id(cls, v):
            if v <= 0: raise ValueError("game_id debe ser positivo")
            return v

        @field_validator("start_hour")
        @classmethod
        def valid_hour(cls, v):
            if not (0 <= v <= 23): raise ValueError("start_hour debe ser 0–23")
            return v

    class GameResponse(BaseModel):
        game_id: int; subreddit: str; active: bool

    @app.get("/health")
    def health(): return {"status": "ok", "service": "reddit-monitor"}

    @app.get("/games", response_model=list[GameResponse])
    def list_games(): return monitor.list_games()

    @app.post("/games", status_code=201, response_model=GameResponse)
    def add_game(body: AddGameRequest):
        if not monitor.add_game(body.game_id, body.subreddit, body.start_hour):
            raise HTTPException(409, f"game_id={body.game_id} subreddit='{body.subreddit}' ya existe")
        return GameResponse(game_id=body.game_id, subreddit=body.subreddit, active=True)

    @app.delete("/games/{game_id}/{subreddit}", status_code=204)
    def remove_game(game_id: int, subreddit: str):
        if not monitor.remove_game(game_id, subreddit):
            raise HTTPException(404, f"No encontrado: game_id={game_id} subreddit='{subreddit}'")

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

def run_scheduler(monitor: SubredditMonitor):
    """
    Scheduler basado en start_hour por juego.
    Cada juego tiene su propia hora de inicio (start_hour UTC).
    El ciclo corre cada 8h desde esa hora: start_hour, start_hour+8, start_hour+16.
    """
    logger.info("Scheduler iniciado — modo start_hour por juego")
    time.sleep(5)

    if not monitor.should_stop:
        try:
            monitor.run_cycle()
        except Exception:
            logger.exception("Error en primer ciclo")

    def _schedule_for_hour(h: int):
        for offset in (0, 8, 16):
            run_at = f"{(h + offset) % 24:02d}:00"
            schedule.every().day.at(run_at, "UTC").do(monitor.run_cycle, start_hour=h)
            logger.info(f"  Programado ciclo a las {run_at} UTC para start_hour={h}")

    def _refresh_schedule():
        schedule.clear()
        schedule.every().hour.do(_refresh_schedule)
        games = monitor.list_games_with_start_hour()
        hours = {g["start_hour"] for g in games if g["active"]} or {9}
        for h in sorted(hours):
            _schedule_for_hour(h)

    _refresh_schedule()

    while not monitor.should_stop:
        schedule.run_pending()
        for _ in range(6):
            if monitor.should_stop:
                break
            time.sleep(10)


def main():
    logger.info("=" * 60)
    logger.info("Reddit Monitor v3 — arrancando")
    logger.info(f"DB: {DB_PATH} | Redis: {REDIS_URL} | Ciclo: {CYCLE_HOURS}h | API: {API_HOST}:{API_PORT}")
    logger.info(f"Auth: {'ACTIVA (X-API-Key)' if API_SECRET else 'DESACTIVADA — configura API_SECRET en producción'}")
    logger.info("=" * 60)

    db = Database(DB_PATH)
    publisher = MessagePublisher(make_redis_client(REDIS_URL))
    monitor = SubredditMonitor(db, publisher)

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
    logger.info("Reddit Monitor — terminado")


if __name__ == "__main__":
    main()
