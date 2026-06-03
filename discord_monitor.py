"""
discord_monitor.py — v4
========================
Fixes aplicados v2 (audit anterior):
  - [BUG#1]  Database._write_lock
  - [BUG#2]  handle_sigterm: comprueba bot.loop antes de usarlo
  - [BUG#3]  Caché como dict[channel_id → game_id]
  - [BUG#8]  on_guild_remove: desactiva en vez de borrar
  - [BUG#9]  import time movido al top
  - [BUG#18] dotenv

Fixes aplicados v3 (audit profunda):
  - [V4#1]   handle_sigterm robusto: el loop se asigna explícitamente al bot
             en run_bot. Antes usaba bot.loop (deprecated en discord.py 2.x)
             que lanzaba error al accederlo antes del start.
  - [V4#2]   on_message NO bloquea construyendo contexto.
             _process_message corre como task asíncrono independiente,
             así Discord puede seguir entregando mensajes mientras
             el contexto del anterior se construye.
  - [V4#11]  channel_count() público en lugar de acceder a bot._channel_map.
  - [V4#13]  Caché en memoria de últimos N mensajes por canal: evita
             llamar a channel.history() en cada mensaje. Reduce drásticamente
             las requests a la API de Discord.
  - [V4#14]  PRAGMA wal_checkpoint(TRUNCATE) periódico (cada 30 min).

Fixes aplicados v4 (burst coalescing):
  - [V5#1]   Burst debounce: same-user messages within BURST_TIMEOUT (8s)
             are coalesced into a single message before pipeline processing.
             Different-user interruption flushes immediately.
  - [V5#2]   Context age limit: context from other users is only inherited
             if within CONTEXT_MAX_AGE (300s = 5 min), aligning with the
             DBSCAN dedup window in /api/insights.

Contexto de mensajes:
  Opción C — hilo de reply si existe, ventana de 3 mensajes si no.
  Tras V4#13, la ventana se construye desde la caché en memoria
  (sin llamar a Discord) para mensajes en canales activos.
  Solo el hilo de replies sigue requiriendo fetch_message.

Dependencias:
  pip install discord.py redis fastapi uvicorn pydantic python-dotenv
"""

import asyncio
import json
import logging
import os
import signal
import sqlite3
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Optional

from dotenv import load_dotenv
load_dotenv(os.getenv("ENV_FILE", ".env.discord"))

import discord
import redis
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────────────────────────

DISCORD_BOT_TOKEN  = os.getenv("DISCORD_BOT_TOKEN", "")
DISCORD_CLIENT_ID  = os.getenv("DISCORD_CLIENT_ID", "")
REDIS_QUEUE_KEY    = os.getenv("REDIS_QUEUE_KEY", "discord:messages")
REDIS_URL          = os.getenv("REDIS_URL", "redis://localhost:6379")
DB_PATH            = os.getenv("DB_PATH", "discord_monitor.db")
API_HOST           = os.getenv("API_HOST", "0.0.0.0")
API_PORT           = int(os.getenv("API_PORT", "8002"))
BOT_PERMISSIONS    = int(os.getenv("BOT_PERMISSIONS", "66560"))

# Número de mensajes de contexto cuando NO es una reply.
# 3 es el balance óptimo para BERT (512 tokens) con mensajes de Discord.
CONTEXT_WINDOW     = int(os.getenv("CONTEXT_WINDOW", "3"))
MSG_SEP            = os.getenv("MSG_SEP", "---MSG_SEP---")
# Burst debounce: seconds to wait for more messages from the same user
# before processing. Captures 95% of Discord "split message" bursts.
BURST_TIMEOUT = int(os.getenv("BURST_TIMEOUT", "8"))
# Context age limit: max seconds between messages for context inheritance.
# Aligns with DBSCAN dedup window in /api/insights (300s = 5 min).
CONTEXT_MAX_AGE = int(os.getenv("CONTEXT_MAX_AGE", "300"))
# Clave secreta compartida con Next.js. Vacío = sin auth (solo desarrollo).
API_SECRET         = os.getenv("API_SECRET", "")


ENV = os.getenv("ENV", "development")   # "production" | "development"



# ─────────────────────────────────────────────────────────────────
# Logging para PM2
# ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout, force=True,
)
sys.stdout.reconfigure(line_buffering=True)
logger = logging.getLogger("discord_monitor")

CORS_ORIGINS_RAW = os.getenv("CORS_ORIGINS", "")
if ENV == "production" and not CORS_ORIGINS_RAW:
    logger.critical(
        "CORS_ORIGINS no está definida. En producción es obligatoria. "
        "Ejemplo: CORS_ORIGINS=https://app.lobbylogic.gg"
    )
    sys.exit(1)

CORS_ORIGINS = CORS_ORIGINS_RAW.split(",") if CORS_ORIGINS_RAW else ["http://localhost:3000"]
# ─────────────────────────────────────────────────────────────────
# Estructura del mensaje publicado en Redis
# ─────────────────────────────────────────────────────────────────

@dataclass
class DiscordMessage:
    """
    type            : siempre "message"
    game_id         : ID del juego en el SaaS
    channel_id      : ID del canal de Discord
    guild_id        : ID del servidor
    message_id      : ID único del mensaje
    text            : contenido del mensaje
    timestamp       : unix timestamp de envío
    fetched_at      : unix timestamp del procesamiento
    has_attachments : True si lleva archivos adjuntos
    is_reply        : True si responde a otro mensaje
    reply_to_id     : message_id del mensaje padre (si is_reply=True)
    context         : [{id, text}, ...] del más antiguo al más reciente
                      Opción C: hilo de reply si existe, ventana de
                      CONTEXT_WINDOW mensajes anteriores si no.
                      Los nodos NO incluyen autor (protección de datos).
    channel_name    : nombre del canal (ej: "bug-reports"). Solo presente
                      si use_name_as_context=True en monitored_channels.
                      El pipeline lo usa como prefijo de contexto para mmBERT.
    """
    type: str
    game_id: int
    channel_id: str
    guild_id: str
    message_id: str
    text: str
    timestamp: int
    fetched_at: int
    has_attachments: bool
    is_reply: bool
    reply_to_id: Optional[str]
    context: list            # [{id: str, text: str}, ...]
    channel_name: Optional[str] = None  # solo si use_name_as_context=True


@dataclass
class PendingBurst:
    """Buffer for coalescing rapid-fire messages from the same user."""
    user_id: str
    channel_id: str
    game_id: int
    guild_id: str
    texts: list                    # text fragments in order
    message_ids: list              # Discord message IDs in order
    first_timestamp: int           # unix timestamp of first message
    is_reply: bool                 # from first message only
    reply_to_id: Optional[str]     # from first message only
    has_attachments: bool          # True if ANY fragment has attachments
    channel: object                # discord.TextChannel for reply chain
    timer_handle: Optional[object] = None  # asyncio.TimerHandle


# ─────────────────────────────────────────────────────────────────
# Publisher → Redis
# ─────────────────────────────────────────────────────────────────

class MessagePublisher:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client

    def publish(self, message: DiscordMessage):
        try:
            self.redis.rpush(REDIS_QUEUE_KEY, json.dumps(asdict(message)))
        except redis.RedisError as e:
            logger.exception(f"Error publicando en Redis: {e}")


def make_redis_client(url: str) -> redis.Redis:
    return redis.from_url(
        url, decode_responses=False, socket_keepalive=True,
        socket_connect_timeout=5, socket_timeout=10,
        retry_on_timeout=True, health_check_interval=30,
    )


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
                CREATE TABLE IF NOT EXISTS monitored_channels (
                    channel_id          TEXT    NOT NULL,
                    guild_id            TEXT    NOT NULL,
                    game_id             INTEGER NOT NULL,
                    active              BOOLEAN NOT NULL DEFAULT TRUE,
                    channel_name        TEXT,
                    use_name_as_context BOOLEAN NOT NULL DEFAULT FALSE,
                    PRIMARY KEY (channel_id)
                );
                CREATE INDEX IF NOT EXISTS idx_channels_active
                    ON monitored_channels(active);
            """)
            # Migración defensiva para BDs existentes sin las nuevas columnas.
            # Si la columna ya existe, SQLite lanza OperationalError — lo ignoramos.
            for stmt in [
                "ALTER TABLE monitored_channels ADD COLUMN channel_name TEXT",
                "ALTER TABLE monitored_channels ADD COLUMN use_name_as_context BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE monitored_channels ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
            ]:
                try:
                    c.execute(stmt)
                except Exception:
                    pass  # columna ya existe — OK

    def wal_checkpoint(self):
        # [V4#14] Trunca el archivo .db-wal cuando ha crecido.
        with self.conn() as c:
            try:
                c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass

    def get_active_channel_map(self) -> dict[str, dict]:
        """
        Devuelve dict {channel_id → info} de canales activos.
        info = {game_id, channel_name, use_name_as_context}
        """
        with self.conn() as c:
            rows = c.execute(
                "SELECT channel_id, game_id, channel_name, use_name_as_context "
                "FROM monitored_channels WHERE active=1"
            ).fetchall()
        return {
            r["channel_id"]: {
                "game_id":              int(r["game_id"]),
                "channel_name":         r["channel_name"],
                "use_name_as_context":  bool(r["use_name_as_context"]),
            }
            for r in rows
        }

    def add_channel(self, channel_id, guild_id, game_id,
                    channel_name: str = "", use_name_as_context: bool = False, user_id: str = ""):
        with self.transaction() as c:
            existing = c.execute(
                "SELECT active, user_id FROM monitored_channels WHERE channel_id=?",
                (channel_id,)
            ).fetchone()
            if existing:
                if existing["active"] and existing["user_id"] == user_id:
                    return False
                c.execute(
                    "UPDATE monitored_channels "
                    "SET active=1, game_id=?, channel_name=?, use_name_as_context=?, user_id=? "
                    "WHERE channel_id=?",
                    (game_id, channel_name, use_name_as_context, user_id, channel_id)
                )
                return True
            c.execute(
                "INSERT INTO monitored_channels "
                "(channel_id, guild_id, game_id, channel_name, use_name_as_context, user_id) "
                "VALUES (?,?,?,?,?,?)",
                (channel_id, guild_id, game_id, channel_name, use_name_as_context, user_id)
            )
        return True

    def remove_channel(self, channel_id):
        with self.transaction() as c:
            cur = c.execute(
                "UPDATE monitored_channels SET active=0 WHERE channel_id=? AND active=1",
                (channel_id,)
            )
        return cur.rowcount > 0

    def remove_server_channels(self, guild_id, game_id, user_id: str = ""):
        with self.transaction() as c:
            if user_id:
                cur = c.execute(
                    "DELETE FROM monitored_channels WHERE guild_id=? AND game_id=? AND user_id=?",
                    (guild_id, game_id, user_id)
                )
            else:
                cur = c.execute(
                    "DELETE FROM monitored_channels WHERE guild_id=? AND game_id=?",
                    (guild_id, game_id)
                )
        return cur.rowcount > 0

    def remove_user_channels(self, user_id: str):
        with self.transaction() as c:
            cur = c.execute(
                "DELETE FROM monitored_channels WHERE user_id=?",
                (user_id,)
            )
        return cur.rowcount > 0

    def list_channels(self, game_id: "int | None" = None, user_id: str = ""):
        with self.conn() as c:
            if game_id is not None and user_id:
                rows = c.execute(
                    "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context, user_id FROM monitored_channels WHERE game_id=? AND user_id=? ORDER BY guild_id",
                    (game_id, user_id)
                ).fetchall()
            elif game_id is not None:
                rows = c.execute(
                    "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context, user_id FROM monitored_channels WHERE game_id=? ORDER BY guild_id",
                    (game_id,)
                ).fetchall()
            elif user_id:
                rows = c.execute(
                    "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context, user_id FROM monitored_channels WHERE user_id=? ORDER BY guild_id",
                    (user_id,)
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context, user_id FROM monitored_channels ORDER BY guild_id"
                ).fetchall()
        return [{"channel_id": r["channel_id"], "guild_id": r["guild_id"],
                 "game_id": int(r["game_id"]), "active": bool(r["active"]), "channel_name": r["channel_name"],
                 "use_name_as_context": bool(r["use_name_as_context"]), "user_id": r["user_id"]} for r in rows]

    def list_channels_for_guild(self, guild_id, user_id: str = ""):
        with self.conn() as c:
            rows = c.execute(
                "SELECT channel_id, game_id, active, channel_name, use_name_as_context FROM monitored_channels WHERE guild_id=?",
                (guild_id,)
            ).fetchall()
        return [{"channel_id": r["channel_id"], "game_id": int(r["game_id"]),
                 "active": bool(r["active"]), "channel_name": r["channel_name"], "use_name_as_context": bool(r["use_name_as_context"])} for r in rows]

    def deactivate_guild_channels(self, guild_id):
        """[BUG#8] Desactiva (no borra) los canales de un servidor."""
        with self.transaction() as c:
            count = c.execute(
                "UPDATE monitored_channels SET active=0 WHERE guild_id=? AND active=1",
                (guild_id,)
            ).rowcount
        return count

    def set_game_channels_active(self, game_id: int, active: bool) -> int:
        """Activa o desactiva todos los canales de un juego. Devuelve filas afectadas."""
        with self.transaction() as c:
            cur = c.execute(
                "UPDATE monitored_channels SET active=? WHERE game_id=?",
                (1 if active else 0, game_id)
            )
        return cur.rowcount


# ─────────────────────────────────────────────────────────────────
# Bot de Discord
# ─────────────────────────────────────────────────────────────────

class DiscordMonitorBot(discord.Client):
    """
    Escucha on_message en tiempo real.

    Contexto — Opción C:
      Si el mensaje es una reply, sube la cadena de replies hasta el
      mensaje raíz usando channel.fetch_message() (máx. CONTEXT_WINDOW
      saltos para no hacer demasiadas requests a la API de Discord).
      Si no es reply, coge los últimos CONTEXT_WINDOW mensajes del canal
      con channel.history() como ventana conversacional.

      En ambos casos se filtran:
        - Mensajes del propio bot
        - Mensajes de otros bots (type=bot)
        - Mensajes de sistema (type != default | reply)
        - Mensajes vacíos o eliminados
    """

    def __init__(self, db: Database, publisher: MessagePublisher):
        intents = discord.Intents.none()
        intents.guilds = True
        intents.guild_messages = True
        intents.message_content = True
        super().__init__(intents=intents)

        self.db = db
        self.publisher = publisher

        # [BUG#3] Caché como dict {channel_id → {game_id, channel_name, use_name_as_context}}
        self._channel_map: dict[str, dict] = {}
        self._cache_lock = threading.Lock()

        # [V4#13] Caché en memoria de mensajes recientes por canal.
        # Cada canal monitorizado tiene un deque con los últimos
        # CONTEXT_WINDOW mensajes válidos. Cuando llega un mensaje nuevo,
        # su contexto se construye desde aquí en lugar de llamar a
        # channel.history() (que cuesta una request HTTP a Discord).
        # Solo guardamos {id, text}.
        self._recent_messages: dict[str, deque] = {}
        self._recent_lock = threading.Lock()

        # [V5#1] Burst buffer: pending messages per channel being coalesced.
        # Key = channel_id, Value = PendingBurst.
        # When the same user sends multiple messages in rapid succession,
        # they are accumulated here and flushed as a single coalesced message.
        self._pending_bursts: dict[str, PendingBurst] = {}

        # [V4#1] Loop del bot, asignado explícitamente en run_bot.
        # bot.loop en discord.py 2.x puede ser None o lanzar error si
        # se accede antes del start. Asignamos el nuestro propio.
        self._monitor_loop: Optional[asyncio.AbstractEventLoop] = None

    def refresh_channel_cache(self):
        new_map = self.db.get_active_channel_map()
        with self._cache_lock:
            self._channel_map = new_map
        logger.info(f"Caché actualizada: {len(new_map)} canales activos")

    def get_game_id(self, channel_id: str) -> Optional[int]:
        """[BUG#3] Una sola lectura de memoria, sin query SQLite."""
        with self._cache_lock:
            info = self._channel_map.get(channel_id)
            return info["game_id"] if info else None

    def get_channel_info(self, channel_id: str) -> Optional[dict]:
        """Devuelve {game_id, channel_name, use_name_as_context} o None."""
        with self._cache_lock:
            return self._channel_map.get(channel_id)

    def channel_count(self) -> int:
        """[V4#11] Acceso público al número de canales activos."""
        with self._cache_lock:
            return len(self._channel_map)

    def _push_recent(self, channel_id: str, message_id: str, text: str,
                     user_id: str = "", timestamp: int = 0):
        """[V4#13] Adds a message to the channel's recent cache."""
        with self._recent_lock:
            if channel_id not in self._recent_messages:
                self._recent_messages[channel_id] = deque(maxlen=CONTEXT_WINDOW)
            self._recent_messages[channel_id].append({
                "id": message_id, "text": text,
                "user_id": user_id, "timestamp": timestamp,
            })

    def _get_recent_context(self, channel_id: str) -> list[dict]:
        """[V4#13] Devuelve copia de los mensajes en caché del canal."""
        with self._recent_lock:
            buf = self._recent_messages.get(channel_id)
            if not buf:
                return []
            # list() copia para no devolver referencia al deque interno.
            return list(buf)

    async def on_ready(self):
        logger.info(f"Bot conectado como: {self.user}")
        logger.info(f"Servidores: {[g.name for g in self.guilds]}")
        self.refresh_channel_cache()
        # Pre-cargar caché de mensajes recientes tras reinicio
        with self._cache_lock:
            channel_ids = list(self._channel_map.keys())
        loaded = 0
        for cid in channel_ids:
            try:
                channel = self.get_channel(int(cid))
                if channel is None:
                    continue
                msgs = []
                async for msg in channel.history(limit=CONTEXT_WINDOW):
                    if self._is_valid_context_message(msg):
                        msgs.append(msg)
                for msg in reversed(msgs):  # oldest first
                    self._push_recent(
                        cid, str(msg.id), msg.content,
                        user_id=str(msg.author.id),
                        timestamp=int(msg.created_at.timestamp()),
                    )
                loaded += 1
            except Exception:
                logger.warning(f"No se pudo pre-cargar historial del canal {cid}")
        logger.info(f"Caché pre-cargada: {loaded}/{len(channel_ids)} canales")


    async def on_message(self, message: discord.Message):
        # [V4#2] Quick validations (no I/O)
        if message.author == self.user:
            return
        if message.author.bot:
            return
        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return
        if not message.content or not message.content.strip():
            return

        channel_id = str(message.channel.id)
        game_id = self.get_game_id(channel_id)
        if game_id is None:
            return

        user_id = str(message.author.id)
        msg_timestamp = int(message.created_at.timestamp())

        # [V5#1] Burst coalescing logic
        pending = self._pending_bursts.get(channel_id)

        if pending:
            if pending.user_id == user_id:
                # Same user continues typing → append to burst, reset timer
                pending.texts.append(message.content)
                pending.message_ids.append(str(message.id))
                if len(message.attachments) > 0:
                    pending.has_attachments = True
                self._reset_burst_timer(channel_id)
                return
            else:
                # Different user interrupted → flush previous burst NOW
                await self._flush_burst(channel_id)

        # Start a new burst for this user
        is_reply = (
            message.reference is not None
            and message.reference.message_id is not None
        )
        reply_to_id = str(message.reference.message_id) if is_reply else None

        self._pending_bursts[channel_id] = PendingBurst(
            user_id=user_id,
            channel_id=channel_id,
            game_id=game_id,
            guild_id=str(message.guild.id) if message.guild else "",
            texts=[message.content],
            message_ids=[str(message.id)],
            first_timestamp=msg_timestamp,
            is_reply=is_reply,
            reply_to_id=reply_to_id,
            has_attachments=len(message.attachments) > 0,
            channel=message.channel,
        )
        self._reset_burst_timer(channel_id)

    def _reset_burst_timer(self, channel_id: str):
        """[V5#1] Cancel existing timer and schedule a new flush."""
        pending = self._pending_bursts.get(channel_id)
        if not pending:
            return
        if pending.timer_handle:
            pending.timer_handle.cancel()
        loop = self._monitor_loop
        if loop:
            def _on_timeout():
                loop.create_task(self._flush_burst(channel_id))
            pending.timer_handle = loop.call_later(BURST_TIMEOUT, _on_timeout)

    async def _flush_burst(self, channel_id: str):
        """
        [V5#1] Flush a pending burst: coalesce all fragments into one message,
        build context, and publish to Redis.
        """
        pending = self._pending_bursts.pop(channel_id, None)
        if not pending:
            return

        if pending.timer_handle:
            pending.timer_handle.cancel()

        try:
            # Coalesce all text fragments into a single message
            coalesced_text = "\n".join(pending.texts)
            canonical_id = pending.message_ids[0]  # first msg ID = canonical

            # Build context
            if pending.is_reply and pending.reply_to_id:
                context = await self._build_reply_chain(
                    pending.channel, pending.reply_to_id
                )
            else:
                # Window mode with 5-minute age limit
                ctx = self._get_recent_context(channel_id)
                context = []
                for c in ctx:
                    # Enforce CONTEXT_MAX_AGE (5 min)
                    msg_ts = c.get("timestamp", 0)
                    if msg_ts and abs(pending.first_timestamp - msg_ts) >= CONTEXT_MAX_AGE:
                        continue
                    context.append({"id": c["id"], "text": c["text"]})

            # Push coalesced message to recent cache (for future context)
            # Pushed AFTER building context so we don't accidentally include ourselves
            # but we DO inherit context from our own previous messages (same author within 5 mins).
            self._push_recent(
                channel_id, canonical_id, coalesced_text,
                user_id=pending.user_id,
                timestamp=pending.first_timestamp,
            )

            # Resolve channel_name for pipeline context prefix
            channel_info = self.get_channel_info(channel_id)
            channel_name_ctx = None
            if channel_info and channel_info.get("use_name_as_context"):
                channel_name_ctx = channel_info.get("channel_name")

            msg = DiscordMessage(
                type="message",
                game_id=pending.game_id,
                channel_id=channel_id,
                guild_id=pending.guild_id,
                message_id=canonical_id,
                text=coalesced_text,
                timestamp=pending.first_timestamp,
                fetched_at=int(time.time()),
                has_attachments=pending.has_attachments,
                is_reply=pending.is_reply,
                reply_to_id=pending.reply_to_id,
                context=context,
                channel_name=channel_name_ctx,
            )

            n = len(pending.texts)
            label = f"({n} fragments)" if n > 1 else ""
            logger.info(f"Publishing coalesced message {canonical_id} {label} to Redis")
            self.publisher.publish(msg)
            logger.info(f"Published OK {canonical_id}")

        except Exception:
            logger.exception(
                f"Error flushing burst for channel {channel_id} "
                f"(messages: {pending.message_ids})"
            )
    
    async def _build_reply_chain(
        self,
        channel: discord.TextChannel,
        root_message_id: str,
    ) -> list[dict]:
        """
        Sube la cadena de replies hasta el mensaje raíz o hasta
        CONTEXT_WINDOW saltos (lo que ocurra primero).
        Devuelve la cadena ordenada del más antiguo al más reciente.
        """
        chain = []
        current_id = root_message_id
        visited = set()

        for _ in range(CONTEXT_WINDOW):
            if current_id in visited:
                break
            visited.add(current_id)

            try:
                msg = await channel.fetch_message(int(current_id))
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                break

            if not self._is_valid_context_message(msg):
                break

            chain.append({"id": str(msg.id), "text": msg.content})

            if msg.reference and msg.reference.message_id:
                current_id = str(msg.reference.message_id)
            else:
                break

        chain.reverse()
        return chain

    def _is_valid_context_message(self, msg: discord.Message) -> bool:
        """
        Filtra mensajes que no aportan valor al análisis de sentimientos.
        """
        if msg.author == self.user: return False
        if msg.author.bot: return False
        if msg.type not in (discord.MessageType.default, discord.MessageType.reply): return False
        if not msg.content or not msg.content.strip(): return False
        return True

    async def on_guild_join(self, guild: discord.Guild):
        logger.info(f"Bot añadido al servidor: {guild.name} (id={guild.id})")

    async def on_guild_remove(self, guild: discord.Guild):
        logger.info(f"Bot eliminado del servidor: {guild.name} (id={guild.id})")
        # [BUG#8] Desactivar (no borrar) — el cliente recupera config si reinvita
        count = self.db.deactivate_guild_channels(str(guild.id))
        logger.info(f"  {count} canales desactivados (recuperables si reinvita el bot)")
        self.refresh_channel_cache()

    async def on_error(self, event_method: str, *args, **kwargs):
        logger.exception(f"Error en evento {event_method}")


# ─────────────────────────────────────────────────────────────────
# API FastAPI
# ─────────────────────────────────────────────────────────────────

def create_api(bot: DiscordMonitorBot, db: Database) -> FastAPI:
    app = FastAPI(title="Discord Monitor API", version="3.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET","POST","DELETE","PATCH"], allow_headers=["Content-Type", "X-API-Key"], allow_credentials=False,)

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

    class AddChannelRequest(BaseModel):
        channel_id:          str
        game_id:             int
        use_name_as_context: bool = False
        user_id:             str = ""

    class ChannelResponse(BaseModel):
        channel_id: str; guild_id: str; game_id: int; active: bool; channel_name: str | None = None; use_name_as_context: bool = False

    @app.get("/health")
    def health():
        return {
            "status": "ok", "service": "discord-monitor",
            "bot_connected": not bot.is_closed(),
            "guilds": len(bot.guilds),
            # [V4#11] Usar método público en lugar de _channel_map directamente
            "active_channels": bot.channel_count(),
        }

    @app.get("/invite")
    def get_invite_url():
        if not DISCORD_CLIENT_ID:
            raise HTTPException(500, "DISCORD_CLIENT_ID no configurado")
        url = (
            f"https://discord.com/api/oauth2/authorize"
            f"?client_id={DISCORD_CLIENT_ID}"
            f"&permissions={BOT_PERMISSIONS}"
            f"&scope=bot"
        )
        return {"invite_url": url}

    @app.get("/servers")                                                                                                                       
    def list_servers(game_id: int | None = None, user_id: str = ""):                                                                                              
        """                                                                                                                                    
        Si se pasa game_id, devuelve solo los guilds que tienen canales                                                                        
        monitorizados activos para ese juego.                                                                                                  
        Si es la primera vinculación (no hay canales activos aún), devuelve todos los disponibles.                                                             
        """                                                                                                                                    
        if game_id is not None:                                                                                                                
            # Obtener guild_ids con canales activos para este juego                                                                            
            allowed_guilds = {
                ch["guild_id"]
                for ch in db.list_channels(game_id=game_id, user_id=user_id)
                if ch["active"]
            }                                                                                                                                  
            # SOLUCIÓN: Si no hay canales en la BD para este juego, permitimos seleccionar cualquiera
            # pero EXCLUYENDO aquellos que ya tienen canales activos de otros usuarios para proteger la privacidad.
            if not allowed_guilds:                                                                                                             
                other_users_guilds = {
                    ch["guild_id"]
                    for ch in db.list_channels()
                    if ch["user_id"] and ch["user_id"] != user_id
                }
                guilds = [g for g in bot.guilds if str(g.id) not in other_users_guilds]                                                                           
            else:                                                                                                                              
                guilds = [g for g in bot.guilds if str(g.id) in allowed_guilds]                                                                
        else:                                                                                                                                  
            guilds = bot.guilds                                                                                                                
                                                                                                                                                   
        return [                                                                                                                               
            {                                                                                                                                  
                "guild_id":     str(g.id),                                                                                                     
                "name":         g.name,                                                                                                        
                "icon":         str(g.icon) if g.icon else None,                                                                               
                "member_count": g.member_count,                                                                                                
            }                                                                                                                                  
            for g in guilds                                                                                                                    
        ]                                            

    @app.get("/servers/{guild_id}/channels")                                                                                                   
    def list_guild_channels(guild_id: str, game_id: int | None = None, user_id: str = ""):                                                                                                    
        # Intentar de la caché síncrona y, si no, buscar en la lista de guilds cargados                                                        
        guild = bot.get_guild(int(guild_id))                                                                                                   
        if not guild:                                                                                                                          
            raise HTTPException(404, f"Servidor {guild_id} no encontrado")                                                               
        # Forzar fetch fresco de canales desde la API de Discord          
        future = asyncio.run_coroutine_threadsafe(
            guild.fetch_channels(),
            bot._monitor_loop
        )
        try:
            all_channels = future.result(timeout=10)
        except Exception as e:
            raise HTTPException(502, f"Error al obtener canales de Discord: {e}")

        monitored = {
            ch["channel_id"]: ch
            for ch in db.list_channels_for_guild(guild_id, user_id=user_id)
            if ch["active"] and (game_id is None or ch["game_id"] == game_id)
        }
        channels = []
        for ch in all_channels:
            if not isinstance(ch, discord.TextChannel):
                continue
            if not ch.permissions_for(guild.me).read_messages:
                continue
            cid = str(ch.id)
            channels.append({
                "channel_id": cid,
                "name":       ch.name,
                "category":   ch.category.name if ch.category else None,
                "monitored":  cid in monitored,
                "game_id":    monitored.get(cid, {}).get("game_id"),
            })
        return channels

    @app.get("/channels", response_model=list[ChannelResponse])
    def list_channels(game_id: int | None = None, user_id: str = ""):
        return db.list_channels(game_id=game_id, user_id=user_id)

    @app.post("/channels", status_code=201, response_model=ChannelResponse)
    def add_channel(body: AddChannelRequest):
        if not body.channel_id.isdigit():
            raise HTTPException(422, "channel_id debe ser un ID numérico de Discord")
        channel = bot.get_channel(int(body.channel_id))
        if channel is None:
            raise HTTPException(404, f"Canal {body.channel_id} no encontrado")
        # El nombre viene del objeto Discord — más robusto que recibirlo del frontend
        channel_name = channel.name
        guild_id = str(channel.guild.id)
        if not db.add_channel(body.channel_id, guild_id, body.game_id,
                              channel_name=channel_name,
                              use_name_as_context=body.use_name_as_context,
                              user_id=body.user_id):
            raise HTTPException(409, f"Canal {body.channel_id} ya monitorizado")
        bot.refresh_channel_cache()
        logger.info(
            f"Canal activado: {body.channel_id} ({channel_name!r}, "
            f"game_id={body.game_id}, ctx={body.use_name_as_context})"
        )
        return ChannelResponse(
            channel_id=body.channel_id, guild_id=guild_id,
            game_id=body.game_id, active=True
        )

    @app.delete("/channels/{channel_id}", status_code=204)
    def remove_channel(channel_id: str):
        if not db.remove_channel(channel_id):
            raise HTTPException(404, f"Canal {channel_id} no encontrado o ya inactivo")
        bot.refresh_channel_cache()
        logger.info(f"Canal desactivado: {channel_id}")

    @app.delete("/servers/{guild_id}", status_code=204)
    def remove_server(guild_id: str, game_id: int, user_id: str = ""):
        if not db.remove_server_channels(guild_id, game_id, user_id=user_id):
            raise HTTPException(404, f"No se encontraron canales para el servidor {guild_id} y juego {game_id}")
        bot.refresh_channel_cache()
        logger.info(f"Servidor desvinculado del juego {game_id}: {guild_id}")

    @app.delete("/users/{user_id}", status_code=204)
    def remove_user(user_id: str):
        # 1. Obtener todos los guild_ids que el usuario tiene registrados
        channels = db.list_channels(user_id=user_id)
        guild_ids = {ch["guild_id"] for ch in channels}

        # 2. Eliminar todos los canales de este usuario de la base de datos
        db.remove_user_channels(user_id)
        
        # 3. Para cada servidor, si ya no tiene ningún canal monitorizado activo en la BD
        # (por parte de ningún usuario), y el bot está en el servidor, hacer que el bot se salga.
        for guild_id in guild_ids:
            active_channels_in_guild = [
                ch for ch in db.list_channels()
                if ch["guild_id"] == guild_id and ch["active"]
            ]
            if not active_channels_in_guild:
                try:
                    guild = bot.get_guild(int(guild_id))
                    if guild is not None:
                        logger.info(f"Saliendo del servidor {guild.name} ({guild_id}) porque no quedan canales monitorizados.")
                        asyncio.run_coroutine_threadsafe(guild.leave(), bot._monitor_loop)
                except Exception as e:
                    logger.error(f"Error al intentar que el bot salga del servidor {guild_id}: {e}")

        bot.refresh_channel_cache()
        logger.info(f"Datos del usuario eliminados en Discord monitor: {user_id}")

    class UpdateChannelRequest(BaseModel):
        use_name_as_context: bool

    @app.patch("/channels/{channel_id}", status_code=200)
    def update_channel(channel_id: str, body: UpdateChannelRequest):
        """Actualiza use_name_as_context de un canal ya registrado."""
        with db.transaction() as c:
            cur = c.execute(
                "UPDATE monitored_channels "
                "SET use_name_as_context=? "
                "WHERE channel_id=? AND active=1",
                (body.use_name_as_context, channel_id)
            )
        if cur.rowcount == 0:
            raise HTTPException(404, f"Canal {channel_id} no encontrado o inactivo")
        with db.conn() as c:
            row = c.execute(
                "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context "
                "FROM monitored_channels WHERE channel_id=?",
                (channel_id,)
            ).fetchone()

        if not row:
            raise HTTPException(500, "Canal actualizado pero no encontrado en BD")

        bot.refresh_channel_cache()
        logger.info(f"Canal {channel_id} ctx={body.use_name_as_context}")

        return ChannelResponse(
            channel_id=row["channel_id"],
            guild_id=row["guild_id"],
            game_id=int(row["game_id"]),
            active=bool(row["active"]),
            channel_name=row["channel_name"],
            use_name_as_context=bool(row["use_name_as_context"]),
        )

    class SetActiveRequest(BaseModel):
        active: bool

    @app.patch("/games/{game_id}/active", status_code=200)
    def set_game_active(game_id: int, body: SetActiveRequest):
        affected = db.set_game_channels_active(game_id, body.active)
        if affected == 0:
            raise HTTPException(404, f"No hay canales para game_id={game_id}")
        return {"game_id": game_id, "active": body.active, "channels_affected": affected}
    return app


# ─────────────────────────────────────────────────────────────────
# Runner del bot
# ─────────────────────────────────────────────────────────────────

def run_bot(bot: DiscordMonitorBot, token: str):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    # [V4#1] Asignar el loop al bot para que handle_sigterm pueda
    # acceder a él de forma segura (bot.loop puede dar error en discord.py 2.x).
    bot._monitor_loop = loop
    try:
        loop.run_until_complete(bot.start(token))
    except Exception as e:
        logger.exception(f"Error en el bot de Discord: {e}")
    finally:
        loop.close()


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

def main():
    if not DISCORD_BOT_TOKEN:
        logger.error("DISCORD_BOT_TOKEN no configurado")
        sys.exit(1)
    if not DISCORD_CLIENT_ID:
        logger.warning("DISCORD_CLIENT_ID no configurado — /invite no funcionará")

    logger.info("=" * 60)
    logger.info("Discord Monitor v2 — arrancando")
    logger.info(f"DB: {DB_PATH} | Redis: {REDIS_URL} | API: {API_HOST}:{API_PORT}")
    logger.info(f"Auth: {'ACTIVA (X-API-Key)' if API_SECRET else 'DESACTIVADA — configura API_SECRET en producción'}")
    logger.info(f"Contexto: ventana={CONTEXT_WINDOW} msgs | burst={BURST_TIMEOUT}s | max_age={CONTEXT_MAX_AGE}s")
    logger.info("=" * 60)

    db = Database(DB_PATH)
    publisher = MessagePublisher(make_redis_client(REDIS_URL))
    bot = DiscordMonitorBot(db, publisher)

    # [V4#1] Usar bot._monitor_loop en lugar de bot.loop.
    # bot.loop en discord.py 2.x es propiedad calculada que puede
    # lanzar error si se accede antes del start. _monitor_loop lo
    # asignamos nosotros explícitamente en run_bot.
    def handle_sigterm(signum, _frame):
        logger.info(f"Señal {signum} — cerrando bot y API")
        loop = bot._monitor_loop
        if loop is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(bot.close(), loop)
            try:
                future.result(timeout=10)
            except Exception:
                # Si bot.close() falla o tarda más de 10s, el proceso
                # morirá igualmente al salir de main(). PM2 lo reinicia.
                pass

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    bot_thread = threading.Thread(
        target=run_bot, args=(bot, DISCORD_BOT_TOKEN),
        daemon=True, name="discord-bot"
    )
    bot_thread.start()
    logger.info("Bot iniciado en background")

    api = create_api(bot, db)
    uvicorn.run(api, host=API_HOST, port=API_PORT, log_config=None, access_log=False)
    logger.info("Discord Monitor — terminado")


if __name__ == "__main__":
    main()
