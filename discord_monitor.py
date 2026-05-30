"""
discord_monitor.py — v3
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
                    channel_name: str = "", use_name_as_context: bool = False):
        with self.transaction() as c:
            existing = c.execute(
                "SELECT active FROM monitored_channels WHERE channel_id=?",
                (channel_id,)
            ).fetchone()
            if existing:
                if existing["active"]: return False
                c.execute(
                    "UPDATE monitored_channels "
                    "SET active=1, game_id=?, channel_name=?, use_name_as_context=? "
                    "WHERE channel_id=?",
                    (game_id, channel_name, use_name_as_context, channel_id)
                )
                return True
            c.execute(
                "INSERT INTO monitored_channels "
                "(channel_id, guild_id, game_id, channel_name, use_name_as_context) "
                "VALUES (?,?,?,?,?)",
                (channel_id, guild_id, game_id, channel_name, use_name_as_context)
            )
        return True

    def remove_channel(self, channel_id):
        with self.transaction() as c:
            cur = c.execute(
                "UPDATE monitored_channels SET active=0 WHERE channel_id=? AND active=1",
                (channel_id,)
            )
        return cur.rowcount > 0

    def list_channels(self):
        with self.conn() as c:
            rows = c.execute(
                "SELECT channel_id, guild_id, game_id, active, channel_name, use_name_as_context FROM monitored_channels ORDER BY guild_id"
            ).fetchall()
        return [{"channel_id": r["channel_id"], "guild_id": r["guild_id"],
                 "game_id": int(r["game_id"]), "active": bool(r["active"]), "channel_name": r["channel_name"], "use_name_as_context": bool(r["use_name_as_context"])} for r in rows]

    def list_channels_for_guild(self, guild_id):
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

    def _push_recent(self, channel_id: str, message_id: str, text: str):
        """[V4#13] Añade un mensaje a la caché del canal."""
        with self._recent_lock:
            if channel_id not in self._recent_messages:
                # maxlen = CONTEXT_WINDOW garantiza que solo guardamos
                # los últimos N mensajes. Cuando se llena, los antiguos
                # se descartan automáticamente al añadir nuevos.
                self._recent_messages[channel_id] = deque(maxlen=CONTEXT_WINDOW)
            self._recent_messages[channel_id].append({
                "id": message_id, "text": text,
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
                for msg in reversed(msgs):  # más antiguo primero
                    self._push_recent(cid, str(msg.id), msg.content)
                loaded += 1
            except Exception:
                logger.warning(f"No se pudo pre-cargar historial del canal {cid}")
        logger.info(f"Caché pre-cargada: {loaded}/{len(channel_ids)} canales")


    async def on_message(self, message: discord.Message):
        # [V4#2] on_message NO debe hacer trabajo bloqueante.
        # Si llegan muchos mensajes a la vez y construir el contexto
        # tarda (fetch_message para replies puede esperar segundos),
        # bloqueamos el event loop y Discord no entrega los siguientes.
        # Solución: validamos rápido y delegamos en una tarea aparte.

        # Validaciones rápidas (sin I/O)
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

        # [V4#2] Lanzar el procesamiento como task independiente.
        # Discord puede seguir entregando mensajes mientras este task
        # construye contexto y publica en Redis.
        self._push_recent(channel_id, str(message.id), message.content)
        asyncio.create_task(self._process_message(message, channel_id, game_id))

    async def _process_message(
        self,
        message: discord.Message,
        channel_id: str,
        game_id: int,
    ):
        """
        [V4#2] Procesamiento del mensaje en task aparte.
        Construye contexto, publica en Redis, y actualiza la caché.
        Cualquier excepción se loguea sin afectar al event loop principal.
        """
        try:
            logger.info(f"Procesando mensaje {message.id} canal {channel_id}")
            now = int(time.time())

            # Detectar si es reply
            is_reply = message.reference is not None
            reply_to_id = None
            if is_reply and message.reference.message_id:
                reply_to_id = str(message.reference.message_id)

            # [V4#13] Construir contexto. Si es reply, sube cadena vía API.
            # Si no es reply, construye desde la caché en memoria (sin I/O).
            context = await self._build_context(
                message, channel_id, is_reply, reply_to_id
            )
            channel_info = self.get_channel_info(channel_id)
            channel_name_ctx = None
            if channel_info and channel_info.get("use_name_as_context"):
                channel_name_ctx = channel_info.get("channel_name")

            msg = DiscordMessage(
                type="message",
                game_id=game_id,
                channel_id=channel_id,
                guild_id=str(message.guild.id) if message.guild else "",
                message_id=str(message.id),
                text=message.content,
                timestamp=int(message.created_at.timestamp()),
                fetched_at=now,
                has_attachments=len(message.attachments) > 0,
                is_reply=is_reply,
                reply_to_id=reply_to_id,
                context=context,
                channel_name=channel_name_ctx,   # None si use_name_as_context=False
            )
            logger.info(f"Publicando mensaje {message.id} en Redis")
            self.publisher.publish(msg)
            logger.info(f"Publicado OK {message.id}")

        except Exception:
            # [V4#2] Capturar todo: este task corre fuera de on_message
            # y una excepción no manejada aquí no se reportaría.
            logger.exception(f"Error procesando mensaje {message.id}")

    async def _build_context(
        self,
        message: discord.Message,
        channel_id: str,
        is_reply: bool,
        reply_to_id: Optional[str],
    ) -> list[dict]:
        """
        Opción C: hilo de reply si es reply, ventana si no lo es.
        Devuelve [{id, text}, ...] del más antiguo al más reciente.
        """
        if is_reply and reply_to_id:
            # Reply → sube cadena (sigue requiriendo fetch_message).
            return await self._build_reply_chain(message.channel, reply_to_id)
        else:
            ctx = self._get_recent_context(channel_id)
            # Excluir el mensaje actual (ya fue añadido en on_message)
            return [c for c in ctx if c["id"] != str(message.id)]
    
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
    def list_servers(game_id: int | None = None):                                                                                              
        """                                                                                                                                    
        Si se pasa game_id, devuelve solo los guilds que tienen canales                                                                        
        monitorizados activos para ese juego.                                                                                                  
        Si es la primera vinculación (no hay canales activos aún), devuelve todos.                                                             
        """                                                                                                                                    
        if game_id is not None:                                                                                                                
            # Obtener guild_ids con canales activos para este juego                                                                            
            channels = db.list_channels()                                                                                                      
            allowed_guilds = {                                                                                                                 
                ch["guild_id"]                                                                                                                 
                for ch in channels                                                                                                             
                if ch["game_id"] == game_id and ch["active"]                                                                                   
            }                                                                                                                                  
            # SOLUCIÓN: Si no hay canales en la BD para este juego, permitimos seleccionar cualquiera                                          
            if not allowed_guilds:                                                                                                             
                guilds = bot.guilds                                                                                                            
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
    def list_guild_channels(guild_id: str, game_id: int | None = None):                                                                                                    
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
            for ch in db.list_channels_for_guild(guild_id)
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
    def list_channels(game_id: int | None = None):
        channels = db.list_channels()
        if game_id is not None:
            channels = [ch for ch in channels if int(ch["game_id"]) == game_id]
        return channels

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
                              use_name_as_context=body.use_name_as_context):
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
    logger.info(f"Contexto: ventana={CONTEXT_WINDOW} msgs | hilo si es reply")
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
