"""Umvikana web front door: the page, LiveKit tokens, and a same-origin proxy.

The conversation itself happens between the browser and the agent over LiveKit.
This server only:

  * serves the page (and /setup, for trusting this machine from a phone);
  * mints a short-lived LiveKit token for a fresh room, with the agent
    dispatched into it, so no browser ever holds the LiveKit API secret;
  * proxies LiveKit signaling under /lk on its own origin. One origin means one
    certificate and one passcode: a phone that trusts https://<this-ip>:8600 can
    reach LiveKit without also trusting a second TLS port. Audio itself flows
    over WebRTC directly to livekit-server, as it should.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from livekit import api

from config import (GEMINI_VOICES, ROOT, Settings, ca_certificate, list_local_voices,
                    select_tts)

log = logging.getLogger('umvikana.server')

COOKIE = 'umvikana_key'
# The CA download has to stay open: a device cannot authenticate politely
# before it trusts the certificate it is being served over.
OPEN_PATHS = {'/api/ca.crt'}
# Headers that describe one hop, not the message, and must not be forwarded.
HOP_HEADERS = {'connection', 'keep-alive', 'transfer-encoding', 'upgrade', 'host',
               'content-length', 'content-encoding'}
# A token's room does not exist until its caller joins, so each token holds a
# line for this long; after that only the live room counts.
RESERVATION_SECONDS = 30
# How soon a caller told "all lines are busy" should ask again.
BUSY_RETRY_SECONDS = 4


def create_app(settings: Settings | None = None, livekit_api=None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        app.state.lk = livekit_api
        if app.state.lk is None and not settings.missing():
            app.state.lk = api.LiveKitAPI(settings.livekit_http_url, settings.livekit_api_key,
                                          settings.livekit_api_secret)
        try:
            yield
        finally:
            if app.state.lk is not None and livekit_api is None:
                await app.state.lk.aclose()
            await app.state.http.close()

    app = FastAPI(title='Umvikana', lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    # Lines handed out but not yet seen as rooms: room name -> expiry time.
    # Checked and taken under one lock, so two callers pressing start at the
    # same moment can never both take the last line.
    reservations: dict[str, float] = {}
    admission = asyncio.Lock()

    def authorized(request_or_ws) -> bool:
        if not settings.token:
            return True
        return secrets.compare_digest(request_or_ws.cookies.get(COOKIE, ''), settings.token)

    @app.middleware('http')
    async def gate(request, call_next):
        if not settings.token or request.url.path in OPEN_PATHS:
            return await call_next(request)
        if request.query_params.get('key') == settings.token:
            # Trade the visible key for a cookie, then drop it from the address
            # bar so it is not left in history or copied into a chat.
            response = RedirectResponse(request.url.remove_query_params('key'), status_code=303)
            response.set_cookie(COOKIE, settings.token, httponly=True, samesite='lax',
                                secure=request.url.scheme == 'https', max_age=30 * 24 * 3600)
            return response
        if authorized(request):
            return await call_next(request)
        return HTMLResponse(
            '<!doctype html><html lang=rw><meta charset=utf-8>'
            '<meta name=viewport content="width=device-width,initial-scale=1">'
            '<title>Umvikana — hakenewe ijambo ry\'ibanga</title>'
            '<body style="font:16px system-ui;background:#0b0e14;color:#eef2f9;padding:14vh 8vw;line-height:1.6">'
            '<h1 style="font-size:1.4rem">Uru rubuga rurafunze.</h1>'
            '<p style="color:#a3aec2">Fungura aderesi wahawe, harimo igice cyayo cya '
            '<code>?key=…</code>. Bikorwa rimwe gusa kuri buri gikoresho.</p></body></html>',
            status_code=401)

    @app.middleware('http')
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.update({
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
            'Permissions-Policy': 'microphone=(self), camera=(), geolocation=()',
            'Content-Security-Policy': (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; "
                "worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'self'; "
                "form-action 'self'")})
        return response

    # ------------------------------------------------------------ status
    async def livekit_reachable() -> bool:
        try:
            async with app.state.http.get(settings.livekit_http_url,
                                          timeout=aiohttp.ClientTimeout(total=2)) as response:
                return response.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def live_rooms() -> set[str]:
        # Every Umvikana room is a line in use, even before or just after its
        # caller: rooms are deleted when the call ends, empty ones within 30 s.
        rooms = await app.state.lk.room.list_rooms(api.ListRoomsRequest())
        return {room.name for room in rooms.rooms if room.name.startswith(settings.room_prefix)}

    async def lines_in_use() -> int:
        live = await live_rooms()
        now = time.monotonic()
        for room, expires in list(reservations.items()):
            if expires <= now or room in live:
                del reservations[room]      # expired, or its room now counts itself
        return len(live) + len(reservations)

    async def sessions_in_use() -> int | None:
        if app.state.lk is None:
            return None
        try:
            return await lines_in_use()
        except Exception:
            return None

    @app.get('/api/health')
    async def health():
        missing = settings.missing()
        whisper = Path(settings.asr_model).is_dir()
        livekit = await livekit_reachable()
        ready = not missing and whisper and livekit
        problem = None
        if missing:
            problem = f'Missing settings in .env: {", ".join(missing)}'
        elif not whisper:
            problem = f'Whisper checkpoint not found at {settings.asr_model}'
        elif not livekit:
            problem = 'LiveKit server is not reachable. Start everything with ./run.sh'
        return {
            'status': 'ready' if ready else 'error',
            'problem': problem,
            'models': {'stt': 'Whisper-Small-Kinyarwanda (kuri iyi mashini)',
                       'llm': settings.llm_model, 'tts': settings.tts_model,
                       'voice': settings.tts_voice},
            'livekit': livekit,
            'max_sessions': settings.max_sessions,
            'sessions_in_use': await sessions_in_use(),
            'max_session_seconds': settings.max_session_seconds,
            'lan': {'certificate': ca_certificate(settings) is not None,
                    'passcode': bool(settings.token)}}

    @app.get('/api/voices')
    async def voices():
        """Voice choices for both engines; local paths never leave the server."""
        return {
            'gemini': [{'id': name, 'label': name} for name in GEMINI_VOICES],
            'local': [{'id': name, 'label': name} for name in list_local_voices(settings)],
            'default': {'provider': settings.tts_provider, 'voice': settings.tts_voice},
        }

    # ------------------------------------------------------------ token
    @app.post('/api/token')
    async def token(request: Request):
        """A fresh room with the agent already dispatched into it."""
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(400, 'TTS selection must be an object.')
        try:
            tts_choice = select_tts(settings, body.get('tts_provider'), body.get('tts_voice'))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if settings.missing() or app.state.lk is None:
            raise HTTPException(503, 'Umvikana ntiyashyizweho neza: reba .env')
        room = f'{settings.room_prefix}{secrets.token_hex(6)}'
        async with admission:
            try:
                in_use = await lines_in_use()
            except Exception:
                log.exception('could not reach LiveKit')
                raise HTTPException(503, 'Seriveri ya LiveKit ntiboneka. Tangiza byose na ./run.sh')
            if in_use >= settings.max_sessions:
                # The page waits and asks again, so a caller queues instead of failing.
                return JSONResponse(
                    {'detail': 'Imirongo yose irakoreshwa. Tegereza gato, urahita uhuzwa.',
                     'busy': True, 'retry_after': BUSY_RETRY_SECONDS,
                     'in_use': in_use, 'max_sessions': settings.max_sessions},
                    status_code=503, headers={'Retry-After': str(BUSY_RETRY_SECONDS)})
            reservations[room] = time.monotonic() + RESERVATION_SECONDS
        log.info('line %d/%d: %s', in_use + 1, settings.max_sessions, room)
        identity = f'umukiriya-{secrets.token_hex(4)}'
        grant = api.VideoGrants(room_join=True, room=room, can_publish=True,
                                can_subscribe=True, can_publish_data=True)
        config = api.RoomConfiguration(
            name=room, empty_timeout=30, departure_timeout=10, max_participants=3,
            metadata=json.dumps(tts_choice),
            agents=[api.RoomAgentDispatch(agent_name=settings.agent_name)])
        jwt = (api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
               .with_identity(identity).with_name('Umukiriya')
               .with_grants(grant).with_room_config(config)
               .with_ttl(timedelta(minutes=10)).to_jwt())
        return {'token': jwt, 'room': room, 'identity': identity, 'path': '/lk', 'tts': tts_choice}

    # ------------------------------------------------------------ pages
    @app.get('/')
    async def index():
        return FileResponse(ROOT / 'static/index.html')

    @app.get('/setup')
    async def setup():
        """How to get a phone or laptop on this network talking to the agent."""
        return FileResponse(ROOT / 'static/setup.html')

    @app.get('/api/ca.crt')
    async def ca():
        """The local certificate authority, for installing on another device."""
        path = ca_certificate(settings)
        if path is None:
            raise HTTPException(404, 'No certificate authority yet. Run scripts/make-certs.sh.')
        return FileResponse(path, media_type='application/x-x509-ca-cert',
                            filename='umvikana-lan-ca.crt')

    # ------------------------------------------------------------ LiveKit proxy
    def upstream(path: str, query: str, websocket: bool) -> str:
        base = settings.livekit_url if websocket else settings.livekit_http_url
        return f'{base.rstrip("/")}/{path}' + (f'?{query}' if query else '')

    @app.get('/lk/{path:path}')
    async def signal_http(path: str, request: Request):
        """LiveKit's HTTP side of signaling (e.g. /rtc/validate after a failure)."""
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        try:
            async with app.state.http.get(upstream(path, request.url.query, False),
                                          headers=headers) as response:
                body = await response.read()
                passed = {k: v for k, v in response.headers.items()
                          if k.lower() not in HOP_HEADERS}
                return Response(body, status_code=response.status, headers=passed)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            raise HTTPException(502, 'LiveKit server is not reachable') from None

    @app.websocket('/lk/{path:path}')
    async def signal_ws(ws: WebSocket, path: str):
        # Same-origin only: a page on the internet must not be able to ride this
        # proxy just because the port is reachable.
        origin = ws.headers.get('origin')
        if origin:
            parsed = urlsplit(origin)
            if parsed.scheme not in ('http', 'https') or parsed.netloc != ws.headers.get('host'):
                await ws.close(code=1008)
                return
        if not authorized(ws):
            await ws.close(code=1008)
            return
        headers = {k: v for k, v in ws.headers.items()
                   if k.lower() in ('authorization', 'user-agent')}
        try:
            remote = await app.state.http.ws_connect(
                upstream(path, ws.url.query, True), headers=headers, heartbeat=None,
                timeout=aiohttp.ClientWSTimeout(ws_close=5), max_msg_size=0)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.warning('LiveKit signaling unreachable: %s', exc)
            await ws.close(code=1011)
            return
        await ws.accept()

        async def browser_to_livekit():
            while True:
                event = await ws.receive()
                if event['type'] == 'websocket.disconnect':
                    return
                if event.get('bytes') is not None:
                    await remote.send_bytes(event['bytes'])
                elif event.get('text') is not None:
                    await remote.send_str(event['text'])

        async def livekit_to_browser():
            async for message in remote:
                if message.type == aiohttp.WSMsgType.BINARY:
                    await ws.send_bytes(message.data)
                elif message.type == aiohttp.WSMsgType.TEXT:
                    await ws.send_text(message.data)
                else:
                    return

        tasks = [asyncio.create_task(browser_to_livekit()),
                 asyncio.create_task(livekit_to_browser())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await remote.close()
            with suppress(RuntimeError, WebSocketDisconnect):
                await ws.close()

    app.mount('/static', StaticFiles(directory=str(ROOT / 'static'), check_dir=False), name='static')
    return app


app = create_app()
