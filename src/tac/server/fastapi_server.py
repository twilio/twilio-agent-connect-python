"""TACFastAPIServer: Batteries-included FastAPI server for TAC channels.

This module provides FastAPIWebSocketAdapter (bridges FastAPI WebSocket to
WebSocketProtocol) and TACFastAPIServer (creates a FastAPI app with routes for
voice, messaging, and CI webhooks).

Requires: pip install "twilio-agent-connect[server]"
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, TypeAlias, cast

from tac.channels.base import BaseChannel
from tac.channels.websocket_protocol import WebSocketDisconnectError
from tac.context.base import error_log_fields
from tac.core.config import CALL_EVENT_KINDS, TACConfig, trim_voice_path
from tac.core.instance_cache import SignatureCheck, _TACBuildBackoffError
from tac.core.logging import _configure_tac_logger_once, get_logger, log_context
from tac.core.tac import TAC
from tac.models.voice import TwiMLRequest
from tac.server.config import TACServerConfig

if TYPE_CHECKING:
    from tac.channels.messaging import MessagingChannel
    from tac.channels.voice import VoiceChannel

try:
    import uvicorn
    from fastapi import Depends, FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse, Response
    from starlette.datastructures import FormData
    from starlette.websockets import WebSocketState
    from twilio.request_validator import RequestValidator

    from tac.server.signature_validation import (
        _FORBIDDEN_BODY,
        _build_websocket_url_and_params,
        _on_websocket_refused,
        _raw_websocket_url,
        _refuse_websocket,
        _websocket_host,
        _WebSocketRefused,
        build_http_signature_dependency,
        build_websocket_signature_dependency,
        form_repeats_key,
        query_repeats_key,
        signature_matches,
        validate_twilio_webhook,
    )
except ImportError as e:
    raise ImportError(
        "TACFastAPIServer requires FastAPI and uvicorn. "
        "Install with: pip install 'twilio-agent-connect[server]'"
    ) from e

logger = get_logger(__name__)

GetTAC: TypeAlias = Callable[[str, SignatureCheck], "Awaitable[TAC | None] | TAC | None"]
"""Returns the TAC for an Account SID, or `None` when the account is not a tenant.

Called as `get_tac(account_sid, verify)`. `verify(auth_token)` checks the
request's signature: call it before building a TAC, so a forged request builds
nothing. `TACInstanceCache.get_tac` does.
"""


_ACCOUNT_SID_PATTERN = re.compile(r"AC[0-9a-fA-F]{32}")
_VOICE_PATH_FIELDS = ("voice_websocket_path", "voice_action_path", "voice_call_event_path")
_UNAVAILABLE_BODY = {"error": "Service unavailable"}
_INTERNAL_ERROR_BODY = {"error": "Internal server error"}
_REFUSAL_BODIES = {403: _FORBIDDEN_BODY, 500: _INTERNAL_ERROR_BODY, 503: _UNAVAILABLE_BODY}
_UNAVAILABLE = "unavailable"
_WRONG_ACCOUNT = "wrong-account"


def _reject_json_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def _load_json(raw: bytes | str) -> Any:
    """Parse a webhook body as the TypeScript SDK does: NaN and Infinity are
    invalid JSON, and a leading byte-order mark is skipped."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return json.loads(text.removeprefix("\ufeff"), parse_constant=_reject_json_constant)


async def _cintel_response(tac: TAC, request: Request) -> Response:
    """Answer a Conversation Intelligence webhook for `tac`, in either server mode."""
    if tac.ci_processor is None:
        return JSONResponse(
            content={
                "error": "Conversation Intelligence is not enabled",
                "message": (
                    "Set CONVERSATION_INTELLIGENCE_CONFIGURATION_ID and "
                    "conversation_configuration_id to enable CI processing"
                ),
            },
            status_code=400,
        )
    try:
        result = await tac.process_cintel_event(_load_json(await request.body()))
    except Exception as e:
        logger.error("CI webhook error", **error_log_fields(e))
        return JSONResponse(content=_INTERNAL_ERROR_BODY, status_code=500)
    return JSONResponse(content=result.model_dump())


def _voice_channel_of(tac: TAC) -> VoiceChannel | None:
    from tac.channels.voice import VoiceChannel

    channel = tac.get_channel("VOICE")
    return channel if isinstance(channel, VoiceChannel) else None


async def _accept_checked(websocket: WebSocket) -> bool:
    """Accept a socket that passed every check; False if the caller hung up first."""
    try:
        await websocket.accept()
    except (RuntimeError, WebSocketDisconnect, OSError):
        return False
    return True


class FastAPIWebSocketAdapter:
    """Adapts a FastAPI WebSocket to satisfy WebSocketProtocol.

    Converts FastAPI's WebSocketDisconnect into WebSocketDisconnectError
    so that VoiceChannel's framework-agnostic exception handling works.
    """

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket

    async def accept(self) -> None:
        # The server accepts a socket itself once it has checked it.
        if self._ws.application_state == WebSocketState.CONNECTING:
            await self._ws.accept()

    async def receive_json(self) -> Any:
        try:
            return await self._ws.receive_json()
        except WebSocketDisconnect:
            raise WebSocketDisconnectError("WebSocket disconnected") from None

    async def send_text(self, data: str) -> None:
        try:
            await self._ws.send_text(data)
        except WebSocketDisconnect:
            raise WebSocketDisconnectError("WebSocket disconnected") from None

    async def close(self) -> None:
        await self._ws.close()


class TACFastAPIServer:
    """Batteries-included FastAPI server for TAC channels.

    Creates (or adopts) a FastAPI app and registers routes for voice, messaging,
    and CI webhooks, then starts uvicorn when start() is called.

    Customization:
        - Pass your own FastAPI instance via ``app=...`` to control
          construction-time settings (title, version, lifespan, docs_url, ...).
          TAC routes are registered onto it immediately in ``__init__``.
        - Or mutate ``server.app`` after construction: add middleware,
          exception handlers, routers, or custom routes — before calling
          ``start()``.

    Example:
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware

        app = FastAPI(title="My Service", version="1.2.0")
        app.add_middleware(CORSMiddleware, allow_origins=["*"])

        server = TACFastAPIServer(tac=tac, voice_channel=vc, app=app)

        @server.app.get("/health")
        async def health() -> dict:
            return {"status": "ok"}

        server.start()
    """

    def __init__(
        self,
        tac: TAC | None = None,
        voice_channel: VoiceChannel | None = None,
        messaging_channels: list[MessagingChannel] | None = None,
        config: TACServerConfig | None = None,
        app: FastAPI | None = None,
        *,
        get_tac: GetTAC | None = None,
        voice_websocket_path: str | None = None,
        voice_action_path: str | None = None,
        voice_call_event_path: str | None = None,
    ) -> None:
        """Create the server for one TAC, or for many with `get_tac`.

        Args:
            tac: The TAC to serve (single-tenant mode).
            voice_channel: Voice channel to serve (single-tenant mode).
            messaging_channels: Messaging channels to serve (single-tenant mode).
            config: Server config; read from the environment when omitted.
            app: FastAPI app to register routes on; a new one when omitted.
            get_tac: Multi-tenant mode, in place of `tac`: returns the TAC for an
                Account SID, or `None` for an account that is not a tenant. Sync or
                async. It is passed `verify(auth_token)`, which checks the request's
                signature; call it before building a TAC. Each TAC must have its
                channels registered (`TAC.register_channel`).
                `create_tac_instance_cache` builds one that does both, and tags
                each TAC's callback URLs with `accountSid` from the start. The
                server tags a TAC from your own `get_tac` from its first request,
                so URLs it builds before that, such as a cold outbound call, carry
                no `accountSid`. It also tags its log records with `account_sid`
                from its first request on.
            voice_websocket_path: Multi-tenant voice WebSocket path, shared by every
                tenant. Read like `TACConfig`'s voice paths: trimmed, and empty or
                `None` means `TACConfig`'s default.
            voice_action_path: Multi-tenant ConversationRelay action path.
            voice_call_event_path: Multi-tenant base path for call events.

        Raises:
            ValueError: Neither or both of `tac` and `get_tac` given, channels or
                voice paths passed in the wrong mode, a channel built for another
                TAC, or an invalid voice path.
            TypeError: `get_tac` is not callable.
        """
        if (tac is None) == (get_tac is None):
            raise ValueError("TACFastAPIServer takes exactly one of tac and get_tac.")

        self.tac = tac
        self.config = config or TACServerConfig.from_env()
        self.get_tac = get_tac
        self._background_tasks: set[asyncio.Task[None]] = set()

        voice_paths = {
            "voice_websocket_path": voice_websocket_path,
            "voice_action_path": voice_action_path,
            "voice_call_event_path": voice_call_event_path,
        }

        if get_tac is not None:
            if not callable(get_tac):
                raise TypeError("get_tac must be callable.")
            # Before any TAC is built, so early rejections are formatted and masked.
            _configure_tac_logger_once()
            if voice_channel is not None or messaging_channels is not None:
                raise ValueError(
                    "voice_channel and messaging_channels are not taken with get_tac: "
                    "register channels on each tenant's TAC with TAC.register_channel()."
                )
            self.voice_channel: VoiceChannel | None = None
            self.messaging_channels: list[MessagingChannel] = []
            self.webhook_channels: list[BaseChannel] = []
            self.voice_paths: dict[str, str] = {}
            for field, value in voice_paths.items():
                path = trim_voice_path(value)
                if path is None:
                    path = TACConfig.model_fields[field].default
                if not isinstance(path, str) or not path.startswith("/"):
                    raise ValueError(f"{field} must start with '/', got {value!r}.")
                self.voice_paths[field] = path
            self._validate_call_event_paths(
                self.voice_paths["voice_call_event_path"], self.voice_paths["voice_action_path"]
            )
            self.app: FastAPI = app if app is not None else FastAPI(title="TAC Server")
            self._register_multi_tenant_routes(self.app)
            return

        assert tac is not None
        if any(value is not None for value in voice_paths.values()):
            raise ValueError(
                "voice_websocket_path, voice_action_path and voice_call_event_path are "
                "multi-tenant options: in single-tenant mode, set them on TACConfig."
            )
        self.voice_channel = voice_channel
        self.messaging_channels = messaging_channels or []

        if any(channel is None for channel in self.messaging_channels):
            raise TypeError(
                "messaging_channels must not contain None — filter out any "
                "unbuilt/unconfigured channels before passing the list in."
            )

        if self.voice_channel is not None:
            self._validate_voice_url_config(tac)

        # Gather all channels that need webhook processing
        self.webhook_channels = []
        if self.voice_channel:
            self.webhook_channels.append(self.voice_channel)
        self.webhook_channels.extend(self.messaging_channels)
        if any(channel.tac is not tac for channel in self.webhook_channels):
            raise ValueError("Channel was built for another TAC instance")

        self.app = app if app is not None else FastAPI(title="TAC Server")
        self._register_routes(self.app, tac)

    def _validate_voice_url_config(self, tac: TAC) -> None:
        """Fail fast at server construction on voice URL misconfiguration.

        Without these checks, the misconfiguration would only surface on the
        first inbound call as a 500 — an easy thing to miss in CI or smoke
        tests that don't hit voice. Failing here means the server doesn't
        start at all if the voice channel isn't wired up.

        Custom adapters (Flask/Django/etc.) constructing ``VoiceChannel``
        directly still get the runtime ``ValueError`` on first request — we
        can't know what URL plumbing they're doing outside this server.
        """
        if not tac.config.voice_callback_domain:
            raise ValueError(
                "Voice channel is configured but TACConfig.voice_public_domain is "
                "not set. Set it directly or via the TWILIO_VOICE_PUBLIC_DOMAIN env var. "
                "(TACConfig.instance_public_domain also satisfies this, if each replica "
                "is directly addressable.)"
            )
        if not tac.config.voice_call_event_path.startswith("/"):
            raise ValueError(
                "voice_call_event_path must start with '/', "
                f"got {tac.config.voice_call_event_path!r}."
            )
        self._validate_call_event_paths(
            tac.config.voice_call_event_path, tac.config.voice_action_path
        )

    def _validate_call_event_paths(self, call_event_path: str, action_path: str) -> None:
        """Check the call-event sub-paths against the other TAC routes.

        Every other TAC path registers as configured, so a bad value is visible.
        This one expands into three sub-paths, which can collide with another
        route while the base looks unrelated (base ``/hooks`` vs
        ``twiml_path="/hooks/status"``).
        """
        others = {
            self.config.twiml_path.rstrip("/"): "TACServerConfig.twiml_path",
            action_path.rstrip("/"): "voice_action_path",
            self.config.conversation_webhook_path.rstrip(
                "/"
            ): "TACServerConfig.conversation_webhook_path",
        }
        if self.config.cintel_webhook_path is not None:
            others[self.config.cintel_webhook_path.rstrip("/")] = (
                "TACServerConfig.cintel_webhook_path"
            )

        for kind in CALL_EVENT_KINDS:
            path = f"{call_event_path.rstrip('/')}/{kind}"
            clash = others.get(path.rstrip("/"))
            if clash is not None:
                raise ValueError(
                    f"voice_call_event_path expands to {path!r}, which collides with "
                    f"{clash}. Both would register as POST routes and requests would "
                    "reach the wrong handler."
                )

    def _register_routes(self, app: FastAPI, tac: TAC) -> None:
        """Register TAC routes (conversation webhook, voice, CI) onto the given FastAPI app."""
        config = self.config
        http_sig = build_http_signature_dependency(tac.config.auth_token)
        check_signature = build_websocket_signature_dependency(tac.config.auth_token)
        app.add_exception_handler(_WebSocketRefused, _on_websocket_refused)

        async def ws_sig(websocket: WebSocket) -> None:
            try:
                await check_signature(websocket)
            except _WebSocketRefused:
                raise
            except Exception as e:
                logger.error("WebSocket connection failed", **error_log_fields(e))
                raise _WebSocketRefused(500, _INTERNAL_ERROR_BODY) from e

        @app.websocket(tac.config.voice_websocket_path)
        async def websocket_endpoint(websocket: WebSocket, _: None = Depends(ws_sig)) -> None:
            """Handle voice WebSocket connections."""
            vc = self.voice_channel
            if vc is None:
                logger.error("WebSocket connection rejected: no voice channel")
                await _refuse_websocket(websocket, 503, _UNAVAILABLE_BODY)
                return
            if await _accept_checked(websocket):
                await vc.handle_websocket(FastAPIWebSocketAdapter(websocket))

        if self.webhook_channels:
            channels = self.webhook_channels

            async def _process_webhook_with_error_handling(
                channel: BaseChannel, webhook_data: dict[str, Any], idempotency_token: str | None
            ) -> None:
                """Wrapper to handle exceptions in background webhook processing tasks."""
                try:
                    await channel.process_webhook(webhook_data, idempotency_token)
                except Exception as e:
                    logger.error(
                        "Webhook processing error",
                        channel=channel.get_channel_name().lower(),
                        **error_log_fields(e),
                    )

            @app.post(config.conversation_webhook_path, dependencies=[Depends(http_sig)])
            async def conversation_webhook(request: Request) -> JSONResponse:
                """Handle incoming conversation webhooks from Twilio (all channels)."""
                try:
                    webhook_data = _load_json(await request.body())
                    if not isinstance(webhook_data, dict):
                        logger.error(
                            "Conversation webhook payload must be a JSON object",
                            payload_type=type(webhook_data).__name__,
                        )
                        return JSONResponse(
                            content={
                                "status": "error",
                                "message": "Webhook payload must be a JSON object",
                            },
                            status_code=400,
                        )
                    idempotency_token = request.headers.get("i-twilio-idempotency-token")
                    for channel in channels:
                        asyncio.create_task(
                            _process_webhook_with_error_handling(
                                channel, webhook_data, idempotency_token
                            )
                        )
                    return JSONResponse(content={"status": "ok"}, status_code=200)
                except Exception as e:
                    logger.error("Conversation webhook error", **error_log_fields(e))
                    return JSONResponse(
                        content={"status": "error", "message": "Failed to process webhook"},
                        status_code=400,
                    )
        else:
            logger.warning("No channels configured — conversation webhook route disabled")

        if self.voice_channel is not None:
            vc = self.voice_channel

            @app.post(config.twiml_path, dependencies=[Depends(http_sig)])
            async def post_twiml(request: Request) -> Response:
                """Generate TwiML for incoming voice calls."""
                form = await request.form()
                form_dict = {k: v for k, v in form.items() if isinstance(v, str)}
                twiml_request = TwiMLRequest.from_form(form_dict)

                twiml = await vc.handle_incoming_call(twiml_request=twiml_request)
                return Response(content=twiml, media_type="application/xml")

            @app.post(
                tac.config.voice_action_path,
                dependencies=[Depends(http_sig)],
            )
            async def conversation_relay_callback(request: Request) -> Response:
                """Handle ConversationRelay action callback (call ended)."""
                try:
                    form_data = await request.form()
                    payload_dict = {k: v for k, v in form_data.items() if isinstance(v, str)}
                    await vc.handle_twilio_provider_callback(payload_dict)
                except Exception as e:
                    logger.error("ConversationRelay callback error", **error_log_fields(e))
                    return Response(content="", media_type="text/plain", status_code=400)
                return Response(content="", media_type="text/plain", status_code=200)

            # One route per Twilio call callback — the route is the
            # discriminator, so each handler parses its own typed event with no
            # payload sniffing.
            async def handle_call_event(
                request: Request,
                kind: str,
                handler: Callable[[dict[str, str]], Awaitable[None]],
            ) -> Response:
                """Parse a Twilio call webhook form and dispatch it to ``handler``."""
                try:
                    form_data = await request.form()
                    payload_dict = {k: v for k, v in form_data.items() if isinstance(v, str)}
                    await handler(payload_dict)
                except Exception as e:
                    logger.error(f"Call {kind} callback error", **error_log_fields(e))
                    return Response(content="", media_type="text/plain", status_code=400)
                return Response(content="", media_type="text/plain", status_code=200)

            @app.post(
                tac.config.call_event_path("status"),
                dependencies=[Depends(http_sig)],
            )
            async def call_status_callback(request: Request) -> Response:
                """Handle a Twilio call status callback (progress and disposition)."""
                return await handle_call_event(request, "status", vc.handle_call_status_event)

            @app.post(
                tac.config.call_event_path("amd"),
                dependencies=[Depends(http_sig)],
            )
            async def call_amd_callback(request: Request) -> Response:
                """Handle a Twilio async AMD status callback (answering machine detection)."""
                return await handle_call_event(request, "amd", vc.handle_amd_event)

            @app.post(
                tac.config.call_event_path("recording"),
                dependencies=[Depends(http_sig)],
            )
            async def call_recording_callback(request: Request) -> Response:
                """Handle a Twilio recording status callback."""
                return await handle_call_event(request, "recording", vc.handle_recording_event)

        if config.cintel_webhook_path is not None:

            @app.post(config.cintel_webhook_path, dependencies=[Depends(http_sig)])
            async def cintel_webhook(request: Request) -> Response:
                """Handle Conversation Intelligence webhook events."""
                return await _cintel_response(tac, request)

    # ------------------------------------------------------------------ multi-tenant

    async def _look_up_tenant(self, account_sid: str, verify: SignatureCheck) -> TAC | None | str:
        """The tenant's TAC, `None` for an unknown account or a signature `verify`
        rejected, or `_UNAVAILABLE` / `_WRONG_ACCOUNT` (logged here) when `get_tac`
        raised or returned another account's TAC."""
        assert self.get_tac is not None
        try:
            result = self.get_tac(account_sid, verify)
            tac = await result if inspect.isawaitable(result) else result
        except _TACBuildBackoffError as e:
            logger.warning("TAC build backing off", account_sid=account_sid, error=str(e))
            return _UNAVAILABLE
        except Exception as e:
            logger.error("TAC lookup failed", account_sid=account_sid, **error_log_fields(e))
            return _UNAVAILABLE
        if tac is not None and tac.config.account_sid != account_sid:
            logger.error(
                "TAC lookup returned another account's TAC",
                account_sid=account_sid,
                returned_account_sid=tac.config.account_sid,
            )
            return _WRONG_ACCOUNT
        return tac

    def _mismatched_voice_path(self, tac: TAC) -> str | None:
        """The tenant's voice path that differs from this server's, if any.

        Routes are registered at the server's paths, so a tenant minting URLs on
        other paths would send Twilio to a 404.
        """
        if tac.get_channel("VOICE") is None:
            return None
        for field in _VOICE_PATH_FIELDS:
            if getattr(tac.config, field) != self.voice_paths[field]:
                return field
        return None

    async def _read_body(self, request: Request) -> str | FormData | Response:
        """The request body: the raw text of a JSON object, or the form.

        Only form and JSON bodies are accepted, and both are checked before any
        tenant lookup, so junk never reaches `get_tac`.
        """
        content_type = request.headers.get("content-type")
        media_type = content_type.split(";")[0].strip().lower() if content_type else None
        raw = await request.body()
        if media_type == "application/x-www-form-urlencoded" or (media_type is None and not raw):
            return await request.form()
        if media_type != "application/json":
            logger.warning("Unsupported Content-Type", path=request.url.path)
            return JSONResponse(content={"error": "Unsupported Content-Type"}, status_code=415)
        try:
            text = raw.decode("utf-8")
            payload = _load_json(text)
        except ValueError:
            logger.warning("Invalid JSON body", path=request.url.path)
            return JSONResponse(content={"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(payload, dict):
            logger.warning("Webhook payload must be a JSON object", path=request.url.path)
            return JSONResponse(
                content={"error": "Webhook payload must be a JSON object"}, status_code=400
            )
        return text

    async def _authorize(self, request: Request) -> tuple[TAC, str] | Response:
        """Find the request's tenant and check the signature with its auth token."""
        body = await self._read_body(request)
        if isinstance(body, Response):
            return body

        def reject(status_code: int, reason: str) -> Response:
            logger.warning(reason, path=request.url.path)
            content = _FORBIDDEN_BODY if status_code == 403 else {"error": reason}
            return JSONResponse(content=content, status_code=status_code)

        signed: str | FormData
        body_sids: Sequence[object]
        if isinstance(body, str):
            signed = body
            payload = _load_json(body)
            data = payload.get("data")
            candidates = [
                data.get("accountId") if isinstance(data, dict) else None,
                payload.get("accountId"),
            ]
            body_sids = [c for c in candidates if isinstance(c, str)][:1]
        else:
            signed = body
            body_sids = body.getlist("AccountSid")

        query_sids = request.query_params.getlist("accountSid")
        if len(query_sids) > 1 or len(body_sids) > 1:
            return reject(400, "Missing or invalid Account SID")
        query_sid = query_sids[0] if query_sids else None
        body_sid = body_sids[0] if body_sids and isinstance(body_sids[0], str) else None
        if query_sid is not None and body_sid is not None and query_sid != body_sid:
            return reject(403, "Account SID in query and body differ")
        account_sid = query_sid if query_sid is not None else body_sid
        if account_sid is None or not _ACCOUNT_SID_PATTERN.fullmatch(account_sid):
            return reject(400, "Missing or invalid Account SID")
        if not isinstance(body, str) and form_repeats_key(body):
            return reject(403, "Repeated form parameter")

        checked: dict[str, bool] = {}

        def verify(auth_token: str) -> bool:
            if auth_token not in checked:
                checked[auth_token] = validate_twilio_webhook(request, auth_token, signed)
            return checked[auth_token]

        tac = await self._look_up_tenant(account_sid, verify)
        if tac == _UNAVAILABLE:
            return JSONResponse(content=_UNAVAILABLE_BODY, status_code=503)
        if tac == _WRONG_ACCOUNT:
            return JSONResponse(content=_INTERNAL_ERROR_BODY, status_code=500)
        signature_ok = tac is not None and verify(cast(TAC, tac).config.auth_token)
        if tac is None and False not in checked.values():
            logger.warning("Unknown account", account_sid=account_sid)
            return JSONResponse(content=_FORBIDDEN_BODY, status_code=403)
        if not signature_ok:
            logger.warning(
                "Invalid Twilio webhook signature",
                path=request.url.path,
                account_sid=account_sid,
                has_signature=bool(request.headers.get("x-twilio-signature")),
            )
            return JSONResponse(content=_FORBIDDEN_BODY, status_code=403)
        assert isinstance(tac, TAC)
        mismatch = self._mismatched_voice_path(tac)
        if mismatch is not None:
            logger.error(
                "Tenant TAC's voice path differs from the server's",
                account_sid=account_sid,
                field=mismatch,
            )
            return JSONResponse(content=_INTERNAL_ERROR_BODY, status_code=500)
        tac._enable_account_sid_in_callback_urls()
        tac._tag_logs_with_account_sid()
        return tac, account_sid

    async def _authorize_websocket(
        self, websocket: WebSocket
    ) -> tuple[TAC, VoiceChannel, str] | None:
        """Find a voice WebSocket's tenant and check its signature before the
        upgrade. If a check fails, refuse the handshake and return `None`."""
        outcome: tuple[TAC, VoiceChannel, str] | int
        account_sids = websocket.query_params.getlist("accountSid")
        account_sid = account_sids[0] if len(account_sids) == 1 else None
        signature = websocket.headers.get("x-twilio-signature")
        if not _websocket_host(websocket):
            logger.warning("WebSocket connection rejected: missing host header")
            outcome = 403
        elif account_sid is None or not _ACCOUNT_SID_PATTERN.fullmatch(account_sid):
            logger.warning("WebSocket connection rejected: missing or invalid accountSid")
            outcome = 403
        elif query_repeats_key(websocket.url.query):
            logger.warning(
                "WebSocket connection rejected: repeated query parameter", account_sid=account_sid
            )
            outcome = 403
        elif not signature:
            logger.warning(
                "WebSocket connection rejected: missing signature", account_sid=account_sid
            )
            outcome = 403
        else:
            try:
                outcome = await self._websocket_tenant(websocket, account_sid, signature)
            except Exception as e:
                logger.error(
                    "WebSocket connection failed", account_sid=account_sid, **error_log_fields(e)
                )
                outcome = 500
        if isinstance(outcome, int):
            await _refuse_websocket(websocket, outcome, _REFUSAL_BODIES[outcome])
            return None
        return outcome

    async def _websocket_tenant(
        self, websocket: WebSocket, account_sid: str, signature: str
    ) -> tuple[TAC, VoiceChannel, str] | int:
        """The tenant TAC and voice channel a WebSocket is for, or the HTTP
        status to refuse it with."""
        url, params = _build_websocket_url_and_params(websocket)
        full_url = _raw_websocket_url(websocket)
        checked: dict[str, bool] = {}

        def verify(auth_token: str) -> bool:
            if auth_token not in checked:
                validator = RequestValidator(auth_token)
                # Twilio may sign the URL with its query folded into params,
                # or the full URL with no params; accept either.
                checked[auth_token] = signature_matches(
                    validator, url, params, signature
                ) or signature_matches(validator, full_url, {}, signature)
            return checked[auth_token]

        tac = await self._look_up_tenant(account_sid, verify)
        if tac == _UNAVAILABLE or tac == _WRONG_ACCOUNT:
            return 503
        if tac is None and False not in checked.values():
            logger.warning(
                "WebSocket connection rejected: unknown account", account_sid=account_sid
            )
            return 403
        if tac is None or not verify(cast(TAC, tac).config.auth_token):
            logger.warning(
                "WebSocket connection rejected: invalid Twilio signature",
                account_sid=account_sid,
                has_signature=True,
            )
            return 403
        assert isinstance(tac, TAC)

        vc = _voice_channel_of(tac)
        mismatch = self._mismatched_voice_path(tac)
        if vc is None or mismatch is not None:
            fields: dict[str, Any] = {"account_sid": account_sid}
            if mismatch:
                fields["field"] = mismatch
            logger.error(
                "WebSocket for a tenant whose voice channel is missing or misconfigured", **fields
            )
            return 503
        tac._enable_account_sid_in_callback_urls()
        tac._tag_logs_with_account_sid()
        return tac, vc, account_sid

    async def _serve(
        self, request: Request, handler: Callable[[TAC], Awaitable[Response]]
    ) -> Response:
        """Authorize the request, then run `handler` with its tenant marked busy."""
        authorized = await self._authorize(request)
        if isinstance(authorized, Response):
            return authorized
        tac, account_sid = authorized
        release = tac.track_activity()
        try:
            with log_context(account_sid=account_sid):
                return await handler(tac)
        finally:
            release()

    def _process_in_background(
        self, tac: TAC, channel: BaseChannel, data: dict[str, Any], token: str | None
    ) -> None:
        """Hand a webhook to a channel without blocking the ack, keeping the tenant
        busy until the channel finishes."""
        release = tac.track_activity()

        async def run() -> None:
            try:
                await channel.process_webhook(data, token)
            except Exception as e:
                logger.error(
                    "Webhook processing error",
                    channel=channel.get_channel_name().lower(),
                    **error_log_fields(e),
                )
            finally:
                release()

        task = asyncio.create_task(run())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _register_multi_tenant_routes(self, app: FastAPI) -> None:
        """Register the TAC routes for `get_tac` mode: every route, for every tenant."""
        config = self.config
        paths = self.voice_paths

        voice_of = _voice_channel_of

        def no_voice() -> Response:
            return JSONResponse(content={"error": "Voice channel not available"}, status_code=500)

        async def form_dict(request: Request) -> dict[str, str]:
            form = await request.form()
            return {k: v for k, v in form.items() if isinstance(v, str)}

        @app.post(config.conversation_webhook_path)
        async def conversation_webhook(request: Request) -> Response:
            """Handle a Conversation Orchestrator webhook for the tenant it names."""

            async def handle(tac: TAC) -> Response:
                webhook_data = _load_json(await request.body())
                token = request.headers.get("i-twilio-idempotency-token")
                for channel in tac.channels:
                    self._process_in_background(tac, channel, webhook_data, token)
                return JSONResponse(content={"status": "ok"}, status_code=200)

            return await self._serve(request, handle)

        @app.post(config.twiml_path)
        async def post_twiml(request: Request) -> Response:
            """Generate TwiML for a tenant's incoming voice call."""

            async def handle(tac: TAC) -> Response:
                vc = voice_of(tac)
                if vc is None:
                    return no_voice()
                try:
                    twiml_request = TwiMLRequest.from_form(await form_dict(request))
                    twiml = await vc.handle_incoming_call(twiml_request=twiml_request)
                except Exception as e:
                    logger.error("TwiML generation error", **error_log_fields(e))
                    return JSONResponse(content=_INTERNAL_ERROR_BODY, status_code=500)
                return Response(content=twiml, media_type="application/xml")

            return await self._serve(request, handle)

        def form_route(
            path: str,
            error_message: str,
            pick: Callable[[VoiceChannel], Callable[[dict[str, str]], Awaitable[None]]],
        ) -> None:
            async def route(request: Request) -> Response:
                async def handle(tac: TAC) -> Response:
                    vc = voice_of(tac)
                    if vc is None:
                        return no_voice()
                    try:
                        await pick(vc)(await form_dict(request))
                    except Exception as e:
                        logger.error(error_message, **error_log_fields(e))
                        return JSONResponse(content=_INTERNAL_ERROR_BODY, status_code=500)
                    return Response(content="", media_type="text/plain", status_code=200)

                return await self._serve(request, handle)

            app.add_api_route(path, route, methods=["POST"])

        form_route(
            paths["voice_action_path"],
            "ConversationRelay callback error",
            lambda vc: vc.handle_twilio_provider_callback,
        )
        base = paths["voice_call_event_path"].rstrip("/")
        form_route(
            f"{base}/status", "Call status callback error", lambda vc: vc.handle_call_status_event
        )
        form_route(f"{base}/amd", "Call amd callback error", lambda vc: vc.handle_amd_event)
        form_route(
            f"{base}/recording",
            "Call recording callback error",
            lambda vc: vc.handle_recording_event,
        )

        @app.websocket(paths["voice_websocket_path"])
        async def websocket_endpoint(websocket: WebSocket) -> None:
            """Hand a voice WebSocket to the voice channel of the tenant it names."""
            authorized = await self._authorize_websocket(websocket)
            if authorized is None:
                return
            tac, vc, account_sid = authorized
            # Busy before the accept await, so the cache can't evict the TAC meanwhile.
            release = tac.track_activity()
            try:
                if not await _accept_checked(websocket):
                    return
                with log_context(account_sid=account_sid):
                    await vc.handle_websocket(FastAPIWebSocketAdapter(websocket))
            finally:
                release()

        if config.cintel_webhook_path is not None:

            @app.post(config.cintel_webhook_path)
            async def cintel_webhook(request: Request) -> Response:
                """Handle a Conversation Intelligence event for the tenant it names."""

                return await self._serve(request, lambda tac: _cintel_response(tac, request))

    def start(self) -> None:
        """Start uvicorn serving ``self.app``."""
        logger.info(f"Starting TAC FastAPI Server on {self.config.host}:{self.config.port}")
        uvicorn.run(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level="info",
            access_log=False,  # Disable verbose HTTP request logs
        )
