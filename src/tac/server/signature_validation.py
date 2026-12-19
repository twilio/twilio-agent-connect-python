"""Webhook signature validation for Twilio webhooks.

This module provides utilities for validating Twilio webhook signatures
in FastAPI applications. It handles proxy headers (X-Forwarded-Proto,
X-Forwarded-Host) for environments like ngrok.

Requires: pip install "twilio-agent-connect[server]"
"""

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlsplit

from fastapi import HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.exceptions import WebSocketException
from twilio.request_validator import RequestValidator

logger = logging.getLogger(__name__)

_FORBIDDEN_BODY = {"error": "Invalid webhook signature"}


async def _refuse_websocket(websocket: WebSocket, status_code: int, body: dict[str, Any]) -> None:
    """Refuse a WebSocket handshake with an HTTP response, before it is accepted.

    An ASGI server without the denial-response extension can only close the
    handshake, which it answers with 403 and no body.
    """
    if "websocket.http.response" in websocket.scope.get("extensions", {}):
        await websocket.send_denial_response(JSONResponse(content=body, status_code=status_code))
    else:
        await websocket.close(code=1008)


class _WebSocketRefused(WebSocketException):
    """Raised by a WebSocket dependency to refuse the handshake with `status_code`
    and `body`. `TACFastAPIServer` registers `_on_websocket_refused` for it; on an
    app without that handler, Starlette closes the handshake (403, no body)."""

    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        super().__init__(code=1008)
        self.status_code = status_code
        self.body = body


async def _on_websocket_refused(websocket: WebSocket, exc: Exception) -> None:
    assert isinstance(exc, _WebSocketRefused)
    await _refuse_websocket(websocket, exc.status_code, exc.body)


def validate_twilio_webhook(
    request: Request,
    auth_token: str,
    body: str | Mapping[str, Any],
) -> bool:
    """Validate a Twilio webhook signature.

    Verifies the X-Twilio-Signature header matches the expected signature for the
    request URL and body. Handles proxy headers (X-Forwarded-Proto, X-Forwarded-Host)
    for environments like ngrok.

    Args:
        request: FastAPI Request object containing headers and URL info.
        auth_token: Twilio Auth Token used for signature validation.
        body: Request body - pass str for JSON bodies (SMS webhooks from Conversation Orchestrator,
              where Twilio signs a ``bodySHA256`` query param and the raw body is hashed and
              compared), or pass a mapping for form-encoded bodies (Voice webhooks, where params
              are folded into the signature). Accepts dict, FormData, or any Mapping[str, str].
              A FormData that repeats a parameter name is rejected.

    Returns:
        True if signature is valid, False otherwise.
    """
    signature = request.headers.get("X-Twilio-Signature")
    if not signature:
        return False

    url = _build_url(request)

    # For JSON bodies (string), the raw body is passed so RequestValidator can verify
    # it against the bodySHA256 query param Twilio signs. For form-encoded bodies
    # (mapping), params are folded directly into the signature.
    if isinstance(body, Mapping):
        if form_repeats_key(body):
            return False
        params: str | dict[str, Any] = dict(body)
    else:
        # A genuine Twilio JSON webhook always carries a bodySHA256 query param; without
        # it RequestValidator can't hash the body, so fail closed rather than skip the
        # body check. (RequestValidator also raises TypeError on a str body in this case.)
        if "bodySHA256" not in parse_qs(urlsplit(url).query):
            return False
        params = body

    return signature_matches(RequestValidator(auth_token), url, params, signature)


def form_repeats_key(form: Mapping[str, Any]) -> bool:
    """Whether a parsed form names any parameter more than once.

    A repeated name has several values, and the signature check and the code
    that reads the form can each pick a different one, so such a request is
    refused rather than validated. Twilio does not repeat parameters in the
    webhooks TAC receives. Only multi-value mappings (FormData) can repeat.
    """
    multi_items = getattr(form, "multi_items", None)
    return callable(multi_items) and len(multi_items()) != len(form)


def query_repeats_key(query: str) -> bool:
    """Whether a query string names any parameter more than once; see `form_repeats_key`."""
    names = [name for name, _ in parse_qsl(query, keep_blank_values=True)]
    return len(names) != len(set(names))


def signature_matches(
    validator: RequestValidator,
    url: str,
    params: str | Mapping[str, Any],
    signature: str,
) -> bool:
    """Whether ``signature`` is valid for ``url`` and ``params``.

    The URL's host comes from request headers, and RequestValidator raises
    ValueError on one it can't parse (an out-of-range port, say); that is a
    bad signature, not a server error.
    """
    try:
        result: bool = validator.validate(url, params, signature)
    except ValueError:
        return False
    return result


def build_http_signature_dependency(
    auth_token: str,
) -> Callable[..., Awaitable[None]]:
    """Build a FastAPI dependency that validates Twilio webhook signatures on HTTP POST routes.

    Usage:
        sig_dep = build_http_signature_dependency(auth_token)

        @app.post("/webhook", dependencies=[Depends(sig_dep)])
        async def webhook(request: Request) -> JSONResponse:
            ...
    """

    async def _validate_http_signature(request: Request) -> None:
        content_type = request.headers.get("content-type", "")
        if "application/x-www-form-urlencoded" in content_type:
            body: str | Mapping[str, Any] = await request.form()
        else:
            raw = await request.body()
            try:
                body = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise HTTPException(status_code=403, detail="Invalid Twilio signature") from None

        if not validate_twilio_webhook(request, auth_token, body):
            raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    return _validate_http_signature


def build_websocket_signature_dependency(
    auth_token: str,
) -> Callable[..., Awaitable[None]]:
    """Build a FastAPI dependency that validates Twilio signatures on WebSocket upgrade requests.

    Refuses the handshake with HTTP 403 before the WebSocket is accepted when
    the signature is missing or invalid.

    Usage:
        ws_dep = build_websocket_signature_dependency(auth_token)

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket, _: None = Depends(ws_dep)) -> None:
            ...
    """

    async def _validate_ws_signature(websocket: WebSocket) -> None:
        if not _websocket_host(websocket):
            logger.warning("WebSocket connection rejected: missing host header")
            raise _WebSocketRefused(403, _FORBIDDEN_BODY)

        signature = websocket.headers.get("x-twilio-signature")
        if not signature:
            logger.warning(
                "WebSocket missing x-twilio-signature header. Available headers: %s",
                list(websocket.headers.keys()),
            )
            raise _WebSocketRefused(403, _FORBIDDEN_BODY)

        if query_repeats_key(websocket.url.query):
            logger.warning("WebSocket connection rejected: repeated query parameter")
            raise _WebSocketRefused(403, _FORBIDDEN_BODY)

        url, params = _build_websocket_url_and_params(websocket)
        if not signature_matches(RequestValidator(auth_token), url, params, signature):
            logger.warning(
                "WebSocket signature validation failed. URL used: %s",
                url,
            )
            raise _WebSocketRefused(403, _FORBIDDEN_BODY)

    return _validate_ws_signature


def _build_url(request: Request) -> str:
    """Build the full URL from request, handling proxy headers.

    When behind a proxy (like ngrok), the request URL may have incorrect scheme
    or host. This function checks X-Forwarded-Proto and X-Forwarded-Host headers
    to reconstruct the original URL that Twilio signed.

    Handles comma-separated values in X-Forwarded-* headers when requests
    traverse multiple proxies (e.g., CloudFlare -> ALB -> k8s ingress).
    """
    proto_header = request.headers.get("X-Forwarded-Proto") or request.url.scheme
    proto = proto_header.split(",")[0].strip()

    host_header = (
        request.headers.get("X-Forwarded-Host") or request.headers.get("Host") or request.url.netloc
    )
    host = host_header.split(",")[0].strip()

    path = request.url.path
    query = request.url.query

    url = f"{proto}://{host}{path}"
    if query:
        url = f"{url}?{query}"

    return url


def _build_websocket_url_and_params(websocket: WebSocket) -> tuple[str, dict[str, str]]:
    """Build the validation URL and params from a WebSocket request.

    Twilio signs the wss:// URL it connects to. Query parameters are passed
    separately in the params dict for signature computation (not appended to the URL).
    When behind a proxy (like ngrok), X-Forwarded-Proto reports 'https' but Twilio
    signed 'wss://', so we convert https->wss and http->ws.
    """
    url = f"{_websocket_origin(websocket)}{websocket.url.path}"

    # Query params are included as params dict, not in the URL
    params: dict[str, str] = {}
    query = websocket.url.query
    if query:
        parsed = parse_qs(query)
        params = {k: v[0] for k, v in parsed.items()}

    return url, params


def _websocket_origin(websocket: WebSocket) -> str:
    """The scheme and host Twilio connected to, from proxy headers when present."""
    proto_header = websocket.headers.get("X-Forwarded-Proto")
    if proto_header:
        proto = _http_scheme_to_ws(proto_header.split(",")[0].strip())
    else:
        proto = websocket.url.scheme

    return f"{proto}://{_websocket_host(websocket) or websocket.url.netloc}"


def _websocket_host(websocket: WebSocket) -> str:
    """The host Twilio connected to, from X-Forwarded-Host or Host; empty if neither is set."""
    header = websocket.headers.get("X-Forwarded-Host") or websocket.headers.get("Host") or ""
    return header.split(",")[0].strip()


def _raw_websocket_url(websocket: WebSocket) -> str:
    """The full WebSocket URL with its path and query exactly as sent, as Twilio
    signs it; `websocket.url.path` is percent-decoded."""
    raw_path = websocket.scope.get("raw_path")
    path = raw_path.decode("latin-1") if raw_path else websocket.url.path
    query = websocket.scope.get("query_string", b"").decode("latin-1")
    url = f"{_websocket_origin(websocket)}{path}"
    return f"{url}?{query}" if query else url


def _http_scheme_to_ws(scheme: str) -> str:
    """Convert HTTP scheme to WebSocket equivalent for URL reconstruction."""
    mapping = {"https": "wss", "http": "ws"}
    return mapping.get(scheme, scheme)
