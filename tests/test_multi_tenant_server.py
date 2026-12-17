"""Tests for ``TACFastAPIServer`` in multi-tenant mode (``get_tac=...``)."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from hashlib import sha256
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.parse import urlencode

import httpx
import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient, Response
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocket, WebSocketDisconnect
from twilio.request_validator import RequestValidator

from tac import TAC, SignatureCheck, TACConfigurationResult, create_tac_instance_cache
from tac.channels.sms import SMSChannel
from tac.channels.voice import VoiceChannel
from tac.models.conversation import Communication
from tac.server import TACFastAPIServer, TACServerConfig
from tests.real_server import handshake, running, upgrade_request

SID_A = "AC" + "a" * 32
SID_B = "AC" + "b" * 32
SID_UNKNOWN = "AC" + "f" * 32
TOKEN_A = "token-a"
TOKEN_B = "token-b"
TOKENS = {SID_A: TOKEN_A, SID_B: TOKEN_B}
BASE = "http://test"


def http_failure() -> httpx.HTTPStatusError:
    """A failed API call whose message, request and response all carry content."""
    request = httpx.Request(
        "POST",
        "https://api.example.com/v1/Profiles?token=token-a",
        content=b'{"to": "+15555550100"}',
    )
    return httpx.HTTPStatusError(
        "Client error for url https://api.example.com/v1/Profiles?token=token-a",
        request=request,
        response=httpx.Response(401, request=request, text='{"message": "token-a"}'),
    )


def tenant_config(sid: str, **overrides: object) -> dict[str, Any]:
    config: dict[str, Any] = {
        "account_sid": sid,
        "auth_token": TOKENS.get(sid, "token-x"),
        "api_key": "SKkey",
        "api_secret": "secret",
        "phone_number": "+15555550100",
        "voice_public_domain": "agents.example.com",
    }
    config.update(overrides)
    return config


def make_tac(sid: str, *, voice: bool = True, sms: bool = False, **overrides: object) -> TAC:
    if sms:
        overrides.setdefault("conversation_configuration_id", "conv_configuration_test")
    tac = TAC(tenant_config(sid, **overrides))
    if voice:
        tac.register_channel(VoiceChannel(tac))
    if sms:
        tac.register_channel(SMSChannel(tac))
    return tac


class Tenants:
    def __init__(self, *tacs: TAC) -> None:
        self.tacs = {tac.config.account_sid: tac for tac in tacs}
        self.errors: dict[str, Exception] = {}
        self.calls: list[str] = []

    async def get_tac(self, account_sid: str, verify: SignatureCheck) -> TAC | None:
        self.calls.append(account_sid)
        if account_sid in self.errors:
            raise self.errors[account_sid]
        return self.tacs.get(account_sid)


def make_server(tenants: Tenants, **kwargs: Any) -> TACFastAPIServer:
    kwargs.setdefault("config", TACServerConfig())
    return TACFastAPIServer(get_tac=tenants.get_tac, **kwargs)


def form_signature(token: str, url: str, params: dict[str, str]) -> str:
    return RequestValidator(token).compute_signature(url, params)


async def post_form(
    server: TACFastAPIServer,
    path: str,
    params: dict[str, str],
    token: str | None,
    *,
    signature: str | None = None,
) -> Response:
    url = f"{BASE}{path}"
    headers = {"content-type": "application/x-www-form-urlencoded"}
    if signature is None and token is not None:
        signature = form_signature(token, url, params)
    if signature is not None:
        headers["X-Twilio-Signature"] = signature
    async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as client:
        return await client.post(path, content=urlencode(params), headers=headers)


async def post_json(
    server: TACFastAPIServer,
    path: str,
    payload: dict[str, Any],
    token: str,
    raw: bytes | None = None,
) -> Response:
    raw = json.dumps(payload).encode() if raw is None else raw
    sep = "&" if "?" in path else "?"
    signed_path = f"{path}{sep}bodySHA256={sha256(raw).hexdigest()}"
    signature = RequestValidator(token).compute_signature(f"{BASE}{signed_path}", {})
    async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as client:
        return await client.post(
            signed_path,
            content=raw,
            headers={"content-type": "application/json", "X-Twilio-Signature": signature},
        )


def call_params(sid: str, **extra: str) -> dict[str, str]:
    return {
        "AccountSid": sid,
        "CallSid": "CA" + "1" * 32,
        "From": "+15555550199",
        "To": "+15555550100",
        **extra,
    }


def co_webhook(sid: str) -> dict[str, Any]:
    return {
        "eventType": "COMMUNICATION_CREATED",
        "data": {"accountId": sid, "conversationId": "conv_test"},
    }


# --------------------------------------------------------------------------- construction


class TestConstruction:
    def test_takes_get_tac_in_place_of_a_tac(self) -> None:
        server = make_server(Tenants())
        assert server.tac is None

    def test_requires_exactly_one_of_tac_and_get_tac(self) -> None:
        tenants = Tenants()
        with pytest.raises(ValueError, match="exactly one"):
            TACFastAPIServer(config=TACServerConfig())
        with pytest.raises(ValueError, match="exactly one"):
            TACFastAPIServer(tac=make_tac(SID_A), get_tac=tenants.get_tac, config=TACServerConfig())

    def test_rejects_channels_which_come_from_each_tenant_tac(self) -> None:
        tac = make_tac(SID_A, voice=False)
        with pytest.raises(ValueError, match="register_channel"):
            make_server(Tenants(), voice_channel=VoiceChannel(tac))
        with pytest.raises(ValueError, match="register_channel"):
            make_server(Tenants(), messaging_channels=[])

    def test_rejects_single_tenant_channels_built_for_another_tac(self) -> None:
        tac = make_tac(SID_A, voice=False)
        other = make_tac(SID_B, voice=False, sms=True)
        with pytest.raises(ValueError, match="Channel was built for another TAC instance"):
            TACFastAPIServer(tac=tac, voice_channel=VoiceChannel(other), config=TACServerConfig())
        with pytest.raises(ValueError, match="Channel was built for another TAC instance"):
            TACFastAPIServer(
                tac=tac, messaging_channels=[SMSChannel(other)], config=TACServerConfig()
            )

    def test_rejects_a_get_tac_that_is_not_callable(self) -> None:
        with pytest.raises(TypeError, match="get_tac"):
            TACFastAPIServer(get_tac="nope", config=TACServerConfig())  # type: ignore[arg-type]

    def test_rejects_voice_path_options_in_single_tenant_mode(self) -> None:
        with pytest.raises(ValueError, match="TACConfig"):
            TACFastAPIServer(
                tac=make_tac(SID_A), config=TACServerConfig(), voice_websocket_path="/v"
            )

    def test_checks_call_event_paths_against_its_own_voice_paths(self) -> None:
        with pytest.raises(ValueError, match="collides with voice_action_path"):
            make_server(
                Tenants(),
                voice_action_path="/hooks/status",
                voice_call_event_path="/hooks",
            )

    @pytest.mark.parametrize(
        "option", ["voice_websocket_path", "voice_action_path", "voice_call_event_path"]
    )
    def test_rejects_a_voice_path_without_a_leading_slash(self, option: str) -> None:
        with pytest.raises(ValueError, match="must start with '/'"):
            make_server(Tenants(), **{option: "no-slash"})

    def test_accepts_voice_channel_and_messaging_channels_set_to_none(self) -> None:
        server = make_server(Tenants(), voice_channel=None, messaging_channels=None)
        assert server.voice_channel is None


# --------------------------------------------------------------------------- TwiML


class TestInboundCallTwiml:
    @pytest.mark.asyncio
    async def test_serves_the_tenant_twiml_when_signed_with_its_token(self) -> None:
        server = make_server(Tenants(make_tac(SID_A), make_tac(SID_B)))
        response = await post_form(server, "/twiml", call_params(SID_B), TOKEN_B)
        assert response.status_code == 200
        assert f"wss://agents.example.com/ws?accountSid={SID_B}" in response.text

    @pytest.mark.asyncio
    async def test_rejects_tenant_a_signed_with_tenant_b_token(self) -> None:
        server = make_server(Tenants(make_tac(SID_A), make_tac(SID_B)))
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_rejects_a_repeated_form_parameter_before_the_lookup(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        params = call_params(SID_A)
        signature = form_signature(TOKEN_A, f"{BASE}/twiml", params)
        body = urlencode(params) + "&" + urlencode({"From": params["From"]})
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as client:
            response = await client.post(
                "/twiml",
                content=body,
                headers={
                    "content-type": "application/x-www-form-urlencoded",
                    "X-Twilio-Signature": signature,
                },
            )
        assert response.status_code == 403
        assert response.json() == {"error": "Invalid webhook signature"}
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_rejects_an_unsigned_request(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        response = await post_form(server, "/twiml", call_params(SID_A), None)
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_rejects_a_host_header_that_is_not_a_valid_url_host(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        params = call_params(SID_A)
        headers = {
            "content-type": "application/x-www-form-urlencoded",
            "X-Twilio-Signature": form_signature(TOKEN_A, f"{BASE}/twiml", params),
            "X-Forwarded-Host": "example.com:99999",
        }
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as client:
            response = await client.post("/twiml", content=urlencode(params), headers=headers)
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_answers_an_unknown_account_exactly_like_a_bad_signature(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        unknown = await post_form(server, "/twiml", call_params(SID_UNKNOWN), TOKEN_A)
        forged = await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
        assert unknown.status_code == forged.status_code == 403
        assert unknown.json() == forged.json()

    @pytest.mark.asyncio
    async def test_returns_the_same_403_body_for_a_bad_signature_an_unknown_account_and_a_mismatch(
        self,
    ) -> None:
        server = make_server(Tenants(make_tac(SID_A), make_tac(SID_B)))
        responses = [
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_B),
            await post_form(server, "/twiml", call_params(SID_UNKNOWN), TOKEN_A),
            await post_form(server, f"/twiml?accountSid={SID_B}", call_params(SID_A), TOKEN_B),
        ]
        for response in responses:
            assert response.status_code == 403
            assert response.json() == {"error": "Invalid webhook signature"}

    @pytest.mark.asyncio
    async def test_returns_500_without_the_error_message_when_twiml_generation_throws(
        self,
    ) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        failing = AsyncMock(side_effect=RuntimeError("secret detail"))
        with (
            _capture_tac_logs() as records,
            patch.object(VoiceChannel, "handle_incoming_call", failing),
        ):
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 500
        assert response.json() == {"error": "Internal server error"}
        assert "secret detail" not in response.text
        failed: Any = next(r for r in records if r.getMessage() == "TwiML generation error")
        assert failed.error == "secret detail"
        assert tac.is_idle()

    @pytest.mark.asyncio
    async def test_does_not_log_a_rejected_token_when_another_token_is_accepted(self) -> None:
        tac = make_tac(SID_A)

        async def get_tac(account_sid: str, verify: SignatureCheck) -> TAC | None:
            verify("token-wrong")
            return tac if verify(TOKEN_A) else None

        server = TACFastAPIServer(get_tac=get_tac, config=TACServerConfig())
        with _capture_tac_logs() as records:
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 200
        assert "Invalid Twilio webhook signature" not in [r.getMessage() for r in records]

    @pytest.mark.asyncio
    async def test_logs_an_unknown_account_and_a_bad_signature_differently(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        with _capture_tac_logs() as records:
            await post_form(server, "/twiml", call_params(SID_UNKNOWN), TOKEN_A)
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
        messages = [r.getMessage() for r in records]
        assert "Unknown account" in messages
        assert "Invalid Twilio webhook signature" in messages
        bad_signature = next(
            r for r in records if r.getMessage() == "Invalid Twilio webhook signature"
        )
        assert bad_signature.account_sid == SID_A

    @pytest.mark.asyncio
    async def test_returns_400_when_the_account_sid_is_missing(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        params = call_params(SID_A)
        del params["AccountSid"]
        response = await post_form(server, "/twiml", params, TOKEN_A)
        assert response.status_code == 400
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_400_for_a_malformed_account_sid(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        response = await post_form(server, "/twiml", call_params("ACnot-a-sid"), TOKEN_A)
        assert response.status_code == 400
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_503_when_get_tac_raises(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        tenants.errors[SID_A] = RuntimeError("db down")
        server = make_server(tenants)
        with _capture_tac_logs() as records:
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 503
        failed = [r for r in records if r.getMessage() == "TAC lookup failed"]
        assert failed and failed[0].account_sid == SID_A  # type: ignore[attr-defined]
        assert failed[0].error == "db down"  # type: ignore[attr-defined]
        assert failed[0].exc_text and "db down" in failed[0].exc_text

    @pytest.mark.asyncio
    async def test_logs_a_backoff_rejection_as_a_one_line_warning(self) -> None:
        from tac.core.instance_cache import _TACBuildBackoffError

        message = f"TAC build for {SID_A} failed recently; backing off for 750 ms"
        tenants = Tenants(make_tac(SID_A))
        tenants.errors[SID_A] = _TACBuildBackoffError(message)
        server = make_server(tenants)
        with _capture_tac_logs() as records:
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 503
        backing_off: Any = next(r for r in records if r.getMessage() == "TAC build backing off")
        assert backing_off.levelno == logging.WARNING
        assert backing_off.account_sid == SID_A
        assert backing_off.error == message
        assert not backing_off.exc_info and not backing_off.exc_text
        assert not [r for r in records if r.getMessage() == "TAC lookup failed"]

    @pytest.mark.asyncio
    async def test_logs_a_failed_api_call_in_get_tac_without_its_content(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        tenants.errors[SID_A] = http_failure()
        server = make_server(tenants)
        with _capture_tac_logs() as records:
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        failed: Any = next(r for r in records if r.getMessage() == "TAC lookup failed")
        assert failed.error == "POST /v1/Profiles: status 401"
        assert not failed.exc_info
        assert not failed.exc_text

    @pytest.mark.asyncio
    async def test_returns_500_when_the_tenant_has_no_voice_channel(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice=False)))
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 500

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "option", ["voice_websocket_path", "voice_action_path", "voice_call_event_path"]
    )
    @pytest.mark.parametrize("path", ["", "   "])
    async def test_uses_the_default_for_an_empty_voice_path(self, option: str, path: str) -> None:
        server = make_server(Tenants(make_tac(SID_A)), **{option: path})
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 200

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("option", "path"),
        [
            ("voice_websocket_path", "/custom-ws"),
            ("voice_action_path", "/custom-action"),
            ("voice_call_event_path", "/custom-events"),
        ],
    )
    @pytest.mark.parametrize("pad", ["leading", "trailing"])
    async def test_trims_a_voice_path_like_tac_config_does(
        self, option: str, path: str, pad: str
    ) -> None:
        padded = f" {path}" if pad == "leading" else f"{path} "
        tac = make_tac(SID_A, **{option: padded})
        server = make_server(Tenants(tac), **{option: padded})
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 200
        assert getattr(tac.config, option) == path

    @pytest.mark.asyncio
    async def test_returns_500_when_the_tenant_voice_paths_differ(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice_websocket_path="/other")))
        with _capture_tac_logs() as records:
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 500
        logged = [
            r
            for r in records
            if r.getMessage() == "Tenant TAC's voice path differs from the server's"
        ]
        assert logged and logged[0].field == "voice_websocket_path"  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_returns_500_when_get_tac_returns_another_accounts_tac(self) -> None:
        tac_b = make_tac(SID_B)

        async def get_tac(sid: str, verify: SignatureCheck) -> TAC:
            return tac_b

        server = TACFastAPIServer(get_tac=get_tac, config=TACServerConfig())
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
        assert response.status_code == 500

    @pytest.mark.asyncio
    async def test_tags_callback_urls_of_a_tac_built_without_the_cache(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 200
        assert f'url="wss://agents.example.com/ws?accountSid={SID_A}"' in response.text

    @pytest.mark.asyncio
    async def test_accepts_a_sync_get_tac(self) -> None:
        tac = make_tac(SID_A)
        server = TACFastAPIServer(
            get_tac=lambda sid, verify: tac if sid == SID_A else None, config=TACServerConfig()
        )
        response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 200


# --------------------------------------------------------------------------- callbacks


class TestCallbacksOnMintedUrls:
    @pytest.mark.asyncio
    async def test_routes_a_call_status_event_by_the_query_param(self) -> None:
        tac = make_tac(SID_A)
        voice = tac.get_channel("VOICE")
        assert isinstance(voice, VoiceChannel)
        handler = AsyncMock()
        voice.on_call_status(handler)
        server = make_server(Tenants(tac))
        params = {"CallSid": "CA" + "1" * 32, "CallStatus": "completed"}
        response = await post_form(
            server, f"/twilio/call-events/status?accountSid={SID_A}", params, TOKEN_A
        )
        assert response.status_code == 200
        handler.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "handler", "message"),
        [
            (
                "/twilio/call-events/status",
                "handle_call_status_event",
                "Call status callback error",
            ),
            ("/twilio/call-events/amd", "handle_amd_event", "Call amd callback error"),
            (
                "/twilio/call-events/recording",
                "handle_recording_event",
                "Call recording callback error",
            ),
            (
                "/conversation-relay-callback",
                "handle_twilio_provider_callback",
                "ConversationRelay callback error",
            ),
        ],
    )
    async def test_logs_a_failing_voice_callback_by_route(
        self, path: str, handler: str, message: str
    ) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        failing = AsyncMock(side_effect=RuntimeError("handler broke"))
        with _capture_tac_logs() as records, patch.object(VoiceChannel, handler, failing):
            await post_form(server, path, call_params(SID_A), TOKEN_A)
        failed: Any = next(r for r in records if r.getMessage() == message)
        assert failed.error == "handler broke"
        assert failed.account_sid == SID_A

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "handler", "message"),
        [
            (
                "/twilio/call-events/status",
                "handle_call_status_event",
                "Call status callback error",
            ),
            ("/twilio/call-events/amd", "handle_amd_event", "Call amd callback error"),
            (
                "/twilio/call-events/recording",
                "handle_recording_event",
                "Call recording callback error",
            ),
            (
                "/conversation-relay-callback",
                "handle_twilio_provider_callback",
                "ConversationRelay callback error",
            ),
        ],
    )
    async def test_logs_a_failed_api_call_in_a_voice_callback_without_its_content(
        self, path: str, handler: str, message: str
    ) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        failing = AsyncMock(side_effect=http_failure())
        with _capture_tac_logs() as records, patch.object(VoiceChannel, handler, failing):
            await post_form(server, path, call_params(SID_A), TOKEN_A)
        failed: Any = next(r for r in records if r.getMessage() == message)
        assert failed.error == "POST /v1/Profiles: status 401"
        assert not failed.exc_info
        assert not failed.exc_text

    @pytest.mark.asyncio
    async def test_logs_a_rejection_with_its_path_and_no_query(self) -> None:
        server = make_server(Tenants(make_tac(SID_A), make_tac(SID_B)))
        with _capture_tac_logs() as records:
            await post_form(server, f"/twiml?accountSid={SID_B}", call_params(SID_A), TOKEN_B)
            await post_form(server, f"/twiml?accountSid={SID_A}", call_params(SID_A), TOKEN_B)
        differ: Any = next(
            r for r in records if r.getMessage() == "Account SID in query and body differ"
        )
        assert differ.path == "/twiml"
        bad: Any = next(r for r in records if r.getMessage() == "Invalid Twilio webhook signature")
        assert bad.path == "/twiml"
        assert bad.has_signature is True

    @pytest.mark.asyncio
    async def test_falls_back_to_account_sid_in_the_body(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        with patch.object(
            VoiceChannel, "handle_call_status_event", new_callable=AsyncMock
        ) as handled:
            response = await post_form(
                server, "/twilio/call-events/status", call_params(SID_A), TOKEN_A
            )
        assert response.status_code == 200
        handled.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rejects_a_query_and_body_naming_different_accounts(self) -> None:
        tenants = Tenants(make_tac(SID_A), make_tac(SID_B))
        server = make_server(tenants)
        response = await post_form(
            server, f"/twiml?accountSid={SID_B}", call_params(SID_A), TOKEN_B
        )
        assert response.status_code == 403
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_serves_the_conversation_relay_action_callback(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        with patch.object(
            VoiceChannel, "handle_twilio_provider_callback", new_callable=AsyncMock
        ) as handled:
            response = await post_form(
                server,
                f"/conversation-relay-callback?accountSid={SID_A}",
                {"CallSid": "CA" + "1" * 32, "CallStatus": "completed"},
                TOKEN_A,
            )
        assert response.status_code == 200
        handled.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_serves_call_events_on_custom_voice_paths(self) -> None:
        tac = make_tac(SID_A, voice_call_event_path="/hooks", voice_action_path="/hooks-action")
        server = make_server(
            Tenants(tac), voice_call_event_path="/hooks", voice_action_path="/hooks-action"
        )
        with patch.object(VoiceChannel, "handle_amd_event", new_callable=AsyncMock) as handled:
            response = await post_form(
                server, f"/hooks/amd?accountSid={SID_A}", {"CallSid": "CA1"}, TOKEN_A
            )
        assert response.status_code == 200
        handled.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_500_for_a_callback_to_a_tenant_with_no_voice_channel(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice=False)))
        response = await post_form(
            server, f"/twilio/call-events/status?accountSid={SID_A}", {"CallSid": "CA1"}, TOKEN_A
        )
        assert response.status_code == 500
        assert response.json() == {"error": "Voice channel not available"}

    @pytest.mark.asyncio
    async def test_ignores_account_sid_in_a_json_body(self) -> None:
        tenants = Tenants(make_tac(SID_A, sms=True))
        server = make_server(tenants)
        response = await post_json(server, "/webhook", {"AccountSid": SID_A}, TOKEN_A)
        assert response.status_code == 400
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_ignores_account_id_in_a_form_body(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        params = call_params(SID_A)
        del params["AccountSid"]
        params["accountId"] = SID_A
        response = await post_form(server, "/twilio/call-events/status", params, TOKEN_A)
        assert response.status_code == 400
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_400_for_a_repeated_account_sid_query_param(self) -> None:
        tenants = Tenants(make_tac(SID_A), make_tac(SID_B))
        server = make_server(tenants)
        path = f"/twilio/call-events/status?accountSid={SID_A}&accountSid={SID_B}"
        response = await post_form(server, path, {"CallSid": "CA1"}, TOKEN_B)
        assert response.status_code == 400
        assert response.json() == {"error": "Missing or invalid Account SID"}
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_400_for_a_repeated_account_sid_in_a_form_body(self) -> None:
        tenants = Tenants(make_tac(SID_A), make_tac(SID_B))
        server = make_server(tenants)
        content = urlencode([("AccountSid", SID_A), ("AccountSid", SID_B), ("CallSid", "CA1")])
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as client:
            response = await client.post(
                "/twilio/call-events/status",
                content=content,
                headers={"content-type": "application/x-www-form-urlencoded"},
            )
        assert response.status_code == 400
        assert response.json() == {"error": "Missing or invalid Account SID"}
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_400_for_an_account_sid_with_a_trailing_newline(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        response = await post_form(
            server, f"/twilio/call-events/status?accountSid={SID_A}%0A", {"CallSid": "CA1"}, TOKEN_A
        )
        assert response.status_code == 400
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_returns_500_and_releases_the_tenant_when_a_callback_raises(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        with patch.object(
            VoiceChannel, "handle_recording_event", AsyncMock(side_effect=RuntimeError("x"))
        ):
            response = await post_form(
                server,
                f"/twilio/call-events/recording?accountSid={SID_A}",
                {"CallSid": "CA1"},
                TOKEN_A,
            )
        assert response.status_code == 500
        assert response.json() == {"error": "Internal server error"}
        assert tac.is_idle()


# --------------------------------------------------------------------------- CO webhook


class TestConversationWebhook:
    @pytest.mark.asyncio
    async def test_fans_out_only_to_the_named_tenants_channels(self) -> None:
        tac_a = make_tac(SID_A, sms=True)
        tac_b = make_tac(SID_B, sms=True)
        server = make_server(Tenants(tac_a, tac_b))
        seen: list[str] = []

        async def record(self: Any, data: dict[str, Any], token: str | None = None) -> None:
            seen.append(f"{self.tac.config.account_sid[-1]}:{self.get_channel_name()}")

        with (
            patch.object(SMSChannel, "process_webhook", record),
            patch.object(VoiceChannel, "process_webhook", record),
        ):
            response = await post_json(server, "/webhook", co_webhook(SID_B), TOKEN_B)
            await asyncio.sleep(0.01)
        assert response.status_code == 200
        assert sorted(seen) == ["b:SMS", "b:VOICE"]

    @pytest.mark.asyncio
    async def test_rejects_a_json_webhook_signed_with_another_tenants_token(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, sms=True), make_tac(SID_B, sms=True)))
        response = await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_B)
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_returns_400_when_the_json_body_names_no_account(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, sms=True)))
        response = await post_json(server, "/webhook", {"data": {}}, TOKEN_A)
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_fans_out_in_registration_order(self) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        tac.register_channel(VoiceChannel(tac))
        server = make_server(Tenants(tac))
        seen: list[str] = []

        async def record(self: Any, data: dict[str, Any], token: str | None = None) -> None:
            seen.append(self.get_channel_name())

        with (
            patch.object(SMSChannel, "process_webhook", record),
            patch.object(VoiceChannel, "process_webhook", record),
        ):
            response = await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
            await asyncio.sleep(0.01)
        assert response.status_code == 200
        assert seen == ["SMS", "VOICE"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "content_type", "status", "body"),
        [
            (b"not json", "application/json", 400, {"error": "Invalid JSON body"}),
            (b"", "application/json", 400, {"error": "Invalid JSON body"}),
            (
                b'{"a":"\xff"}',
                "application/json; charset=utf-8",
                400,
                {"error": "Invalid JSON body"},
            ),
            (b'{"a": NaN}', "application/json", 400, {"error": "Invalid JSON body"}),
            (b'{"a": -Infinity}', "application/json", 400, {"error": "Invalid JSON body"}),
            (b"[]", "application/json", 400, {"error": "Webhook payload must be a JSON object"}),
            (b"hello", "text/plain", 415, {"error": "Unsupported Content-Type"}),
            (b"<a/>", "application/xml", 415, {"error": "Unsupported Content-Type"}),
            (b"hello", None, 415, {"error": "Unsupported Content-Type"}),
        ],
        ids=[
            "malformed",
            "empty",
            "not-utf8",
            "nan",
            "infinity",
            "not-an-object",
            "text",
            "xml",
            "no-type",
        ],
    )
    async def test_rejects_a_body_that_is_not_a_form_or_a_json_object_before_the_lookup(
        self, content: bytes, content_type: str | None, status: int, body: dict[str, str]
    ) -> None:
        tenants = Tenants(make_tac(SID_A, sms=True))
        server = make_server(tenants)
        headers = {"X-Twilio-Signature": "sig"}
        if content_type is not None:
            headers["content-type"] = content_type
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as c:
            response = await c.post(
                f"/webhook?accountSid={SID_A}", content=content, headers=headers
            )
        assert response.status_code == status
        assert response.json() == body
        assert tenants.calls == []

    @pytest.mark.asyncio
    async def test_accepts_a_signed_json_body_that_starts_with_a_byte_order_mark(self) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        server = make_server(Tenants(tac))
        raw = "\ufeff".encode() + json.dumps(co_webhook(SID_A)).encode()
        process = AsyncMock()
        with patch.object(SMSChannel, "process_webhook", process):
            response = await post_json(server, "/webhook", {}, TOKEN_A, raw=raw)
            await asyncio.sleep(0.01)
        assert response.status_code == 200
        process.assert_awaited_once()
        assert process.await_args.args[0] == co_webhook(SID_A)

    @pytest.mark.asyncio
    async def test_checks_a_request_with_no_body_and_no_content_type_as_an_empty_form(
        self,
    ) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        path = f"/twilio/call-events/status?accountSid={SID_A}"
        signature = form_signature(TOKEN_A, f"{BASE}{path}", {})
        with patch.object(VoiceChannel, "handle_call_status_event", new_callable=AsyncMock):
            async with AsyncClient(transport=ASGITransport(app=server.app), base_url=BASE) as c:
                response = await c.post(path, headers={"X-Twilio-Signature": signature})
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_returns_200_for_a_tenant_with_no_channels(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice=False)))
        response = await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_keeps_the_tenant_busy_until_fanned_out_processing_finishes(self) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        server = make_server(Tenants(tac))
        gate = asyncio.Event()
        seen_context: list[dict[str, object]] = []

        async def slow(self: Any, data: dict[str, Any], token: str | None = None) -> None:
            from tac.core.logging import _log_context

            seen_context.append(_log_context.get())
            await gate.wait()

        with patch.object(SMSChannel, "process_webhook", slow):
            response = await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
            await asyncio.sleep(0.01)
            assert response.status_code == 200
            assert not tac.is_idle()
            gate.set()
            await asyncio.sleep(0.01)
        assert tac.is_idle()
        assert seen_context == [{"account_sid": SID_A}]

    @pytest.mark.asyncio
    async def test_logs_a_failing_channel_with_its_error_message_and_releases_the_tenant(
        self,
    ) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        server = make_server(Tenants(tac))

        async def fail(self: Any, data: dict[str, Any], token: str | None = None) -> None:
            raise RuntimeError("send failed for +15555550100")

        with _capture_tac_logs() as records, patch.object(SMSChannel, "process_webhook", fail):
            response = await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
            await asyncio.sleep(0.01)
        assert response.status_code == 200
        assert tac.is_idle()
        failed = [r for r in records if r.getMessage() == "Webhook processing error"]
        assert failed
        record: Any = failed[0]
        assert record.channel == "sms"
        assert record.account_sid == SID_A
        assert record.error == "send failed for ***"
        assert "send failed for ***" in record.exc_text
        assert "+15555550100" not in record.exc_text

    @pytest.mark.asyncio
    async def test_logs_a_failed_api_call_in_a_channel_without_its_content(self) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        server = make_server(Tenants(tac))
        failing = AsyncMock(side_effect=http_failure())

        with _capture_tac_logs() as records, patch.object(SMSChannel, "process_webhook", failing):
            await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
            await asyncio.sleep(0.01)
        record: Any = next(r for r in records if r.getMessage() == "Webhook processing error")
        assert record.error == "POST /v1/Profiles: status 401"
        assert not record.exc_info
        assert not record.exc_text

    @pytest.mark.asyncio
    async def test_logs_a_validation_failure_without_the_payload(self) -> None:
        tac = make_tac(SID_A, voice=False, sms=True)
        server = make_server(Tenants(tac))

        async def fail(self: Any, data: dict[str, Any], token: str | None = None) -> None:
            Communication.model_validate({"content": {"text": "private message"}})

        with _capture_tac_logs() as records, patch.object(SMSChannel, "process_webhook", fail):
            await post_json(server, "/webhook", co_webhook(SID_A), TOKEN_A)
            await asyncio.sleep(0.01)
        record: Any = next(r for r in records if r.getMessage() == "Webhook processing error")
        assert "private message" not in record.error
        assert not record.exc_info
        assert not record.exc_text


# --------------------------------------------------------------------------- CI webhook


class TestConversationIntelligenceWebhook:
    @pytest.mark.asyncio
    async def test_routes_by_the_top_level_account_id(self) -> None:
        tac = make_tac(SID_A, voice=False)
        tac.ci_processor = object()  # type: ignore[assignment]
        server = make_server(Tenants(tac), config=TACServerConfig(cintel_webhook_path="/ci"))
        result = AsyncMock(return_value=_SkipResult())
        with patch.object(TAC, "process_cintel_event", result):
            response = await post_json(server, "/ci", {"accountId": SID_A}, TOKEN_A)
        assert response.status_code == 200
        assert result.await_args is not None

    @pytest.mark.asyncio
    async def test_returns_400_when_the_tenant_has_conversation_intelligence_off(self) -> None:
        server = make_server(
            Tenants(make_tac(SID_A, voice=False)), config=TACServerConfig(cintel_webhook_path="/ci")
        )
        response = await post_json(server, "/ci", {"accountId": SID_A}, TOKEN_A)
        assert response.status_code == 400
        assert response.json()["error"] == "Conversation Intelligence is not enabled"

    @pytest.mark.asyncio
    async def test_returns_500_without_the_error_message_when_processing_throws(self) -> None:
        tac = make_tac(SID_A, voice=False)
        tac.ci_processor = object()  # type: ignore[assignment]
        server = make_server(Tenants(tac), config=TACServerConfig(cintel_webhook_path="/ci"))
        failing = AsyncMock(side_effect=RuntimeError("secret detail"))
        with patch.object(TAC, "process_cintel_event", failing):
            response = await post_json(server, "/ci", {"accountId": SID_A}, TOKEN_A)
        assert response.status_code == 500
        assert response.json() == {"error": "Internal server error"}

    @pytest.mark.asyncio
    async def test_is_not_served_without_a_cintel_path(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        response = await post_json(server, "/ci", {"accountId": SID_A}, TOKEN_A)
        assert response.status_code in (404, 405)


class _SkipResult:
    def model_dump(self) -> dict[str, Any]:
        return {"success": True, "skipped": True}


# --------------------------------------------------------------------------- activity


class TestActivityTracking:
    @pytest.mark.asyncio
    async def test_keeps_the_tenant_busy_while_its_request_is_handled(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        busy: list[bool] = []

        async def handle(self: Any, twiml_request: Any) -> str:
            busy.append(not tac.is_idle())
            return "<Response/>"

        with patch.object(VoiceChannel, "handle_incoming_call", handle):
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert busy == [True]
        assert tac.is_idle()

    @pytest.mark.asyncio
    async def test_releases_the_tenant_when_the_handler_raises(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        with patch.object(
            VoiceChannel, "handle_incoming_call", AsyncMock(side_effect=RuntimeError("x"))
        ):
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert response.status_code == 500
        assert tac.is_idle()

    @pytest.mark.asyncio
    async def test_never_marks_the_tenant_busy_when_the_signature_fails(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
        assert tac.is_idle()

    @pytest.mark.asyncio
    async def test_tags_request_logs_with_the_account_sid(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        seen: list[dict[str, object]] = []

        async def handle(self: Any, twiml_request: Any) -> str:
            from tac.core.logging import _log_context

            seen.append(_log_context.get())
            return "<Response/>"

        with patch.object(VoiceChannel, "handle_incoming_call", handle):
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
        assert seen == [{"account_sid": SID_A}]

    @pytest.mark.asyncio
    async def test_tags_a_custom_get_tac_tacs_logs_from_its_first_request_on(self) -> None:
        tac = make_tac(SID_A)
        voice = tac.get_channel("VOICE")
        assert voice is not None
        server = make_server(Tenants(tac))
        with _capture_tac_logs() as records:
            tac.logger.warning("before")
            await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
            records.clear()
            tac.logger.warning("from tac")
            voice.logger.warning("from channel")
        assert [getattr(r, "account_sid", None) for r in records] == [SID_A, SID_A]


# --------------------------------------------------------------------------- WebSocket


def ws_signature(token: str, url: str, params: dict[str, str]) -> str:
    return RequestValidator(token).compute_signature(url, params)


class TestWebSocket:
    def _connect(self, server: TACFastAPIServer, sid: str | None, signature: str | None) -> Any:
        path = "/ws" if sid is None else f"/ws?accountSid={sid}"
        headers = {} if signature is None else {"x-twilio-signature": signature}
        return TestClient(server.app).websocket_connect(path, headers=headers)

    def _refused(
        self, server: TACFastAPIServer, path: str, headers: dict[str, str]
    ) -> WebSocketDenialResponse:
        with pytest.raises(WebSocketDenialResponse) as refused:
            with TestClient(server.app).websocket_connect(path, headers=headers):
                pass
        return refused.value

    def _signed(self, sid: str = SID_A, token: str = TOKEN_A) -> dict[str, str]:
        signature = ws_signature(token, "ws://testserver/ws", {"accountSid": sid})
        return {"x-twilio-signature": signature}

    def _patched_handler(
        self, seen: list[tuple[TAC, bool, dict[str, object]]]
    ) -> Callable[..., Awaitable[None]]:
        async def handle(self: VoiceChannel, websocket: Any) -> None:
            from tac.core.logging import _log_context

            await websocket.accept()
            seen.append((self.tac, not self.tac.is_idle(), _log_context.get()))
            await websocket.close()

        return handle

    def test_hands_the_connection_to_the_tenants_voice_channel(self) -> None:
        tac_a, tac_b = make_tac(SID_A), make_tac(SID_B)
        server = make_server(Tenants(tac_a, tac_b))
        seen: list[tuple[TAC, bool, dict[str, object]]] = []
        signature = ws_signature(TOKEN_B, "ws://testserver/ws", {"accountSid": SID_B})
        with patch.object(VoiceChannel, "handle_websocket", self._patched_handler(seen)):
            with self._connect(server, SID_B, signature) as ws, pytest.raises(WebSocketDisconnect):
                ws.receive_text()
        assert seen == [(tac_b, True, {"account_sid": SID_B})]
        assert tac_b.is_idle()

    def test_accepts_a_signature_over_the_full_url_with_query(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        seen: list[tuple[TAC, bool, dict[str, object]]] = []
        signature = ws_signature(TOKEN_A, f"ws://testserver/ws?accountSid={SID_A}", {})
        with patch.object(VoiceChannel, "handle_websocket", self._patched_handler(seen)):
            with self._connect(server, SID_A, signature) as ws, pytest.raises(WebSocketDisconnect):
                ws.receive_text()
        assert len(seen) == 1

    @pytest.mark.parametrize(
        ("sid", "token"),
        [
            (None, TOKEN_A),  # no accountSid
            ("ACnot-a-sid", TOKEN_A),  # malformed
            (SID_UNKNOWN, TOKEN_A),  # unknown account
            (SID_A, TOKEN_B),  # wrong token
        ],
    )
    def test_refuses_the_handshake_with_403(self, sid: str | None, token: str) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        params = {} if sid is None else {"accountSid": sid}
        signature = ws_signature(token, "ws://testserver/ws", params)
        path = "/ws" if sid is None else f"/ws?accountSid={sid}"
        refused = self._refused(server, path, {"x-twilio-signature": signature})
        assert refused.status_code == 403
        assert refused.json() == {"error": "Invalid webhook signature"}

    def test_refuses_a_repeated_account_sid_with_403(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        refused = self._refused(server, f"/ws?accountSid={SID_A}&accountSid={SID_A}", {})
        assert refused.status_code == 403
        assert tenants.calls == []

    def test_refuses_a_repeated_query_parameter_with_403(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        refused = self._refused(server, f"/ws?accountSid={SID_A}&a=1&a=1", self._signed())
        assert refused.status_code == 403
        assert tenants.calls == []

    def test_logs_a_bad_signature(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        with _capture_tac_logs() as records:
            self._refused(server, f"/ws?accountSid={SID_A}", self._signed(token=TOKEN_B))
        rejected: Any = next(
            r
            for r in records
            if r.getMessage() == "WebSocket connection rejected: invalid Twilio signature"
        )
        assert rejected.account_sid == SID_A
        assert rejected.has_signature is True

    def test_refuses_a_missing_signature_with_403_without_calling_get_tac(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        with _capture_tac_logs() as records:
            refused = self._refused(server, f"/ws?accountSid={SID_A}", {})
        assert refused.status_code == 403
        assert tenants.calls == []
        assert "WebSocket connection rejected: missing signature" in [
            r.getMessage() for r in records
        ]

    def test_refuses_a_missing_host_with_403_before_the_lookup(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        server = make_server(tenants)
        with _capture_tac_logs() as records:
            refused = self._refused(
                server, f"/ws?accountSid={SID_A}", {"host": "", **self._signed()}
            )
        assert refused.status_code == 403
        assert tenants.calls == []
        assert "WebSocket connection rejected: missing host header" in [
            r.getMessage() for r in records
        ]

    def test_rejects_a_host_header_that_is_not_a_valid_url_host(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        headers = {**self._signed(), "x-forwarded-host": "example.com:99999"}
        assert self._refused(server, f"/ws?accountSid={SID_A}", headers).status_code == 403

    def test_refuses_with_503_when_get_tac_raises(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        tenants.errors[SID_A] = RuntimeError("down")
        server = make_server(tenants)
        refused = self._refused(server, f"/ws?accountSid={SID_A}", self._signed())
        assert refused.status_code == 503
        assert refused.json() == {"error": "Service unavailable"}

    def test_refuses_with_503_for_another_accounts_tac(self) -> None:
        tac_b = make_tac(SID_B)
        server = TACFastAPIServer(get_tac=lambda sid, verify: tac_b, config=TACServerConfig())
        with _capture_tac_logs() as records:
            refused = self._refused(server, f"/ws?accountSid={SID_A}", self._signed(token=TOKEN_B))
        assert refused.status_code == 503
        assert "TAC lookup returned another account's TAC" in [r.getMessage() for r in records]

    def test_refuses_with_503_for_a_tenant_with_no_voice_channel(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice=False)))
        refused = self._refused(server, f"/ws?accountSid={SID_A}", self._signed())
        assert refused.status_code == 503
        assert refused.json() == {"error": "Service unavailable"}

    def test_refuses_with_503_when_the_tenant_voice_paths_differ(self) -> None:
        server = make_server(Tenants(make_tac(SID_A, voice_action_path="/other")))
        with _capture_tac_logs() as records:
            refused = self._refused(server, f"/ws?accountSid={SID_A}", self._signed())
        assert refused.status_code == 503
        message = "WebSocket for a tenant whose voice channel is missing or misconfigured"
        [logged] = [r for r in records if r.getMessage() == message]
        assert logged.field == "voice_action_path"
        assert logged.levelno == logging.ERROR

    def test_marks_the_tenant_busy_before_accepting_the_socket(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        busy_at_accept: list[bool] = []
        accept = WebSocket.accept

        async def watched_accept(websocket: WebSocket, *args: Any, **kwargs: Any) -> None:
            busy_at_accept.append(not tac.is_idle())
            await accept(websocket, *args, **kwargs)

        with (
            patch.object(WebSocket, "accept", watched_accept),
            patch.object(VoiceChannel, "handle_websocket", AsyncMock()),
            TestClient(server.app).websocket_connect(
                f"/ws?accountSid={SID_A}", headers=self._signed()
            ),
        ):
            pass
        assert busy_at_accept == [True]
        assert tac.is_idle()

    def test_logs_and_refuses_with_500_when_a_check_after_the_lookup_throws(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        with (
            patch.object(TAC, "get_channel", side_effect=RuntimeError("secret detail")),
            _capture_tac_logs() as records,
        ):
            refused = self._refused(server, f"/ws?accountSid={SID_A}", self._signed())
        assert refused.status_code == 500
        assert refused.json() == {"error": "Internal server error"}
        [logged] = [r for r in records if r.getMessage() == "WebSocket connection failed"]
        assert logged.account_sid == SID_A
        assert tac.is_idle()

    def test_tags_callback_urls_for_a_custom_get_tac_tenant_first_reached_over_the_websocket(
        self,
    ) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        assert "accountSid" not in tac.config._tag_callback_url("https://x.example.com/cb")
        with patch.object(VoiceChannel, "handle_websocket", self._patched_handler([])):
            with self._connect(server, SID_A, self._signed()["x-twilio-signature"]) as ws:
                with pytest.raises(WebSocketDisconnect):
                    ws.receive_text()
        assert f"accountSid={SID_A}" in tac.config._tag_callback_url("https://x.example.com/cb")

    def test_keeps_the_tenant_busy_until_the_socket_closes(self) -> None:
        tac = make_tac(SID_A)
        server = make_server(Tenants(tac))
        busy_during: list[bool] = []

        async def handle(self: VoiceChannel, websocket: Any) -> None:
            await websocket.accept()
            busy_during.append(not tac.is_idle())
            await websocket.receive_json()

        signature = ws_signature(TOKEN_A, "ws://testserver/ws", {"accountSid": SID_A})
        with patch.object(VoiceChannel, "handle_websocket", handle):
            with self._connect(server, SID_A, signature) as ws:
                ws.send_json({"type": "setup"})
        assert busy_during == [True]
        assert tac.is_idle()


class TestWebSocketOverRealServer:
    """What goes on the wire, which TestClient can't show: a refusal is an HTTP
    response with no upgrade, and a caller can hang up mid-handshake."""

    @staticmethod
    def _signed(port: int, target: str, token: str = TOKEN_A) -> dict[str, str]:
        return {"X-Twilio-Signature": ws_signature(token, f"ws://127.0.0.1:{port}{target}", {})}

    @pytest.mark.asyncio
    async def test_refuses_a_forged_upgrade_with_403_and_no_upgrade(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        target = f"/ws?accountSid={SID_A}"
        async with running(server.app) as port:
            status, body = await handshake(port, target, self._signed(port, target, TOKEN_B))
        assert status == 403
        assert json.loads(body) == {"error": "Invalid webhook signature"}

    @pytest.mark.asyncio
    async def test_refuses_with_503_when_get_tac_raises(self) -> None:
        tenants = Tenants(make_tac(SID_A))
        tenants.errors[SID_A] = RuntimeError("down")
        server = make_server(tenants)
        target = f"/ws?accountSid={SID_A}"
        async with running(server.app) as port:
            status, body = await handshake(port, target, self._signed(port, target))
        assert status == 503
        assert json.loads(body) == {"error": "Service unavailable"}

    @pytest.mark.asyncio
    async def test_accepts_a_full_url_signature_over_the_url_exactly_as_sent(self) -> None:
        server = make_server(Tenants(make_tac(SID_A)))
        target = f"/w%73?accountSid={SID_A}&x=a'b"
        async with running(server.app) as port:
            host = f"LocalHost:{port}"
            signature = ws_signature(TOKEN_A, f"ws://{host}{target}", {})
            headers = {"Host": host, "X-Twilio-Signature": signature}
            with patch.object(VoiceChannel, "handle_websocket", AsyncMock()):
                status, _ = await handshake(port, target, headers)
        assert status == 101

    @pytest.mark.asyncio
    async def test_does_not_accept_until_the_tenant_lookup_settles(self) -> None:
        tac = make_tac(SID_A)
        release = asyncio.Event()

        async def get_tac(sid: str, verify: SignatureCheck) -> TAC:
            await release.wait()
            return tac

        server = TACFastAPIServer(get_tac=get_tac, config=TACServerConfig())
        target = f"/ws?accountSid={SID_A}"
        async with running(server.app) as port:
            with patch.object(VoiceChannel, "handle_websocket", AsyncMock()):
                pending = asyncio.create_task(handshake(port, target, self._signed(port, target)))
                await asyncio.sleep(0.2)
                assert not pending.done()
                release.set()
                status, _ = await pending
        assert status == 101

    @pytest.mark.asyncio
    async def test_releases_the_tenant_when_the_caller_hangs_up_before_the_tac_is_ready(
        self,
    ) -> None:
        tac = make_tac(SID_A)
        entered, release = asyncio.Event(), asyncio.Event()

        async def get_tac(sid: str, verify: SignatureCheck) -> TAC:
            entered.set()
            await release.wait()
            return tac

        server = TACFastAPIServer(get_tac=get_tac, config=TACServerConfig())
        target = f"/ws?accountSid={SID_A}"
        handler = AsyncMock()
        async with running(server.app) as port:
            with patch.object(VoiceChannel, "handle_websocket", handler):
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(upgrade_request(port, target, self._signed(port, target)))
                await writer.drain()
                await entered.wait()
                writer.close()
                await asyncio.sleep(0.1)
                release.set()
                await asyncio.sleep(0.2)
        assert tac.is_idle()


# --------------------------------------------------------------------------- end to end


class TestWithInstanceCache:
    @pytest.mark.asyncio
    async def test_serves_two_tenants_end_to_end_from_one_server(self) -> None:
        greetings = {SID_A: "Hello from A", SID_B: "Hello from B"}

        async def lookup(sid: str) -> TACConfigurationResult[str] | None:
            if sid not in greetings:
                return None
            config = tenant_config(sid)
            del config["account_sid"]
            return TACConfigurationResult(config=config, context=greetings[sid])

        def configure(tac: TAC, sid: str, greeting: str) -> None:
            from tac.channels.voice.conversation_relay.config import (
                ConversationRelayProviderConfig,
            )
            from tac.models.voice import VoiceTwiMLOptionsConversationRelay

            tac.register_channel(
                VoiceChannel(
                    tac,
                    config=ConversationRelayProviderConfig(
                        default_twiml_options=VoiceTwiMLOptionsConversationRelay(
                            welcome_greeting=greeting
                        )
                    ),
                )
            )

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lookup, configure_tac_instance=configure
        )
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        try:
            a = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
            b = await post_form(server, "/twiml", call_params(SID_B), TOKEN_B)
            unknown = await post_form(server, "/twiml", call_params(SID_UNKNOWN), TOKEN_A)
            assert a.status_code == b.status_code == 200
            assert "Hello from A" in a.text and f"accountSid={SID_A}" in a.text
            assert "Hello from B" in b.text and f"accountSid={SID_B}" in b.text
            assert unknown.status_code == 403
            assert cache.size == 2
        finally:
            await cache.shutdown()

    def _voice_cache(self) -> tuple[Any, list[str]]:
        built: list[str] = []

        def configure(tac: TAC, sid: str, context: object) -> None:
            built.append(sid)
            tac.register_channel(VoiceChannel(tac))

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: (
                TACConfigurationResult(config=tenant_config(sid)) if sid in TOKENS else None
            ),
            configure_tac_instance=configure,
        )
        return cache, built

    @pytest.mark.asyncio
    async def test_builds_no_tac_for_a_forged_request(self) -> None:
        cache, built = self._voice_cache()
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        try:
            with _capture_tac_logs() as records:
                forged = await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
            assert forged.status_code == 403
            assert "Invalid Twilio webhook signature" in [r.getMessage() for r in records]
            assert built == [] and cache.size == 0

            signed = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
            assert signed.status_code == 200
            assert built == [SID_A]
        finally:
            await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_forged_request_for_a_tenant_with_an_invalid_config_gets_403(self) -> None:
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: TACConfigurationResult(
                config={"auth_token": TOKEN_A}
            ),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        try:
            forged = await post_form(server, "/twiml", call_params(SID_A), TOKEN_B)
            assert forged.status_code == 403
            assert cache.size == 0
        finally:
            await cache.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("token", [None, 123], ids=["missing", "not-a-string"])
    async def test_a_tenant_with_no_string_auth_token_gets_403_and_builds_nothing(
        self, token: Any
    ) -> None:
        built: list[str] = []

        def resolve(sid: str) -> TACConfigurationResult[None]:
            config = tenant_config(sid)
            del config["auth_token"]
            if token is not None:
                config["auth_token"] = token
            return TACConfigurationResult(config=config)

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=resolve,
            configure_tac_instance=lambda tac, sid, ctx: built.append(sid),
        )
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        try:
            response = await post_form(server, "/twiml", call_params(SID_A), TOKEN_A)
            assert response.status_code == 403
            assert built == [] and cache.size == 0
        finally:
            await cache.shutdown()

    def test_logs_the_caches_backoff_rejection_as_a_one_line_warning_on_http_and_websocket(
        self,
    ) -> None:
        def configure(tac: TAC, sid: str, context: object) -> None:
            raise RuntimeError("agent setup failed")

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: TACConfigurationResult(
                config=tenant_config(sid)
            ),
            configure_tac_instance=configure,
            build_retry_initial_backoff_seconds=60,
        )
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        params = call_params(SID_A)
        headers = {
            "content-type": "application/x-www-form-urlencoded",
            "X-Twilio-Signature": form_signature(TOKEN_A, f"{BASE}/twiml", params),
        }
        ws_headers = {
            "x-twilio-signature": ws_signature(TOKEN_A, "ws://test/ws", {"accountSid": SID_A})
        }

        def messages(records: list[logging.LogRecord], message: str) -> list[Any]:
            return [r for r in records if r.getMessage() == message]

        with _capture_tac_logs() as records, TestClient(server.app, base_url=BASE) as client:
            failed = client.post("/twiml", content=urlencode(params), headers=headers)
            assert failed.status_code == 503
            assert len(messages(records, "TAC lookup failed")) == 1
            assert messages(records, "TAC build backing off") == []

            rejected = client.post("/twiml", content=urlencode(params), headers=headers)
            assert rejected.status_code == 503
            [backing_off] = messages(records, "TAC build backing off")
            assert backing_off.levelno == logging.WARNING
            assert backing_off.account_sid == SID_A
            assert backing_off.error.startswith(
                f"TAC build for {SID_A} failed recently; backing off"
            )
            assert not backing_off.exc_info and not backing_off.exc_text

            with pytest.raises(WebSocketDenialResponse) as refused:
                with client.websocket_connect(f"/ws?accountSid={SID_A}", headers=ws_headers):
                    pass
            assert refused.value.status_code == 503
            assert len(messages(records, "TAC build backing off")) == 2
            assert len(messages(records, "TAC lookup failed")) == 1

    def test_builds_no_tac_for_a_forged_websocket(self) -> None:
        cache, built = self._voice_cache()
        server = TACFastAPIServer(get_tac=cache.get_tac, config=TACServerConfig())
        signature = ws_signature(TOKEN_B, "ws://testserver/ws", {"accountSid": SID_A})
        with pytest.raises(WebSocketDenialResponse) as refused:
            with TestClient(server.app).websocket_connect(
                f"/ws?accountSid={SID_A}", headers={"x-twilio-signature": signature}
            ):
                pass
        assert refused.value.status_code == 403
        assert built == [] and cache.size == 0


# --------------------------------------------------------------------------- single tenant


class TestSingleTenantUnchanged:
    @pytest.mark.asyncio
    async def test_still_takes_a_tac_and_needs_no_account_sid(self) -> None:
        tac = TAC(tenant_config(SID_A))
        server = TACFastAPIServer(
            tac=tac, voice_channel=VoiceChannel(tac), config=TACServerConfig()
        )
        params = call_params(SID_A)
        del params["AccountSid"]
        response = await post_form(server, "/twiml", params, TOKEN_A)
        assert response.status_code == 200
        assert 'url="wss://agents.example.com/ws"' in response.text


class _capture_tac_logs:  # noqa: N801 - used as a context manager
    def __enter__(self) -> list[logging.LogRecord]:
        self.records: list[logging.LogRecord] = []
        self.handler = logging.Handler()
        self.handler.emit = self.records.append  # type: ignore[method-assign]
        logging.getLogger("tac").addHandler(self.handler)
        return self.records

    def __exit__(self, *exc: object) -> None:
        logging.getLogger("tac").removeHandler(self.handler)


def test_exports_the_multi_tenant_surface() -> None:
    import tac
    import tac.server

    for name in (
        "TACConfigurationResult",
        "TACInstanceCache",
        "TACInstanceCacheWarmFailure",
        "TACInstanceCacheWarmResult",
        "create_tac_instance_cache",
    ):
        assert name in tac.__all__
    assert "GetTAC" in tac.server.__all__
