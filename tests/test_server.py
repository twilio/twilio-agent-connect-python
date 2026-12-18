"""Tests for TACFastAPIServer module."""

import logging
from hashlib import sha256
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from twilio.request_validator import RequestValidator

from tac import TAC
from tac.channels.websocket_protocol import WebSocketDisconnectError, WebSocketProtocol
from tac.server.config import TACServerConfig

AUTH_TOKEN = "test_token_123"


def get_test_config() -> dict:
    """Get a valid test configuration."""
    return {
        "account_sid": "ACtest123",
        "auth_token": AUTH_TOKEN,
        "api_key": "SK123",
        "api_secret": "test_api_token",
        "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
        "phone_number": "+15551234567",
        "voice_public_domain": "test.ngrok.io",
    }


def compute_signature(url: str, params: dict[str, str] | None = None) -> str:
    """Compute a valid Twilio signature for test requests."""
    return RequestValidator(AUTH_TOKEN).compute_signature(url, params or {})


def sign_json_webhook(url: str, raw_body: bytes) -> tuple[str, str]:
    """Sign a JSON webhook the way Twilio does: bodySHA256 query param over the raw body.

    Returns ``(signed_url, signature)``. Post ``raw_body`` verbatim so the server's
    body hash matches.
    """
    body_hash = sha256(raw_body).hexdigest()
    sep = "&" if "?" in url else "?"
    signed_url = f"{url}{sep}bodySHA256={body_hash}"
    return signed_url, compute_signature(signed_url, {})


class _capture_tac_logs:  # noqa: N801 - used as a context manager
    def __enter__(self) -> list[logging.LogRecord]:
        self.records: list[logging.LogRecord] = []
        self.handler = logging.Handler()
        self.handler.emit = self.records.append  # type: ignore[method-assign]
        logging.getLogger("tac").addHandler(self.handler)
        return self.records

    def __exit__(self, *exc: object) -> None:
        logging.getLogger("tac").removeHandler(self.handler)


class TestTACServerConfig:
    """Test TACServerConfig."""

    def test_defaults(self) -> None:
        config = TACServerConfig()
        assert config.host == "0.0.0.0"
        assert config.port == 8000
        assert config.conversation_webhook_path == "/webhook"
        assert config.twiml_path == "/twiml"
        assert config.cintel_webhook_path is None

    def test_custom_paths(self) -> None:
        config = TACServerConfig(
            host="127.0.0.1",
            port=3000,
            conversation_webhook_path="/conversations",
            twiml_path="/voice/twiml",
            cintel_webhook_path="/ci",
        )
        assert config.host == "127.0.0.1"
        assert config.port == 3000
        assert config.conversation_webhook_path == "/conversations"
        assert config.twiml_path == "/voice/twiml"
        assert config.cintel_webhook_path == "/ci"

    def test_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TWILIO_SERVER_HOST", "127.0.0.1")
        monkeypatch.setenv("TWILIO_SERVER_PORT", "3000")
        config = TACServerConfig.from_env()
        assert config.host == "127.0.0.1"
        assert config.port == 3000

    def test_from_env_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TWILIO_SERVER_HOST", raising=False)
        monkeypatch.delenv("TWILIO_SERVER_PORT", raising=False)
        config = TACServerConfig.from_env()
        assert config.host == "0.0.0.0"
        assert config.port == 8000


class TestTACConfigStudioHandoffFlowSid:
    """Test TACConfig studio_handoff_flow_sid field."""

    def test_studio_handoff_flow_sid_default_none(self) -> None:
        tac = TAC(get_test_config())
        assert tac.config.studio_handoff_flow_sid is None

    def test_studio_handoff_flow_sid_accepts_value(self) -> None:
        flow_sid = "FW" + "a" * 32
        tac = TAC({**get_test_config(), "studio_handoff_flow_sid": flow_sid})
        assert tac.config.studio_handoff_flow_sid == flow_sid


class TestVoiceUrlConfigValidationAtStartup:
    """TACFastAPIServer fails fast at construction if a voice channel is
    attached but no public URL is configured. Catches the misconfiguration
    before the first inbound call rather than returning a 500."""

    def test_raises_when_voice_channel_without_public_domain(self) -> None:
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        # Config without voice_public_domain
        cfg = {**get_test_config()}
        cfg.pop("voice_public_domain", None)
        tac = TAC(cfg)
        vc = VoiceChannel(tac)

        with pytest.raises(ValueError, match="voice_public_domain"):
            TACFastAPIServer(tac=tac, voice_channel=vc)

    def test_passes_when_voice_public_domain_set(self) -> None:
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())  # has voice_public_domain
        vc = VoiceChannel(tac)
        TACFastAPIServer(tac=tac, voice_channel=vc)  # no raise

    def test_passes_without_voice_channel(self) -> None:
        """No voice channel attached: validation skipped, server starts fine
        even without voice_public_domain."""
        from tac.server import TACFastAPIServer

        cfg = {**get_test_config()}
        cfg.pop("voice_public_domain", None)
        tac = TAC(cfg)
        TACFastAPIServer(tac=tac)  # no raise

    def test_raises_when_call_event_path_missing_leading_slash(self) -> None:
        """'hooks/calls' would build 'https://example.comhooks/calls/status'.

        TACConfig rejects it, before any server is built.
        """
        with pytest.raises(ValueError, match="must start with"):
            TAC({**get_test_config(), "voice_call_event_path": "hooks/calls"})

    def test_raises_when_derived_call_event_path_collides(self) -> None:
        """Checked on the derived /status path — why this collision is invisible."""
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC({**get_test_config(), "voice_call_event_path": "/hooks"})
        with pytest.raises(ValueError, match="collides with"):
            TACFastAPIServer(
                tac=tac,
                voice_channel=VoiceChannel(tac),
                config=TACServerConfig(twiml_path="/hooks/status"),
            )

    def test_leaves_preexisting_paths_alone(self) -> None:
        """Scoped to voice_call_event_path — configs that used to start still do."""
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC({**get_test_config(), "voice_action_path": "/twiml"})
        TACFastAPIServer(
            tac=tac,
            voice_channel=VoiceChannel(tac),
            config=TACServerConfig(twiml_path="/twiml"),
        )  # no raise — pre-existing collision, not this PR's business

    def test_allows_call_event_base_sharing_another_path(self) -> None:
        """Sharing a base is fine — the registered paths are /<base>/<kind>."""
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC({**get_test_config(), "voice_call_event_path": "/twiml"})
        TACFastAPIServer(
            tac=tac,
            voice_channel=VoiceChannel(tac),
            config=TACServerConfig(twiml_path="/twiml"),
        )  # no raise: /twiml vs /twiml/status, /twiml/amd, /twiml/recording


class TestMessagingChannelsValidationAtStartup:
    """A None entry in messaging_channels (e.g. a channel a caller only
    conditionally builds) must fail fast at construction, not surface later
    as an AttributeError deep in webhook dispatch."""

    def test_raises_when_messaging_channels_contains_none(self) -> None:
        from tac.channels.sms import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)

        with pytest.raises(TypeError, match="messaging_channels"):
            TACFastAPIServer(tac=tac, messaging_channels=[sms, None])  # type: ignore[list-item]

    def test_passes_with_no_none_entries(self) -> None:
        from tac.channels.sms import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        TACFastAPIServer(tac=tac, messaging_channels=[sms])  # no raise

    def test_passes_with_none_messaging_channels(self) -> None:
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        TACFastAPIServer(tac=tac, messaging_channels=None)  # no raise


class TestCallEventRoutes:
    """One route per Twilio callback; the route is the event discriminator."""

    @staticmethod
    def _server(tac: TAC, vc: object) -> object:
        from tac.server import TACFastAPIServer

        return TACFastAPIServer(tac=tac, config=TACServerConfig(), voice_channel=vc)  # type: ignore[arg-type]

    def _client(self, channel: object) -> object:
        from fastapi.testclient import TestClient

        server = self._server(channel.tac, channel)  # type: ignore[attr-defined]
        return TestClient(server.app)  # type: ignore[attr-defined]

    def test_all_three_routes_registered_at_configured_paths(self) -> None:
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC({**get_test_config(), "voice_call_event_path": "/hooks/calls"})
        server = TACFastAPIServer(
            tac=tac, config=TACServerConfig(), voice_channel=VoiceChannel(tac)
        )
        paths = {r.path for r in server.app.routes}  # type: ignore[attr-defined]
        assert {"/hooks/calls/status", "/hooks/calls/amd", "/hooks/calls/recording"} <= paths

    def test_routes_have_distinct_names(self) -> None:
        """Distinct endpoint names keep /docs readable (one summary per route)."""
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac, config=TACServerConfig(), voice_channel=VoiceChannel(tac)
        )
        names = [
            r.name  # type: ignore[attr-defined]
            for r in server.app.routes  # type: ignore[attr-defined]
            if getattr(r, "path", "").startswith("/twilio/call-events")
        ]
        assert len(names) == len(set(names)) == 3

    @pytest.mark.parametrize("kind", ["status", "amd", "recording"])
    def test_rejects_missing_signature(self, kind: str) -> None:
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        client = self._client(VoiceChannel(tac))
        resp = client.post(f"/twilio/call-events/{kind}")  # type: ignore[attr-defined]
        assert resp.status_code == 403

    @pytest.mark.parametrize(
        ("kind", "form", "attr", "expected"),
        [
            ("status", {"CallStatus": "no-answer"}, "call_status", "no-answer"),
            ("amd", {"AnsweredBy": "machine_start"}, "answered_by", "machine_start"),
            ("recording", {"RecordingStatus": "completed"}, "recording_status", "completed"),
        ],
    )
    def test_route_dispatches_to_its_own_handler(
        self, kind: str, form: dict[str, str], attr: str, expected: str
    ) -> None:
        """Pins each route to its own handler, not all three to one."""
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        channel = VoiceChannel(tac)
        received: dict[str, list[object]] = {"status": [], "amd": [], "recording": []}

        async def status_handler(event: object) -> None:
            received["status"].append(event)

        async def amd_handler(event: object) -> None:
            received["amd"].append(event)

        async def recording_handler(event: object) -> None:
            received["recording"].append(event)

        channel.on_call_status(status_handler)
        channel.on_amd(amd_handler)
        channel.on_recording(recording_handler)

        client = self._client(channel)
        path = f"/twilio/call-events/{kind}"
        form_data = {"CallSid": "CA1", "AccountSid": "ACtest123", **form}
        resp = client.post(  # type: ignore[attr-defined]
            path,
            data=form_data,
            headers={
                "X-Twilio-Signature": compute_signature(f"http://testserver{path}", form_data)
            },
        )

        assert resp.status_code == 200
        assert len(received[kind]) == 1
        assert getattr(received[kind][0], attr) == expected
        # Only the matching handler fired.
        assert all(not v for k, v in received.items() if k != kind)

    def test_returns_200_with_no_handler_registered(self) -> None:
        """Routes register unconditionally, so a stale config no-ops instead of 404ing."""
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        client = self._client(VoiceChannel(tac))
        form_data = {"CallSid": "CA1", "CallStatus": "completed"}
        path = "/twilio/call-events/status"
        resp = client.post(  # type: ignore[attr-defined]
            path,
            data=form_data,
            headers={
                "X-Twilio-Signature": compute_signature(f"http://testserver{path}", form_data)
            },
        )
        assert resp.status_code == 200

    def test_returns_400_when_handler_raises(self) -> None:
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        channel = VoiceChannel(tac)

        async def boom(event: object) -> None:
            raise RuntimeError("handler exploded")

        channel.on_amd(boom)
        client = self._client(channel)
        form_data = {"CallSid": "CA1", "AnsweredBy": "human"}
        path = "/twilio/call-events/amd"
        resp = client.post(  # type: ignore[attr-defined]
            path,
            data=form_data,
            headers={
                "X-Twilio-Signature": compute_signature(f"http://testserver{path}", form_data)
            },
        )
        assert resp.status_code == 400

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
    def test_logs_a_failing_callback_with_the_multi_tenant_message(
        self, path: str, handler: str, message: str
    ) -> None:
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        client = self._client(VoiceChannel(tac))
        form_data = {"CallSid": "CA1", "AccountSid": "ACtest123"}
        failing = AsyncMock(side_effect=RuntimeError("handler broke"))
        with _capture_tac_logs() as records, patch.object(VoiceChannel, handler, failing):
            resp = client.post(  # type: ignore[attr-defined]
                path,
                data=form_data,
                headers={
                    "X-Twilio-Signature": compute_signature(f"http://testserver{path}", form_data)
                },
            )
        assert resp.status_code == 400
        failed: Any = next(r for r in records if r.getMessage() == message)
        assert failed.error == "handler broke"

    def test_returns_400_when_call_sid_is_missing(self) -> None:
        """Better a 400 than handing the handler an empty SID to act on."""
        from tac.channels.voice import VoiceChannel

        tac = TAC(get_test_config())
        channel = VoiceChannel(tac)
        received = []

        async def handler(event: object) -> None:
            received.append(event)

        channel.on_amd(handler)
        client = self._client(channel)
        form_data = {"AnsweredBy": "machine_start"}
        path = "/twilio/call-events/amd"
        resp = client.post(  # type: ignore[attr-defined]
            path,
            data=form_data,
            headers={
                "X-Twilio-Signature": compute_signature(f"http://testserver{path}", form_data)
            },
        )

        assert resp.status_code == 400
        assert received == []


class TestWebSocketDisconnectError:
    """Test WebSocketDisconnectError."""

    def test_is_exception(self) -> None:
        err = WebSocketDisconnectError("test")
        assert isinstance(err, Exception)
        assert str(err) == "test"


class TestFastAPIWebSocketAdapter:
    """Test FastAPIWebSocketAdapter wraps FastAPI WebSocket correctly."""

    def test_import_and_register(self) -> None:
        from tac.server import FastAPIWebSocketAdapter

        assert FastAPIWebSocketAdapter is not None

    @pytest.mark.asyncio
    async def test_accept(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket
        from starlette.websockets import WebSocketState

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.application_state = WebSocketState.CONNECTING
        adapter = FastAPIWebSocketAdapter(mock_ws)
        await adapter.accept()
        mock_ws.accept.assert_called_once()

    @pytest.mark.asyncio
    async def test_accept_is_a_no_op_on_a_socket_the_server_accepted(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket
        from starlette.websockets import WebSocketState

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.application_state = WebSocketState.CONNECTED
        await FastAPIWebSocketAdapter(mock_ws).accept()
        mock_ws.accept.assert_not_called()

    @pytest.mark.asyncio
    async def test_receive_json(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.receive_json.return_value = {"type": "setup"}
        adapter = FastAPIWebSocketAdapter(mock_ws)
        result = await adapter.receive_json()
        assert result == {"type": "setup"}

    @pytest.mark.asyncio
    async def test_receive_json_disconnect(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket, WebSocketDisconnect

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.receive_json.side_effect = WebSocketDisconnect()
        adapter = FastAPIWebSocketAdapter(mock_ws)
        with pytest.raises(WebSocketDisconnectError):
            await adapter.receive_json()

    @pytest.mark.asyncio
    async def test_send_text(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        adapter = FastAPIWebSocketAdapter(mock_ws)
        await adapter.send_text("hello")
        mock_ws.send_text.assert_called_once_with("hello")

    @pytest.mark.asyncio
    async def test_send_text_disconnect(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket, WebSocketDisconnect

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        mock_ws.send_text.side_effect = WebSocketDisconnect()
        adapter = FastAPIWebSocketAdapter(mock_ws)
        with pytest.raises(WebSocketDisconnectError):
            await adapter.send_text("hello")

    @pytest.mark.asyncio
    async def test_close(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        adapter = FastAPIWebSocketAdapter(mock_ws)
        await adapter.close()
        mock_ws.close.assert_called_once()

    def test_isinstance_check(self) -> None:
        from unittest.mock import AsyncMock

        from fastapi import WebSocket

        from tac.server import FastAPIWebSocketAdapter

        mock_ws = AsyncMock(spec=WebSocket)
        adapter = FastAPIWebSocketAdapter(mock_ws)
        assert isinstance(adapter, WebSocketProtocol)


class TestTACFastAPIServer:
    """Test TACFastAPIServer route creation."""

    @pytest.mark.asyncio
    async def test_messaging_webhook_fanout(self) -> None:
        """Messaging webhook fans out to all configured channels with idempotency token."""
        import asyncio
        from unittest.mock import AsyncMock, patch

        from httpx import ASGITransport, AsyncClient

        from tac.channels import ChatChannel, SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        chat = ChatChannel(tac)

        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[sms, chat],
        )
        app = server.app

        with (
            patch.object(sms, "process_webhook", new_callable=AsyncMock) as mock_sms,
            patch.object(chat, "process_webhook", new_callable=AsyncMock) as mock_chat,
        ):
            raw_body = b'{"eventType": "COMMUNICATION_CREATED", "data": {}}'
            signed_url, signature = sign_json_webhook("http://test/webhook", raw_body)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    signed_url,
                    content=raw_body,
                    headers={
                        "content-type": "application/json",
                        "i-twilio-idempotency-token": "tok-123",
                        "X-Twilio-Signature": signature,
                    },
                )

            assert resp.status_code == 200
            # Yield control so fire-and-forget tasks (mocked, instant) complete
            await asyncio.sleep(0)

            mock_sms.assert_called_once()
            mock_chat.assert_called_once()
            # Both receive the same webhook data and idempotency token
            assert mock_sms.call_args[0][0] == {"eventType": "COMMUNICATION_CREATED", "data": {}}
            assert mock_sms.call_args[0][1] == "tok-123"
            assert mock_chat.call_args[0][1] == "tok-123"

    @pytest.mark.asyncio
    async def test_conversation_webhook_handles_channel_errors(self) -> None:
        """Webhook processing errors in one channel don't affect other channels."""
        import asyncio
        from unittest.mock import AsyncMock, patch

        from httpx import ASGITransport, AsyncClient

        from tac.channels import ChatChannel, SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        chat = ChatChannel(tac)

        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[sms, chat],
        )
        app = server.app

        # Make SMS channel raise an error
        with (
            patch.object(
                sms,
                "process_webhook",
                new_callable=AsyncMock,
                side_effect=Exception("SMS processing failed"),
            ) as mock_sms,
            patch.object(chat, "process_webhook", new_callable=AsyncMock) as mock_chat,
        ):
            raw_body = b'{"eventType": "COMMUNICATION_CREATED", "data": {}}'
            signed_url, signature = sign_json_webhook("http://test/webhook", raw_body)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    signed_url,
                    content=raw_body,
                    headers={
                        "content-type": "application/json",
                        "i-twilio-idempotency-token": "tok-456",
                        "X-Twilio-Signature": signature,
                    },
                )

            # Webhook should still return 200 (fire-and-forget pattern)
            assert resp.status_code == 200

            # Yield control so background tasks can run
            await asyncio.sleep(0)

            # Both channels should have been called despite SMS error
            mock_sms.assert_called_once()
            mock_chat.assert_called_once()

    @pytest.mark.asyncio
    async def test_logs_a_failing_channel_with_the_multi_tenant_message(self) -> None:
        import asyncio

        from httpx import ASGITransport, AsyncClient

        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        server = TACFastAPIServer(tac=tac, config=TACServerConfig(), messaging_channels=[sms])
        failing = AsyncMock(side_effect=RuntimeError("sms broke"))
        with _capture_tac_logs() as records, patch.object(sms, "process_webhook", failing):
            raw_body = b'{"eventType": "COMMUNICATION_CREATED", "data": {}}'
            signed_url, signature = sign_json_webhook("http://test/webhook", raw_body)
            transport = ASGITransport(app=server.app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post(
                    signed_url,
                    content=raw_body,
                    headers={"content-type": "application/json", "X-Twilio-Signature": signature},
                )
            await asyncio.sleep(0)
        failed: Any = next(r for r in records if r.getMessage() == "Webhook processing error")
        assert failed.channel == "sms"
        assert failed.error == "sms broke"

    def test_create_app_voice_only(self) -> None:
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        vc = VoiceChannel(tac)
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=vc,
        )
        app = server.app

        # Check that voice routes are registered
        route_paths = [r.path for r in app.routes if hasattr(r, "path")]
        assert "/twiml" in route_paths
        assert "/ws" in route_paths
        assert "/webhook" in route_paths  # conversation webhook path (all channels)

    def test_create_app_messaging_only(self) -> None:
        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[sms],
        )
        app = server.app

        route_paths = [r.path for r in app.routes if hasattr(r, "path")]
        assert "/webhook" in route_paths
        assert "/twiml" not in route_paths
        # Registered so an upgrade gets a 503, not a bare 403.
        assert "/ws" in route_paths

    def test_create_app_with_cintel(self) -> None:
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(cintel_webhook_path="/ci-webhook"),
        )
        app = server.app

        route_paths = [r.path for r in app.routes if hasattr(r, "path")]
        assert "/ci-webhook" in route_paths

    def test_create_app_custom_paths(self) -> None:
        """Custom server paths come from TACServerConfig (server-only paths)
        and TACConfig (voice paths, which are also consumed by the channel
        for URL construction)."""
        from tac.channels import SMSChannel
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(
            {
                **get_test_config(),
                "voice_websocket_path": "/voice/ws",
                "voice_action_path": "/voice/cleanup",
            }
        )
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(
                conversation_webhook_path="/conversations",
                twiml_path="/voice/twiml",
            ),
            voice_channel=VoiceChannel(tac),
            messaging_channels=[SMSChannel(tac)],
        )
        app = server.app

        route_paths = [r.path for r in app.routes if hasattr(r, "path")]
        assert "/conversations" in route_paths
        assert "/voice/twiml" in route_paths
        assert "/voice/ws" in route_paths
        assert "/voice/cleanup" in route_paths

    def test_custom_app_is_used(self) -> None:
        """User-supplied FastAPI instance is used directly and metadata preserved."""
        from fastapi import FastAPI

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        custom_app = FastAPI(title="My Custom Service", version="9.9.9")
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            app=custom_app,
        )
        assert server.app is custom_app
        assert server.app.title == "My Custom Service"
        assert server.app.version == "9.9.9"

    def test_custom_app_has_tac_routes(self) -> None:
        """TAC routes are registered onto a user-supplied app."""
        from fastapi import FastAPI

        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        custom_app = FastAPI()
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[SMSChannel(tac)],
            app=custom_app,
        )
        route_paths = [r.path for r in server.app.routes if hasattr(r, "path")]
        assert "/webhook" in route_paths

    def test_default_app_created(self) -> None:
        """Default FastAPI app is created with TAC Server title when no app is passed."""
        from fastapi import FastAPI

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
        )
        assert isinstance(server.app, FastAPI)
        assert server.app.title == "TAC Server"

    @pytest.mark.asyncio
    async def test_can_add_custom_route_post_construction(self) -> None:
        """Users can add routes to server.app after construction."""
        from httpx import ASGITransport, AsyncClient

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
        )

        @server.app.get("/health")
        async def health() -> dict:
            return {"status": "ok"}

        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    @pytest.mark.asyncio
    async def test_can_add_middleware_post_construction(self) -> None:
        """Users can add middleware to server.app after construction."""
        from httpx import ASGITransport, AsyncClient
        from starlette.middleware.base import BaseHTTPMiddleware

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
        )

        class HeaderMiddleware(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):  # type: ignore[no-untyped-def]
                resp = await call_next(request)
                resp.headers["X-Test"] = "yes"
                return resp

        server.app.add_middleware(HeaderMiddleware)

        @server.app.get("/ping")
        async def ping() -> dict:
            return {"ok": True}

        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/ping")
        assert resp.headers.get("X-Test") == "yes"

    @pytest.mark.asyncio
    async def test_can_add_exception_handler(self) -> None:
        """Users can register exception handlers on server.app."""
        from fastapi import Request
        from fastapi.responses import JSONResponse
        from httpx import ASGITransport, AsyncClient

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
        )

        class MyError(Exception):
            pass

        @server.app.exception_handler(MyError)
        async def handler(request: Request, exc: MyError) -> JSONResponse:
            return JSONResponse({"handled": True}, status_code=418)

        @server.app.get("/boom")
        async def boom() -> None:
            raise MyError()

        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/boom")
        assert resp.status_code == 418
        assert resp.json() == {"handled": True}

    def test_routes_registered_exactly_once(self) -> None:
        """Routes are not double-registered after refactor to eager registration."""
        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[SMSChannel(tac)],
        )
        route_paths = [r.path for r in server.app.routes if hasattr(r, "path")]
        assert route_paths.count("/webhook") == 1


class TestTwiMLConnectAction:
    """TwiML <Connect action=...> routes to Studio when the Flow SID is configured."""

    def _build_server(self, **tac_overrides: object) -> object:
        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC({**get_test_config(), **tac_overrides})
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac),
        )
        return TestClient(server.app)

    def _twiml_signature(self) -> str:
        """Compute signature for form-encoded POST to /twiml with empty body."""
        return compute_signature("http://testserver/twiml")

    def test_connect_action_uses_studio_webhook_when_flow_sid_set(self) -> None:
        flow_sid = "FW" + "a" * 32
        client = self._build_server(studio_handoff_flow_sid=flow_sid)
        resp = client.post(  # type: ignore[attr-defined]
            "/twiml",
            headers={
                "X-Twilio-Signature": self._twiml_signature(),
                "content-type": "application/x-www-form-urlencoded",
            },
        )

        assert resp.status_code == 200
        expected = (
            f'action="https://webhooks.twilio.com/v1/Accounts/ACtest123'
            f'/Flows/{flow_sid}?Trigger=incomingCall"'
        )
        assert expected in resp.text

    def test_connect_action_uses_cleanup_url_when_no_handoff_flow(self) -> None:
        """Without Studio handoff, action_url falls back to the server's
        session-cleanup URL — no-op in orchestrated mode, drives cleanup in
        relay-only mode."""
        client = self._build_server()  # no studio_handoff_flow_sid
        resp = client.post(  # type: ignore[attr-defined]
            "/twiml",
            headers={
                "X-Twilio-Signature": self._twiml_signature(),
                "content-type": "application/x-www-form-urlencoded",
            },
        )

        assert resp.status_code == 200
        assert 'action="https://test.ngrok.io/conversation-relay-callback"' in resp.text


class TestSignatureValidation:
    """Test that webhook signature validation is enforced on all TAC routes."""

    @pytest.mark.asyncio
    async def test_webhook_rejects_missing_signature(self) -> None:
        from httpx import ASGITransport, AsyncClient

        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[SMSChannel(tac)],
        )
        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/webhook", json={"eventType": "test"})
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_webhook_rejects_invalid_signature(self) -> None:
        from httpx import ASGITransport, AsyncClient

        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[SMSChannel(tac)],
        )
        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/webhook",
                json={"eventType": "test"},
                headers={"X-Twilio-Signature": "invalid"},
            )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_webhook_accepts_valid_signature(self) -> None:
        from unittest.mock import AsyncMock, patch

        from httpx import ASGITransport, AsyncClient

        from tac.channels import SMSChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        sms = SMSChannel(tac)
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            messaging_channels=[sms],
        )
        with patch.object(sms, "process_webhook", new_callable=AsyncMock):
            raw_body = b'{"eventType": "test"}'
            signed_url, signature = sign_json_webhook("http://test/webhook", raw_body)
            transport = ASGITransport(app=server.app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    signed_url,
                    content=raw_body,
                    headers={
                        "content-type": "application/json",
                        "X-Twilio-Signature": signature,
                    },
                )
        assert resp.status_code == 200

    def test_twiml_rejects_missing_signature(self) -> None:
        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac),
        )
        client = TestClient(server.app)
        resp = client.post("/twiml")
        assert resp.status_code == 403

    def test_conversation_relay_callback_rejects_missing_signature(self) -> None:
        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac),
        )
        client = TestClient(server.app)
        resp = client.post("/conversation-relay-callback")
        assert resp.status_code == 403

    def test_conversation_relay_callback_accepts_valid_signature(self) -> None:
        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac),
        )
        client = TestClient(server.app)
        form_data = {
            "AccountSid": "ACtest123",
            "CallSid": "CA123",
            "CallStatus": "completed",
            "From": "+15551234567",
            "To": "+15559876543",
            "Direction": "inbound",
        }
        signature = compute_signature("http://testserver/conversation-relay-callback", form_data)
        resp = client.post(
            "/conversation-relay-callback",
            data=form_data,
            headers={"X-Twilio-Signature": signature},
        )
        assert resp.status_code == 200

    def test_twiml_accepts_valid_form_signature(self) -> None:
        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac),
        )
        client = TestClient(server.app)
        form_data = {"CallSid": "CA123", "From": "+15551234567"}
        signature = compute_signature("http://testserver/twiml", form_data)
        resp = client.post(
            "/twiml",
            data=form_data,
            headers={"X-Twilio-Signature": signature},
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_cintel_webhook_rejects_missing_signature(self) -> None:
        from httpx import ASGITransport, AsyncClient

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(cintel_webhook_path="/ci-webhook"),
        )
        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/ci-webhook", json={"event": "test"})
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_cintel_webhook_returns_400_when_conversation_intelligence_is_off(self) -> None:
        response = await self._post_signed_cintel(TAC(get_test_config()))
        assert response.status_code == 400
        assert response.json()["error"] == "Conversation Intelligence is not enabled"

    @pytest.mark.asyncio
    async def test_cintel_webhook_returns_500_without_the_error_message_when_it_throws(
        self,
    ) -> None:
        from unittest.mock import AsyncMock, patch

        tac = TAC(get_test_config())
        tac.ci_processor = object()  # type: ignore[assignment]
        failing = AsyncMock(side_effect=RuntimeError("secret detail"))
        with patch.object(TAC, "process_cintel_event", failing):
            response = await self._post_signed_cintel(tac)
        assert response.status_code == 500
        assert response.json() == {"error": "Internal server error"}

    @pytest.mark.asyncio
    async def test_cintel_webhook_skips_a_leading_byte_order_mark(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        tac = TAC(get_test_config())
        tac.ci_processor = object()  # type: ignore[assignment]
        process = AsyncMock(return_value=MagicMock(model_dump=lambda: {"status": "ok"}))
        with patch.object(TAC, "process_cintel_event", process):
            response = await self._post_signed_cintel(
                tac, "\ufeff".encode() + b'{"accountId": "ACtest123"}'
            )
        assert response.status_code == 200
        process.assert_awaited_once_with({"accountId": "ACtest123"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    async def test_cintel_webhook_treats_nan_and_infinity_as_invalid_json(
        self, constant: str
    ) -> None:
        from unittest.mock import AsyncMock, patch

        tac = TAC(get_test_config())
        tac.ci_processor = object()  # type: ignore[assignment]
        process = AsyncMock()
        with patch.object(TAC, "process_cintel_event", process):
            response = await self._post_signed_cintel(tac, f'{{"a": {constant}}}'.encode())
        assert response.status_code == 500
        process.assert_not_awaited()

    async def _post_signed_cintel(
        self, tac: TAC, raw: bytes = b'{"accountId": "ACtest123"}'
    ) -> Any:
        from httpx import ASGITransport, AsyncClient

        from tac.server import TACFastAPIServer

        server = TACFastAPIServer(tac=tac, config=TACServerConfig(cintel_webhook_path="/ci"))
        signed_url, signature = sign_json_webhook("http://test/ci", raw)
        async with AsyncClient(
            transport=ASGITransport(app=server.app), base_url="http://test"
        ) as c:
            return await c.post(
                signed_url,
                content=raw,
                headers={"content-type": "application/json", "X-Twilio-Signature": signature},
            )

    @pytest.mark.asyncio
    async def test_custom_routes_not_affected(self) -> None:
        from httpx import ASGITransport, AsyncClient

        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
        )

        @server.app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        transport = ASGITransport(app=server.app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_websocket_accepts_valid_signature(self) -> None:
        from fastapi import Depends, FastAPI, WebSocket
        from fastapi.testclient import TestClient

        from tac.server.signature_validation import build_websocket_signature_dependency

        app = FastAPI()
        ws_sig = build_websocket_signature_dependency(AUTH_TOKEN)
        connected = False

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket, _: None = Depends(ws_sig)) -> None:
            nonlocal connected
            await websocket.accept()
            connected = True
            await websocket.close()

        signature = compute_signature("ws://testserver/ws")
        client = TestClient(app)
        with client.websocket_connect("/ws", headers={"x-twilio-signature": signature}):
            pass
        assert connected

    def _voice_server(self, *, voice: bool = True) -> Any:
        from tac.channels.voice import VoiceChannel
        from tac.server import TACFastAPIServer

        tac = TAC(get_test_config())
        return TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=VoiceChannel(tac) if voice else None,
        )

    def test_websocket_rejects_missing_signature(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server().app)
        with pytest.raises(WebSocketDenialResponse) as refused:
            with client.websocket_connect("/ws"):
                pass
        assert refused.value.status_code == 403
        assert refused.value.json() == {"error": "Invalid webhook signature"}

    def test_websocket_rejects_invalid_signature(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server().app)
        with pytest.raises(WebSocketDenialResponse) as refused:
            with client.websocket_connect("/ws", headers={"X-Twilio-Signature": "invalid"}):
                pass
        assert refused.value.status_code == 403
        assert refused.value.json() == {"error": "Invalid webhook signature"}

    def test_websocket_refused_with_503_when_no_voice_channel_is_registered(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server(voice=False).app)
        signature = compute_signature("ws://testserver/ws")
        with pytest.raises(WebSocketDenialResponse) as refused:
            with client.websocket_connect("/ws", headers={"x-twilio-signature": signature}):
                pass
        assert refused.value.status_code == 503
        assert refused.value.json() == {"error": "Service unavailable"}

    def test_websocket_with_a_bad_signature_is_refused_before_the_no_voice_channel_check(
        self,
    ) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server(voice=False).app)
        with pytest.raises(WebSocketDenialResponse) as refused:
            with client.websocket_connect("/ws", headers={"x-twilio-signature": "invalid"}):
                pass
        assert refused.value.status_code == 403

    def test_websocket_without_a_host_is_refused_with_403(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server().app)
        headers = {"host": "", "x-twilio-signature": compute_signature("ws://testserver/ws")}
        with _capture_tac_logs() as records, pytest.raises(WebSocketDenialResponse) as refused:
            with client.websocket_connect("/ws", headers=headers):
                pass
        assert refused.value.status_code == 403
        assert refused.value.json() == {"error": "Invalid webhook signature"}
        assert "WebSocket connection rejected: missing host header" in [
            r.getMessage() for r in records
        ]

    def test_websocket_check_that_throws_is_logged_and_refused_with_500(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.testclient import WebSocketDenialResponse

        client = TestClient(self._voice_server().app)
        headers = {"x-twilio-signature": compute_signature("ws://testserver/ws")}
        with (
            patch(
                "tac.server.signature_validation.signature_matches",
                side_effect=RuntimeError("secret detail"),
            ),
            _capture_tac_logs() as records,
            pytest.raises(WebSocketDenialResponse) as refused,
        ):
            with client.websocket_connect("/ws", headers=headers):
                pass
        assert refused.value.status_code == 500
        assert refused.value.json() == {"error": "Internal server error"}
        assert "secret detail" not in refused.value.text
        assert "WebSocket connection failed" in [r.getMessage() for r in records]

    @pytest.mark.asyncio
    async def test_websocket_refused_with_403_on_a_real_server(self) -> None:
        from tests.real_server import handshake, running

        server = self._voice_server()
        async with running(server.app) as port:
            status, body = await handshake(port, "/ws", {"X-Twilio-Signature": "invalid"})
        assert status == 403
        assert body == b'{"error":"Invalid webhook signature"}'

    def test_websocket_falls_back_to_a_bare_close_without_the_denial_extension(self) -> None:
        from fastapi.testclient import TestClient
        from starlette.types import Receive, Scope, Send
        from starlette.websockets import WebSocketDisconnect

        app = self._voice_server().app

        async def without_extension(scope: Scope, receive: Receive, send: Send) -> None:
            await app({**scope, "extensions": {}}, receive, send)

        with pytest.raises(WebSocketDisconnect) as closed:
            with TestClient(without_extension).websocket_connect("/ws"):
                pass
        assert closed.value.code == 1008


class TestTwiMLCustomizerEndToEnd:
    """Smoke test: server parses Twilio form and channel customizer shapes TwiML."""

    def test_customizer_on_voice_channel_receives_parsed_context_and_overrides_twiml(
        self,
    ) -> None:
        from unittest.mock import AsyncMock, patch

        from fastapi.testclient import TestClient

        from tac.channels.voice import VoiceChannel
        from tac.models.voice import TwiMLRequest, VoiceTwiMLOptionsConversationRelay
        from tac.server import TACFastAPIServer

        captured: dict[str, TwiMLRequest] = {}

        async def customizer(ctx: TwiMLRequest) -> VoiceTwiMLOptionsConversationRelay:
            captured["ctx"] = ctx
            return VoiceTwiMLOptionsConversationRelay(voice="en-US-Journey-D", language="en-US")

        tac = TAC(get_test_config())
        vc = VoiceChannel(tac)

        vc.on_inbound_call_twiml(customizer)
        server = TACFastAPIServer(
            tac=tac,
            config=TACServerConfig(),
            voice_channel=vc,
        )
        client = TestClient(server.app)
        form_data = {
            "From": "+14155551234",
            "To": "+15551234567",
            "CallerCountry": "US",
            "ApiVersion": "2010-04-01",
        }
        signature = compute_signature("http://testserver/twiml", form_data)
        # POST /twiml pre-creates the voice conversation.
        with patch.object(
            tac.conversation_orchestrator_client,
            "create_or_reuse_conversation",
            AsyncMock(side_effect=RuntimeError("pre-create not mocked in this test")),
        ):
            resp = client.post(
                "/twiml",
                data=form_data,
                headers={"X-Twilio-Signature": signature},
            )
        assert resp.status_code == 200
        ctx = captured["ctx"]
        assert ctx.from_number == "+14155551234"
        assert ctx.caller_country == "US"
        assert ctx.extra == {"ApiVersion": "2010-04-01"}
        body = resp.text
        assert 'voice="en-US-Journey-D"' in body
        assert 'language="en-US"' in body
        assert 'url="wss://test.ngrok.io/ws"' in body
