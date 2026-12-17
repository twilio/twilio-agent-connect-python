"""Tests for ``create_tac_instance_cache``."""

import asyncio
import concurrent.futures
import logging
import math
import threading
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from tac import TAC, TACConfig
from tac.channels.voice import VoiceChannel
from tac.core.instance_cache import (
    TACConfigurationResult,
    TACInstanceCache,
    TACInstanceCacheWarmFailure,
    create_tac_instance_cache,
)
from tac.core.logging import _log_context

SID_A = "AC" + "a" * 32
SID_B = "AC" + "b" * 32
SID_C = "AC" + "c" * 32
SID_UNKNOWN = "AC" + "f" * 32


def base_config(**overrides: object) -> dict[str, Any]:
    config: dict[str, Any] = {
        "auth_token": "token",
        "api_key": "SKkey",
        "api_secret": "secret",
        "phone_number": "+15555550100",
        "voice_public_domain": "agents.example.com",
    }
    config.update(overrides)
    return config


def wrapped(config: Any) -> TACConfigurationResult[None]:
    return TACConfigurationResult(config=config)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeClock]:
    fake = FakeClock()
    monkeypatch.setattr("tac.core.tac._monotonic", fake)
    monkeypatch.setattr("tac.core.instance_cache._monotonic", fake)
    yield fake


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backoff waits are exact unless a test asks for jitter."""
    monkeypatch.setattr("tac.core.instance_cache._random", lambda: 1.0)


class Tenants:
    """A resolver over a dict of tenants that counts its calls."""

    def __init__(self, sids: tuple[str, ...] = (SID_A, SID_B, SID_C)) -> None:
        self.table: dict[str, dict[str, Any]] = {
            sid: base_config(auth_token=f"token-{sid[-1]}") for sid in sids
        }
        self.calls: list[str] = []
        self.fail: dict[str, Exception] = {}
        self.gate: asyncio.Event | None = None

    async def resolve(self, account_sid: str) -> TACConfigurationResult[str] | None:
        self.calls.append(account_sid)
        if self.gate is not None:
            await self.gate.wait()
        if account_sid in self.fail:
            raise self.fail[account_sid]
        config = self.table.get(account_sid)
        if config is None:
            return None
        return TACConfigurationResult(config=config, context=f"ctx-{account_sid[-1]}")


class Configured:
    def __init__(self) -> None:
        self.calls: list[tuple[TAC, str, Any]] = []

    def __call__(self, tac: TAC, account_sid: str, context: Any) -> None:
        self.calls.append((tac, account_sid, context))


def make_cache(
    tenants: Tenants | None = None, configure: Any = None, **options: Any
) -> tuple[TACInstanceCache[str], Tenants, Configured]:
    tenants = tenants or Tenants()
    configured = Configured()
    cache = create_tac_instance_cache(
        get_tac_configuration_for_account_sid=tenants.resolve,
        configure_tac_instance=configure or configured,
        **options,
    )
    return cache, tenants, configured


def register_voice(tac: TAC, sid: str, ctx: object) -> None:
    tac.register_channel(VoiceChannel(tac))


async def get(cache: TACInstanceCache[Any], sid: str) -> TAC:
    tac = await cache.get_tac(sid)
    assert tac is not None
    return tac


async def get_verified(
    cache: TACInstanceCache[Any], sid: str, verify: Callable[[str], bool]
) -> TAC:
    tac = await cache.get_tac(sid, verify)
    assert tac is not None
    return tac


# --------------------------------------------------------------------------- building


class TestBuilding:
    @pytest.mark.asyncio
    async def test_builds_a_tac_and_passes_the_context_to_configure(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        tac = await get(cache, SID_A)
        assert tac.config.account_sid == SID_A
        assert tac.config.auth_token == "token-a"
        assert configured.calls == [(tac, SID_A, "ctx-a")]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_turns_on_account_sid_tagging(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        tac = await get(cache, SID_A)
        assert tac.config._tag_callback_url("wss://agents.example.com/ws") == (
            f"wss://agents.example.com/ws?accountSid={SID_A}"
        )
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_accepts_a_tac_config_instance(self, clock: Any) -> None:
        app_config = TACConfig(account_sid=SID_A, **base_config())

        async def resolve(sid: str) -> TACConfigurationResult[None]:
            return TACConfigurationResult(config=app_config, context=None)

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=resolve,
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        tac = await get(cache, SID_A)
        assert "accountSid=" in tac.config._tag_callback_url("wss://agents.example.com/ws")
        assert "accountSid=" not in app_config._tag_callback_url("wss://agents.example.com/ws")
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_accepts_a_result_with_no_context(self, clock: Any) -> None:
        contexts: list[object] = []
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped(base_config()),
            configure_tac_instance=lambda tac, sid, ctx: contexts.append(ctx),
        )
        await get(cache, SID_A)
        assert contexts == [None]
        await cache.shutdown()

    def test_a_result_without_context_needs_a_context_type_that_allows_none(
        self, tmp_path: Any
    ) -> None:
        mypy_api = pytest.importorskip("mypy.api")
        source = tmp_path / "resolvers.py"
        source.write_text(
            "from tac import TACConfigurationResult\n"
            "class Tenant: ...\n"
            "def ok_none() -> TACConfigurationResult[None]:\n"
            "    return TACConfigurationResult(config={})\n"
            "def ok_optional() -> TACConfigurationResult[Tenant | None]:\n"
            "    return TACConfigurationResult(config={})\n"
            "def ok_given() -> TACConfigurationResult[Tenant]:\n"
            "    return TACConfigurationResult(config={}, context=Tenant())\n"
            "def missing() -> TACConfigurationResult[Tenant]:\n"
            "    return TACConfigurationResult(config={})\n"
        )
        stdout, _, status = mypy_api.run(
            ["--no-incremental", "--no-error-summary", "--config-file=", str(source)]
        )
        errors = [line for line in stdout.splitlines() if ": error:" in line]
        assert status == 1 and len(errors) == 1 and "resolvers.py:10:" in errors[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "result",
        [
            base_config(),
            TACConfig(account_sid=SID_A, **base_config()),
            False,
            0,
            "",
            TACConfigurationResult(config="not a config"),
            TACConfigurationResult(config=[]),
        ],
        ids=[
            "mapping",
            "tac-config",
            "false",
            "zero",
            "empty-string",
            "wrapper-bad-config",
            "wrapper-list-config",
        ],
    )
    async def test_rejects_a_bare_config(self, clock: Any, result: Any) -> None:
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: result,
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        with pytest.raises(TypeError) as raised:
            await cache.get_tac(SID_A)
        assert str(raised.value) == (
            "Tenant resolver must return a result with a config, "
            "or nothing for an account that is not a tenant"
        )
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_accepts_sync_resolver_and_async_configure(self, clock: Any) -> None:
        order: list[str] = []

        async def configure(tac: TAC, sid: str, ctx: object) -> None:
            await asyncio.sleep(0)
            order.append("configured")

        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: TACConfigurationResult(
                config=base_config(), context="c"
            ),
            configure_tac_instance=configure,
        )
        await get(cache, SID_A)
        order.append("returned")
        assert order == ["configured", "returned"]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_rejects_a_config_that_names_another_account(self, clock: Any) -> None:
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped(
                base_config(account_sid=SID_B)
            ),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        with pytest.raises(ValueError) as raised:
            await cache.get_tac(SID_A)
        assert str(raised.value) == (
            f"Tenant resolver returned a config for {SID_B} when asked for {SID_A}"
        )
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_rejects_an_invalid_config(self, clock: Any) -> None:
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped({"auth_token": "only"}),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        with pytest.raises(ValueError, match="Invalid configuration"):
            await cache.get_tac(SID_A)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_invalid_config_error_leaves_out_the_config_values(self, clock: Any) -> None:
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped({"auth_token": "token-a"}),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        with pytest.raises(ValueError, match="Invalid configuration") as raised:
            await cache.get_tac(SID_A)
        assert "token-a" not in str(raised.value)
        assert "api_key" in str(raised.value)
        assert raised.value.__cause__ is None
        assert raised.value.__suppress_context__
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_builds_the_tac_off_the_event_loop(self, clock: Any) -> None:
        loop_thread = threading.current_thread()
        threads: list[threading.Thread] = []

        def record(self: object, configuration_id: str) -> Any:
            threads.append(threading.current_thread())
            from tac.models.conversation import ConversationConfiguration

            return ConversationConfiguration(
                id=configuration_id,
                memory_store_id="MGtest",
                display_name="t",
                description="t",
                conversation_grouping_type="GROUP_BY_PARTICIPANT_ADDRESSES_AND_CHANNEL_TYPE",
            )

        tenants = Tenants()
        tenants.table[SID_A]["conversation_configuration_id"] = (
            "conv_configuration_a0000000000000000000000000"
        )
        cache, _, _ = make_cache(tenants)
        with patch("tac.context.conversation.ConversationClient.get_configuration", record):
            await get(cache, SID_A)
        assert threads and threads[0] is not loop_thread
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_tags_log_records_during_the_build_with_the_account_sid(self, clock: Any) -> None:
        seen: list[dict[str, object]] = []
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped(base_config()),
            configure_tac_instance=lambda tac, sid, ctx: seen.append(_log_context.get()),
        )
        await get(cache, SID_A)
        assert seen == [{"account_sid": SID_A}]
        assert _log_context.get() == {}
        await cache.shutdown()


# --------------------------------------------------------------------------- caching


class TestCaching:
    @pytest.mark.asyncio
    async def test_returns_the_cached_tac_without_resolving_again(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        first = await get(cache, SID_A)
        assert await get(cache, SID_A) is first
        assert tenants.calls == [SID_A]
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_shares_one_build_between_concurrent_first_requests(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        tenants.gate = asyncio.Event()
        waiters = [asyncio.create_task(cache.get_tac(SID_A)) for _ in range(5)]
        await asyncio.sleep(0)
        tenants.gate.set()
        results = await asyncio.gather(*waiters)
        assert all(tac is results[0] for tac in results)
        assert tenants.calls == [SID_A]
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_keeps_tenants_apart(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        a, b = await get(cache, SID_A), await get(cache, SID_B)
        assert a is not b
        assert (a.config.auth_token, b.config.auth_token) == ("token-a", "token-b")
        assert cache.size == 2
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_cancelled_waiter_does_not_cancel_the_shared_build(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        first = asyncio.create_task(cache.get_tac(SID_A))
        second = asyncio.create_task(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        first.cancel()
        tenants.gate.set()
        assert (await second) is not None
        assert cache.size == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_request_joins_a_lookup_whose_waiters_were_cancelled(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        tenants.gate = asyncio.Event()
        cancelled = asyncio.ensure_future(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        joined = asyncio.ensure_future(get(cache, SID_A))
        await asyncio.sleep(0)
        tenants.gate.set()
        await joined
        assert tenants.calls == [SID_A]
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_drops_a_finished_lookup_whose_waiters_were_cancelled(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        tenants.gate = asyncio.Event()
        cancelled = asyncio.ensure_future(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        tenants.gate.set()
        for _ in range(5):
            await asyncio.sleep(0)
        assert cache._slots == {}
        await get(cache, SID_A)
        assert len(configured.calls) == 1
        await cache.shutdown()

    @staticmethod
    def gated_lookups(gates: list[asyncio.Event]) -> Any:
        """A resolver whose nth call waits on the nth gate."""
        calls = 0

        async def resolve(account_sid: str) -> TACConfigurationResult[None]:
            nonlocal calls
            gate = gates[calls]
            calls += 1
            await gate.wait()
            return wrapped(base_config())

        return resolve

    @staticmethod
    async def get_after_lookup_ends(cache: TACInstanceCache[Any], gate: asyncio.Event) -> TAC:
        """Request the TAC after the shared lookup ends but before its waiter resumes."""
        await gate.wait()
        await asyncio.sleep(0)
        return await get(cache, SID_A)

    @pytest.mark.asyncio
    async def test_a_request_arriving_as_the_lookup_ends_joins_the_build(self, clock: Any) -> None:
        gates = [asyncio.Event(), asyncio.Event()]
        gates[1].set()
        configured = Configured()
        cache = create_tac_instance_cache(self.gated_lookups(gates), configured)
        first = asyncio.ensure_future(get(cache, SID_A))
        await asyncio.sleep(0)
        second = asyncio.ensure_future(self.get_after_lookup_ends(cache, gates[0]))
        await asyncio.sleep(0)
        gates[0].set()
        assert await first is await second
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_request_arriving_as_the_lookup_ends_reuses_the_built_tac(
        self, clock: Any
    ) -> None:
        gates = [asyncio.Event(), asyncio.Event()]
        configured = Configured()
        cache = create_tac_instance_cache(self.gated_lookups(gates), configured)
        first = asyncio.ensure_future(get(cache, SID_A))
        await asyncio.sleep(0)
        second = asyncio.ensure_future(self.get_after_lookup_ends(cache, gates[0]))
        await asyncio.sleep(0)
        gates[0].set()
        built = await first
        gates[1].set()
        assert await second is built
        assert len(configured.calls) == 1
        assert cache.size == 1
        await cache.shutdown()


# --------------------------------------------------------------------------- unknown accounts


class TestSignatureCheck:
    @pytest.mark.asyncio
    async def test_checks_the_tenants_auth_token_before_building(self, clock: Any) -> None:
        cache, _, configured = make_cache()
        seen: list[str] = []

        def verify(auth_token: str) -> bool:
            seen.append(auth_token)
            return True

        await get_verified(cache, SID_A, verify)
        assert seen == ["token-a"]
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_checks_the_auth_token_of_a_tac_config(self, clock: Any) -> None:
        config = TACConfig(**base_config(account_sid=SID_A, auth_token="token-a"))
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: wrapped(config),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        seen: list[str] = []
        assert await cache.get_tac(SID_A, lambda token: seen.append(token) or False) is None
        await get_verified(cache, SID_A, lambda token: token == "token-a")
        assert seen == ["token-a"]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_builds_nothing_for_a_rejected_request(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        assert await cache.get_tac(SID_A, lambda token: False) is None
        assert configured.calls == [] and cache.size == 0
        # Not remembered as unknown: a signed request still gets the TAC.
        await get_verified(cache, SID_A, lambda token: True)
        assert tenants.calls == [SID_A, SID_A]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_forged_request_does_not_fail_a_real_one_sharing_the_lookup(
        self, clock: Any
    ) -> None:
        cache, tenants, configured = make_cache()
        tenants.gate = asyncio.Event()
        forged = asyncio.ensure_future(cache.get_tac(SID_A, lambda token: False))
        real = asyncio.ensure_future(cache.get_tac(SID_A, lambda token: True))
        await asyncio.sleep(0)
        tenants.gate.set()
        assert await forged is None
        assert await real is not None
        assert tenants.calls == [SID_A]
        assert len(configured.calls) == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_failed_lookup_for_a_checked_request_does_not_back_off(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache()
        tenants.fail[SID_A] = RuntimeError("throttled")
        with pytest.raises(RuntimeError, match="throttled"):
            await cache.get_tac(SID_A, lambda token: False)
        del tenants.fail[SID_A]
        await get_verified(cache, SID_A, lambda token: True)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_failed_lookup_backs_off_when_a_trusted_call_shares_it(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        tenants.fail[SID_A] = RuntimeError("down")
        checked = asyncio.ensure_future(cache.get_tac(SID_A, lambda token: True))
        trusted = asyncio.ensure_future(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        tenants.gate.set()
        for request in (checked, trusted):
            with pytest.raises(RuntimeError, match="down"):
                await request
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A, lambda token: True)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_checks_requests_that_arrive_during_the_build(self, clock: Any) -> None:
        started = asyncio.Event()
        finish = asyncio.Event()

        async def configure(tac: TAC, sid: str, ctx: object) -> None:
            started.set()
            await finish.wait()

        cache, tenants, _ = make_cache(configure=configure)
        real = asyncio.ensure_future(cache.get_tac(SID_A, lambda token: True))
        await started.wait()
        assert await cache.get_tac(SID_A, lambda token: False) is None
        finish.set()
        assert await real is not None
        assert tenants.calls == [SID_A]
        await cache.shutdown()


class TestUnknownAccounts:
    @pytest.mark.asyncio
    async def test_returns_none_for_an_unknown_account(self, clock: Any) -> None:
        cache, _, configured = make_cache()
        assert await cache.get_tac(SID_UNKNOWN) is None
        assert configured.calls == []
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_remembers_an_unknown_account_for_the_ttl(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(unknown_account_ttl_seconds=60)
        await cache.get_tac(SID_UNKNOWN)
        clock.advance(59)
        await cache.get_tac(SID_UNKNOWN)
        assert tenants.calls == [SID_UNKNOWN]
        clock.advance(1)
        await cache.get_tac(SID_UNKNOWN)
        assert tenants.calls == [SID_UNKNOWN, SID_UNKNOWN]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_shares_one_lookup_between_concurrent_requests(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        results = await asyncio.gather(*(cache.get_tac(SID_UNKNOWN) for _ in range(3)))
        assert results == [None, None, None]
        assert tenants.calls == [SID_UNKNOWN]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_picks_up_a_new_tenant_after_invalidate(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        assert await cache.get_tac(SID_UNKNOWN) is None
        tenants.table[SID_UNKNOWN] = base_config()
        cache.invalidate(SID_UNKNOWN)
        assert await cache.get_tac(SID_UNKNOWN) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_forgets_the_oldest_unknown_account_past_10000(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        sids = [f"AC{n:032x}" for n in range(10_001)]
        for sid in sids:
            await cache.get_tac(sid)
        assert len(tenants.calls) == 10_001
        await cache.get_tac(sids[-1])
        assert len(tenants.calls) == 10_001
        await cache.get_tac(sids[0])
        assert len(tenants.calls) == 10_002
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_does_not_count_unknown_accounts_toward_max_tenants(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        a = await get(cache, SID_A)
        await cache.get_tac(SID_UNKNOWN)
        assert cache.size == 1
        assert await get(cache, SID_A) is a
        await cache.shutdown()


# --------------------------------------------------------------------------- build failures


class TestBuildFailures:
    @pytest.mark.asyncio
    async def test_raises_and_backs_off_before_retrying(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("db down")
        with pytest.raises(RuntimeError, match="db down"):
            await cache.get_tac(SID_A)
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        assert tenants.calls == [SID_A]
        del tenants.fail[SID_A]
        clock.advance(1)
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_the_backoff_error_names_the_account_and_the_wait_in_ms(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("db down")
        with pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        clock.advance(0.25)
        with pytest.raises(RuntimeError) as raised:
            await cache.get_tac(SID_A)
        assert str(raised.value) == (
            f"TAC build for {SID_A} failed recently; backing off for 750 ms"
        )
        from tac.core.instance_cache import _TACBuildBackoffError

        assert isinstance(raised.value, _TACBuildBackoffError)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_logs_a_failed_build_with_its_error_message_and_wait_ms(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=2, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("lookup failed for person@example.com")
        with _capture_tac_logs() as records, pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        failed: Any = next(r for r in records if r.getMessage() == "TAC build failed")
        assert failed.wait_ms == 2000
        assert isinstance(failed.wait_ms, int)
        assert failed.error == "lookup failed for ***"
        assert failed.account_sid == SID_A
        assert "lookup failed for ***" in failed.exc_text
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_logs_a_failed_api_call_in_a_build_without_its_content(self, clock: Any) -> None:
        request = httpx.Request("GET", "https://api.example.com/v1/Configurations?token=token-a")
        failure = httpx.HTTPStatusError(
            "Client error for url https://api.example.com/v1/Configurations?token=token-a",
            request=request,
            response=httpx.Response(401, request=request),
        )
        cache, tenants, _ = make_cache()
        tenants.fail[SID_A] = failure
        with _capture_tac_logs() as records, pytest.raises(httpx.HTTPStatusError):
            await cache.get_tac(SID_A)
        failed: Any = next(r for r in records if r.getMessage() == "TAC build failed")
        assert failed.error == "GET /v1/Configurations: status 401"
        assert not failed.exc_info
        assert not failed.exc_text
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_doubles_the_backoff_up_to_the_max(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=4
        )
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        waits = []
        for _ in range(4):
            waited = 0.0
            while True:
                with pytest.raises(RuntimeError) as raised:
                    await cache.get_tac(SID_A)
                if "backing off" not in str(raised.value):
                    break
                clock.advance(0.5)
                waited += 0.5
            waits.append(waited)
        assert waits == [1.0, 2.0, 4.0, 4.0]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_shortens_each_wait_by_up_to_half_at_random(
        self, clock: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("tac.core.instance_cache._random", lambda: 0.0)
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(0.49)
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        clock.advance(0.02)
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        assert tenants.calls == [SID_A, SID_A]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_resets_the_backoff_after_a_successful_build(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        clock.advance(1)
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)  # backoff now 2 s
        clock.advance(2)
        del tenants.fail[SID_A]
        await get(cache, SID_A)
        cache.invalidate(SID_A)
        tenants.fail[SID_A] = RuntimeError("down again")
        with pytest.raises(RuntimeError, match="down again"):
            await cache.get_tac(SID_A)
        clock.advance(1)  # back to the initial backoff
        del tenants.fail[SID_A]
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_backs_off_per_account(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        assert await cache.get_tac(SID_B) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_fails_the_build_when_configure_raises(self, clock: Any) -> None:
        def configure(tac: TAC, sid: str, ctx: object) -> None:
            raise RuntimeError("bad channel setup")

        cache, _, _ = make_cache(configure=configure)
        with pytest.raises(RuntimeError, match="bad channel setup"):
            await cache.get_tac(SID_A)
        assert cache.size == 0
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_fails_every_concurrent_waiter(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.fail[SID_A] = RuntimeError("down")
        results = await asyncio.gather(
            *(cache.get_tac(SID_A) for _ in range(3)), return_exceptions=True
        )
        assert all(isinstance(r, RuntimeError) and "down" in str(r) for r in results)
        assert tenants.calls == [SID_A]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_forgets_a_failure_one_backoff_period_after_its_retry_time(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache(
            build_retry_initial_backoff_seconds=1, build_retry_max_backoff_seconds=60
        )
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(2)  # retry at 1 s, forgotten at 1 s + 1 s
        cache._sweep()
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(1)  # the initial 1 s again, not 2 s
        del tenants.fail[SID_A]
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_forgets_a_failure_when_the_account_turns_out_not_to_be_a_tenant(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache(
            unknown_account_ttl_seconds=0,
            build_retry_initial_backoff_seconds=1,
            build_retry_max_backoff_seconds=60,
        )
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(1)
        del tenants.fail[SID_A]
        config = tenants.table.pop(SID_A)
        assert await cache.get_tac(SID_A) is None
        tenants.table[SID_A] = config
        tenants.fail[SID_A] = RuntimeError("down again")
        with pytest.raises(RuntimeError, match="down again"):
            await cache.get_tac(SID_A)
        clock.advance(1)  # the initial wait, not a doubled one
        del tenants.fail[SID_A]
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_forged_request_for_an_invalid_config_builds_nothing_and_does_not_back_off(
        self, clock: Any
    ) -> None:
        tenants = Tenants()
        tenants.table[SID_A] = {"auth_token": "token-a"}
        cache, _, configured = make_cache(tenants)
        with _capture_tac_logs() as records:
            assert await cache.get_tac(SID_A, lambda token: False) is None
        assert "TAC build failed" not in [r.getMessage() for r in records]
        assert configured.calls == []
        with pytest.raises(ValueError, match="Invalid configuration"):
            await cache.get_tac(SID_A)
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_a_verified_request_for_an_invalid_config_fails_the_build_and_backs_off(
        self, clock: Any
    ) -> None:
        tenants = Tenants()
        tenants.table[SID_A] = {"auth_token": "token-a"}
        cache, _, _ = make_cache(tenants)
        with _capture_tac_logs() as records, pytest.raises(ValueError, match="Invalid config"):
            await cache.get_tac(SID_A, lambda token: token == "token-a")
        assert "TAC build failed" in [r.getMessage() for r in records]
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A, lambda token: token == "token-a")
        await cache.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("token", [None, 123], ids=["missing", "not-a-string"])
    async def test_a_checked_request_with_no_string_auth_token_is_not_verified(
        self, clock: Any, token: Any
    ) -> None:
        tenants = Tenants()
        del tenants.table[SID_A]["auth_token"]
        if token is not None:
            tenants.table[SID_A]["auth_token"] = token
        cache, _, configured = make_cache(tenants)
        checked: list[object] = []
        assert await cache.get_tac(SID_A, lambda t: checked.append(t) or True) is None
        assert checked == []
        assert configured.calls == []
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_max_backoff_alone_lowers_the_initial_backoff(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(build_retry_max_backoff_seconds=0.5)
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(0.25)
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        clock.advance(0.25)
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(0.5)  # still 0.5 s: the max
        del tenants.fail[SID_A]
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_initial_backoff_alone_above_the_default_max_raises_the_max(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache(build_retry_initial_backoff_seconds=120)
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(119)
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        clock.advance(1)
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        clock.advance(119)  # stays at 120 s: the max rose to the initial
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        clock.advance(1)
        del tenants.fail[SID_A]
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_keeps_the_backoff_of_a_replacement_build_when_an_invalidated_one_finishes_later(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache()
        stale_gate = tenants.gate = asyncio.Event()
        stale = asyncio.create_task(cache.get_tac(SID_A))
        while not tenants.calls:
            await asyncio.sleep(0)
        cache.invalidate(SID_A)
        tenants.gate = None
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError, match="down"):
            await cache.get_tac(SID_A)
        del tenants.fail[SID_A]

        stale_gate.set()
        assert await stale is not None
        with pytest.raises(RuntimeError, match="backing off"):
            await cache.get_tac(SID_A)
        assert tenants.calls == [SID_A, SID_A]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_invalidate_clears_the_backoff(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        del tenants.fail[SID_A]
        cache.invalidate(SID_A)
        assert await cache.get_tac(SID_A) is not None
        await cache.shutdown()


# --------------------------------------------------------------------------- max_tenants


class TestMaxTenants:
    @pytest.mark.asyncio
    async def test_evicts_the_least_recently_used_idle_tac(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=2)
        a = await get(cache, SID_A)
        clock.advance(1)
        b = await get(cache, SID_B)
        clock.advance(1)
        assert await get(cache, SID_A) is a  # A is now more recent than B
        clock.advance(1)
        await get(cache, SID_C)
        assert cache.size == 2
        assert await get(cache, SID_A) is a
        assert await get(cache, SID_B) is not b  # B was evicted and rebuilt
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_never_evicts_a_busy_tac_and_runs_over_the_cap(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        a = await get(cache, SID_A)
        release = a.track_activity()
        clock.advance(1)
        await get(cache, SID_B)
        assert cache.size == 2
        assert await get(cache, SID_A) is a
        release()
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_warns_once_while_every_tac_is_busy_and_again_after_dropping_under_the_cap(
        self, clock: Any
    ) -> None:
        message = "Every cached TAC is busy; holding more than the tenant limit until some go idle"
        cache, _, _ = make_cache(max_tenants=1)
        with _capture_tac_logs() as records:
            release_a = (await get(cache, SID_A)).track_activity()
            release_b = (await get(cache, SID_B)).track_activity()
            await get(cache, SID_C)
            cache._sweep()
            assert [r.getMessage() for r in records].count(message) == 1
            warning: Any = next(r for r in records if r.getMessage() == message)
            assert not hasattr(warning, "account_sid")

            release_a()
            release_b()
            cache._sweep()
            (await get(cache, SID_A)).track_activity()
            await get(cache, SID_B)
            assert [r.getMessage() for r in records].count(message) == 2
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_invalidate_back_under_the_cap_rearms_the_all_busy_warning(
        self, clock: Any
    ) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        (await get(cache, SID_A)).track_activity()
        (await get(cache, SID_B)).track_activity()
        assert cache._warned_all_busy
        cache.invalidate(SID_B)
        # A busy rebuild before the next sweep would otherwise go unwarned.
        assert not cache._warned_all_busy
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_logs_evictions_with_reason_idle_invalidate_and_max_tenants(
        self, clock: Any
    ) -> None:
        cache, _, _ = make_cache(max_tenants=1, idle_timeout_seconds=10)
        with _capture_tac_logs() as records:
            await get(cache, SID_A)
            clock.advance(1)
            await get(cache, SID_B)  # evicts A over the cap
            cache.invalidate(SID_B)
            await get(cache, SID_C)
            clock.advance(10)
            cache._sweep()
        evictions = [
            (r.account_sid, r.reason)  # type: ignore[attr-defined]
            for r in records
            if r.getMessage() == "Evicting TAC"
        ]
        assert evictions == [(SID_A, "max_tenants"), (SID_B, "invalidate"), (SID_C, "idle")]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_trims_back_to_the_cap_once_busy_tacs_go_idle(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        a = await get(cache, SID_A)
        release = a.track_activity()
        clock.advance(1)
        b = await get(cache, SID_B)
        clock.advance(1)
        release()  # A was active more recently than B's last request
        cache._sweep()
        assert cache.size == 1
        assert await get(cache, SID_A) is a
        assert await get(cache, SID_B) is not b

    @pytest.mark.asyncio
    async def test_breaks_ties_by_insertion_order(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=2)
        b = await get(cache, SID_B)
        a = await get(cache, SID_A)
        await get(cache, SID_C)
        assert cache.size == 2
        assert await get(cache, SID_A) is a
        assert await get(cache, SID_B) is not b
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_claims_a_new_tac_even_when_its_request_was_cancelled(self, clock: Any) -> None:
        gate = asyncio.Event()

        async def configure(tac: TAC, sid: str, ctx: object) -> None:
            if sid == SID_A:
                await gate.wait()

        cache, _, _ = make_cache(configure=configure, max_tenants=1)
        request = asyncio.create_task(cache.get_tac(SID_A))
        while SID_A not in cache._slots or cache._slots[SID_A].build is None:
            await asyncio.sleep(0)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        gate.set()
        while SID_A not in cache._entries:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        clock.advance(1)
        await get(cache, SID_B)
        assert cache.size == 1
        assert SID_A not in cache._entries
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_claims_a_new_tac_when_its_request_is_cancelled_as_the_build_ends(
        self, clock: Any
    ) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        request = asyncio.create_task(cache.get_tac(SID_A))
        while SID_A not in cache._slots or cache._slots[SID_A].build is None:
            await asyncio.sleep(0)
        build = cache._slots[SID_A].build
        assert build is not None
        build.add_done_callback(lambda _: request.cancel())
        with pytest.raises(asyncio.CancelledError):
            await request
        await asyncio.sleep(0)
        clock.advance(1)
        await get(cache, SID_B)
        assert cache.size == 1
        assert SID_A not in cache._entries
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_never_evicts_the_tac_it_just_built(self, clock: Any) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        await get(cache, SID_A)
        clock.advance(10)
        b = await get(cache, SID_B)
        assert cache.size == 1
        assert await get(cache, SID_B) is b
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_does_not_evict_a_new_tac_before_its_request_can_mark_it_busy(
        self, clock: Any
    ) -> None:
        cache, _, _ = make_cache(max_tenants=1)
        releases = []

        async def serve(sid: str) -> TAC:
            # As the server does: mark the TAC busy as soon as it's handed over.
            tac = await get(cache, sid)
            releases.append(tac.track_activity())
            return tac

        a, b = await asyncio.gather(serve(SID_A), serve(SID_B))
        await asyncio.sleep(0)
        assert cache.size == 2
        assert await get(cache, SID_A) is a
        assert await get(cache, SID_B) is b
        for release in releases:
            release()
        await cache.shutdown()


# --------------------------------------------------------------------------- idle eviction


class TestIdleEviction:
    @pytest.mark.asyncio
    async def test_sweeps_on_its_own_timer(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=60, sweep_interval_seconds=0.01)
        await get(cache, SID_A)
        clock.advance(61)
        await asyncio.sleep(0.05)
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_keeps_sweeping_after_a_sweep_fails(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=60, sweep_interval_seconds=0.01)
        await get(cache, SID_A)
        real_sweep = cache._sweep
        calls = 0

        def flaky_sweep() -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("boom")
            real_sweep()

        with _capture_tac_logs() as records, patch.object(cache, "_sweep", flaky_sweep):
            clock.advance(61)
            await asyncio.sleep(0.05)
        assert calls >= 2
        assert cache.size == 0
        failed: Any = next(
            r for r in records if r.getMessage() == "TAC instance cache sweep failed"
        )
        assert failed.error == "boom"
        assert "boom" in failed.exc_text
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_an_evicted_tac_keeps_its_channels(self, clock: Any) -> None:
        cache, _, _ = make_cache(configure=register_voice, idle_timeout_seconds=10)
        a = await get(cache, SID_A)
        clock.advance(10)
        cache._sweep()
        assert cache.size == 0
        assert a.get_channel("voice") is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_evicts_a_tac_idle_longer_than_the_timeout(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=1800)
        await get(cache, SID_A)
        clock.advance(1799)
        cache._sweep()
        assert cache.size == 1
        clock.advance(1)
        cache._sweep()
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_measures_idleness_from_the_last_request(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=1800)
        await get(cache, SID_A)
        clock.advance(1000)
        await get(cache, SID_A)
        clock.advance(1000)
        cache._sweep()
        assert cache.size == 1
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_never_cuts_off_a_long_call(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=1800)
        a = await get(cache, SID_A)
        release = a.track_activity()
        clock.advance(3600)
        cache._sweep()
        assert cache.size == 1
        release()
        clock.advance(1799)
        cache._sweep()
        assert cache.size == 1
        clock.advance(1)
        cache._sweep()
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_builds_a_fresh_tac_after_an_eviction(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(idle_timeout_seconds=10)
        a = await get(cache, SID_A)
        clock.advance(10)
        cache._sweep()
        assert await get(cache, SID_A) is not a
        assert tenants.calls == [SID_A, SID_A]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_prunes_expired_unknown_and_failure_entries(self, clock: Any) -> None:
        cache, tenants, _ = make_cache(
            unknown_account_ttl_seconds=60,
            build_retry_initial_backoff_seconds=1,
            build_retry_max_backoff_seconds=4,
        )
        await cache.get_tac(SID_UNKNOWN)
        tenants.fail[SID_A] = RuntimeError("down")
        with pytest.raises(RuntimeError):
            await cache.get_tac(SID_A)
        clock.advance(60)
        cache._sweep()
        assert cache._unknown_until == {}
        assert cache._failures == {}
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_the_background_sweep_runs_on_its_interval(self, clock: Any) -> None:
        cache, _, _ = make_cache(idle_timeout_seconds=10, sweep_interval_seconds=0.01)
        await get(cache, SID_A)
        clock.advance(10)
        for _ in range(100):
            if cache.size == 0:
                break
            await asyncio.sleep(0.01)
        assert cache.size == 0
        await cache.shutdown()


# --------------------------------------------------------------------------- invalidate


class TestInvalidate:
    @pytest.mark.asyncio
    async def test_requests_sharing_an_invalidated_lookup_share_one_build(self, clock: Any) -> None:
        cache, tenants, configured = make_cache()
        tenants.gate = asyncio.Event()
        waiters = [asyncio.ensure_future(get(cache, SID_A)) for _ in range(3)]
        await asyncio.sleep(0)
        cache.invalidate(SID_A)
        tenants.gate.set()
        first, second, third = await asyncio.gather(*waiters)
        assert first is second is third
        assert len(configured.calls) == 1
        assert cache.size == 0
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_next_request_builds_with_the_new_config(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        old = await get(cache, SID_A)
        tenants.table[SID_A]["auth_token"] = "rotated"
        cache.invalidate(SID_A)
        new = await get(cache, SID_A)
        assert new is not old
        assert new.config.auth_token == "rotated"
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_does_not_cache_a_build_in_flight_when_invalidated(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        stale = asyncio.create_task(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        cache.invalidate(SID_A)
        tenants.gate.set()
        stale_tac = await stale
        assert stale_tac is not None  # the waiter still gets a TAC to finish its request
        assert cache.size == 0
        fresh = await get(cache, SID_A)
        assert fresh is not stale_tac
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_does_not_remember_unknown_from_a_lookup_in_flight(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        lookup = asyncio.create_task(cache.get_tac(SID_UNKNOWN))
        await asyncio.sleep(0)
        tenants.table[SID_UNKNOWN] = base_config()
        cache.invalidate(SID_UNKNOWN)
        tenants.gate.set()
        await lookup
        assert await cache.get_tac(SID_UNKNOWN) is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_invalidate_leaves_a_held_tac_working(self, clock: Any) -> None:
        cache, _, _ = make_cache(configure=register_voice)
        old = await get(cache, SID_A)
        release = old.track_activity()
        cache.invalidate(SID_A)
        assert cache.size == 0
        assert old.get_channel("voice") is not None
        release()
        assert old.get_channel("voice") is not None
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_does_not_log_not_a_tenant_for_a_lookup_superseded_by_invalidate(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        with _capture_tac_logs() as records:
            lookup = asyncio.create_task(cache.get_tac(SID_UNKNOWN))
            await asyncio.sleep(0)
            cache.invalidate(SID_UNKNOWN)
            tenants.gate.set()
            assert await lookup is None
        assert "Account is not a tenant" not in [r.getMessage() for r in records]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_is_a_no_op_for_an_account_with_nothing_cached(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        cache.invalidate(SID_A)
        assert cache.size == 0
        await cache.shutdown()


# --------------------------------------------------------------------------- warm


class TestWarm:
    @pytest.mark.asyncio
    async def test_reports_ready_unknown_and_failed(self, clock: Any) -> None:
        cache, tenants, _ = make_cache()
        error = RuntimeError("down")
        tenants.fail[SID_C] = error
        result = await cache.warm([SID_A, SID_B, SID_C, SID_UNKNOWN])
        assert result.ready == [SID_A, SID_B]
        assert result.unknown == [SID_UNKNOWN]
        assert result.failed == [TACInstanceCacheWarmFailure(account_sid=SID_C, error=error)]
        assert cache.size == 2
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_reports_in_input_order_even_when_a_later_tenant_finishes_first(
        self, clock: Any
    ) -> None:
        gate = asyncio.Event()
        tenants = Tenants()
        resolve = tenants.resolve

        async def gated(sid: str) -> TACConfigurationResult[str] | None:
            if sid in (SID_A, SID_C):
                await gate.wait()
            return await resolve(sid)

        tenants.resolve = gated  # type: ignore[method-assign]
        tenants.fail[SID_C] = RuntimeError("down")
        tenants.fail[SID_UNKNOWN] = RuntimeError("down")
        cache, _, _ = make_cache(tenants)
        warming = asyncio.create_task(cache.warm([SID_A, SID_B, SID_C, SID_UNKNOWN]))
        for _ in range(20):
            await asyncio.sleep(0)
        gate.set()
        result = await warming
        assert result.ready == [SID_A, SID_B]
        assert [f.account_sid for f in result.failed] == [SID_C, SID_UNKNOWN]
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_accepts_any_iterable(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        result = await cache.warm(sid for sid in (SID_A,))
        assert result.ready == [SID_A]
        await cache.shutdown()


# --------------------------------------------------------------------------- shutdown


class TestShutdown:
    @pytest.mark.asyncio
    async def test_drops_every_tac(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        await cache.warm([SID_A, SID_B])
        await cache.shutdown()
        assert cache.size == 0

    @pytest.mark.asyncio
    async def test_rejects_get_tac_after_shutdown(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        await cache.shutdown()
        with pytest.raises(RuntimeError, match="shut down"):
            await cache.get_tac(SID_A)

    @pytest.mark.asyncio
    async def test_stops_the_sweep_task(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        await get(cache, SID_A)
        sweeper = cache._sweeper
        assert sweeper is not None and not sweeper.done()
        await cache.shutdown()
        assert sweeper.done()

    @pytest.mark.asyncio
    async def test_fails_and_caches_nothing_for_a_build_finishing_after_shutdown(
        self, clock: Any
    ) -> None:
        cache, tenants, _ = make_cache()
        tenants.gate = asyncio.Event()
        build = asyncio.create_task(cache.get_tac(SID_A))
        await asyncio.sleep(0)
        await cache.shutdown()
        tenants.gate.set()
        with pytest.raises(RuntimeError, match="shut down"):
            await build
        assert cache.size == 0

    @pytest.mark.asyncio
    async def test_is_idempotent(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        await cache.shutdown()
        await cache.shutdown()

    @pytest.mark.asyncio
    async def test_flushes_analytics_once(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        with patch("tac.core.instance_cache.shutdown_analytics") as flush:
            await cache.shutdown()
            await cache.shutdown()
        flush.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_flushes_analytics_off_the_event_loop(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        loop_thread = threading.current_thread()
        flushed_on: list[threading.Thread] = []
        with patch(
            "tac.core.instance_cache.shutdown_analytics",
            side_effect=lambda: flushed_on.append(threading.current_thread()),
        ):
            await cache.shutdown()
        assert len(flushed_on) == 1 and flushed_on[0] is not loop_thread

    @pytest.mark.asyncio
    async def test_completes_when_cancelled_while_stopping_the_sweep(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        await cache.warm([SID_A])
        with patch("tac.core.instance_cache.shutdown_analytics") as flush:
            stopping = asyncio.create_task(cache.shutdown())
            await asyncio.sleep(0)
            stopping.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stopping
            await cache.shutdown()
        assert cache.size == 0
        flush.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_still_flushes_when_cancelled_before_the_flush_starts(self, clock: Any) -> None:
        cache, _, _ = make_cache()
        flushed = threading.Event()
        release = threading.Event()
        with (
            patch(
                "tac.core.instance_cache.shutdown_analytics",
                side_effect=flushed.set,
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
        ):
            asyncio.get_running_loop().set_default_executor(executor)
            busy = asyncio.get_running_loop().run_in_executor(None, release.wait)
            while executor._work_queue.qsize() != 0:
                await asyncio.sleep(0)
            stopping = asyncio.create_task(cache.shutdown())
            while executor._work_queue.qsize() == 0:
                await asyncio.sleep(0)
            stopping.cancel()
            # Let the cancellation reach the queued flush before the worker frees up.
            for _ in range(3):
                await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await stopping
            await busy
        assert flushed.is_set()

    @pytest.mark.asyncio
    async def test_forgets_every_tac_and_leaves_a_held_one_working(self, clock: Any) -> None:
        cache, _, _ = make_cache(configure=register_voice)
        a = await get(cache, SID_A)
        await cache.shutdown()
        assert cache.size == 0
        assert a.get_channel("voice") is not None


# --------------------------------------------------------------------------- options


class TestOptions:
    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"max_tenants": 0}, "max_tenants must be an integer of at least 1"),
            ({"max_tenants": 1.5}, "max_tenants must be an integer of at least 1"),
            ({"max_tenants": math.nan}, "max_tenants must be an integer of at least 1"),
            ({"max_tenants": math.inf}, "max_tenants must be an integer of at least 1"),
            ({"max_tenants": True}, "max_tenants must be an integer of at least 1"),
            ({"max_tenants": None}, "max_tenants must be an integer of at least 1"),
            ({"idle_timeout_seconds": None}, "idle_timeout_seconds must be a positive number"),
            (
                {"unknown_account_ttl_seconds": None},
                "unknown_account_ttl_seconds must be a non-negative number",
            ),
            (
                {"sweep_interval_seconds": None},
                "sweep_interval_seconds must be a positive number of at most "
                "2147483647 milliseconds",
            ),
            ({"idle_timeout_seconds": 0}, "idle_timeout_seconds must be a positive number"),
            ({"idle_timeout_seconds": math.nan}, "idle_timeout_seconds must be a positive number"),
            ({"idle_timeout_seconds": math.inf}, "idle_timeout_seconds must be a positive number"),
            (
                {"unknown_account_ttl_seconds": -1},
                "unknown_account_ttl_seconds must be a non-negative number",
            ),
            (
                {"unknown_account_ttl_seconds": math.nan},
                "unknown_account_ttl_seconds must be a non-negative number",
            ),
            (
                {"unknown_account_ttl_seconds": math.inf},
                "unknown_account_ttl_seconds must be a non-negative number",
            ),
            *(
                (
                    {"sweep_interval_seconds": value},
                    "sweep_interval_seconds must be a positive number of at most "
                    "2147483647 milliseconds",
                )
                for value in (0, -1, math.nan, math.inf, 2_147_483.648)
            ),
            *(
                ({name: value}, f"{name} must be a positive number")
                for name in (
                    "build_retry_initial_backoff_seconds",
                    "build_retry_max_backoff_seconds",
                )
                for value in (0, -1, math.nan, math.inf, None)
            ),
            (
                {
                    "build_retry_initial_backoff_seconds": 10,
                    "build_retry_max_backoff_seconds": 5,
                },
                "build_retry_initial_backoff_seconds must not be greater than "
                "build_retry_max_backoff_seconds",
            ),
        ],
    )
    def test_rejects_invalid_limits(self, options: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError) as raised:
            make_cache(**options)
        assert str(raised.value) == message

    def test_accepts_an_integral_float_max_tenants_and_the_largest_sweep_interval(self) -> None:
        cache, _, _ = make_cache(max_tenants=2.0, sweep_interval_seconds=2_147_483.647)
        assert cache._max_tenants == 2
        assert isinstance(cache._max_tenants, int)

    def test_rejects_a_non_callable_resolver(self) -> None:
        with pytest.raises(
            TypeError, match="^get_tac_configuration_for_account_sid must be callable$"
        ):
            create_tac_instance_cache(
                get_tac_configuration_for_account_sid="nope",  # type: ignore[arg-type]
                configure_tac_instance=lambda tac, sid, ctx: None,
            )

    def test_rejects_a_non_callable_configure_hook(self) -> None:
        with pytest.raises(TypeError, match="^configure_tac_instance must be callable$"):
            create_tac_instance_cache(
                get_tac_configuration_for_account_sid=Tenants().resolve,
                configure_tac_instance="nope",  # type: ignore[arg-type]
            )

    def test_can_be_created_outside_an_event_loop(self) -> None:
        cache, _, _ = make_cache()
        assert cache.size == 0
        assert cache._sweeper is None


class _capture_tac_logs:  # noqa: N801 - used as a context manager
    def __enter__(self) -> list[logging.LogRecord]:
        self.records: list[logging.LogRecord] = []
        self.handler = logging.Handler()
        self.handler.emit = self.records.append  # type: ignore[method-assign]
        logging.getLogger("tac").addHandler(self.handler)
        return self.records

    def __exit__(self, *exc: object) -> None:
        logging.getLogger("tac").removeHandler(self.handler)
