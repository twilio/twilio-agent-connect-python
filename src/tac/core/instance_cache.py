"""A cache of TAC instances, one per Twilio account, for multi-tenant serving."""

from __future__ import annotations

import asyncio
import enum
import inspect
import math
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from random import random as _random
from time import monotonic as _monotonic
from typing import Any, Generic, TypeVar, overload

from pydantic import ValidationError

from tac.context.base import describe_error, error_log_fields
from tac.core.analytics import shutdown_analytics
from tac.core.config import TACConfig
from tac.core.logging import (
    _configure_tac_logger_once,
    _without_log_context,
    get_logger,
    log_context,
)
from tac.core.tac import TAC

ContextT = TypeVar("ContextT")
_T = TypeVar("_T")

logger = get_logger(__name__)

# Bounds the memory of unknown accounts and failed builds, which any request
# naming a well-formed Account SID can add to.
_MAX_REMEMBERED_ACCOUNTS = 10_000

_DEFAULT_INITIAL_BACKOFF_SECONDS = 1.0
_DEFAULT_MAX_BACKOFF_SECONDS = 60.0
# The TypeScript SDK's sweep timer can't wait longer (setInterval's limit);
# both SDKs reject the same range.
_MAX_SWEEP_INTERVAL_SECONDS = 2_147_483.647

_WRONG_RESULT_SHAPE = (
    "Tenant resolver must return a result with a config, "
    "or nothing for an account that is not a tenant"
)

_V = TypeVar("_V")


def _remember(memory: dict[str, _V], account_sid: str, value: _V) -> None:
    memory.pop(account_sid, None)
    if len(memory) >= _MAX_REMEMBERED_ACCOUNTS:
        del memory[next(iter(memory))]
    memory[account_sid] = value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(name: str, value: object) -> float:
    if not _is_number(value) or value <= 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be a positive number")
    return float(value)  # type: ignore[arg-type]


class _Unset(enum.Enum):
    """Marks an option left out, so an explicit `None` is still rejected."""

    UNSET = enum.auto()

    def __repr__(self) -> str:
        return "<unset>"


_UNSET = _Unset.UNSET


def _resolve_backoff(
    given_initial: float | _Unset, given_maximum: float | _Unset
) -> tuple[float, float]:
    """An unset value moves only to resolve a conflict with the one that was set."""
    initial = (
        None
        if given_initial is _UNSET
        else _positive("build_retry_initial_backoff_seconds", given_initial)
    )
    maximum = (
        None
        if given_maximum is _UNSET
        else _positive("build_retry_max_backoff_seconds", given_maximum)
    )
    if initial is not None and maximum is not None and initial > maximum:
        raise ValueError(
            "build_retry_initial_backoff_seconds must not be greater than "
            "build_retry_max_backoff_seconds"
        )
    if initial is None:
        initial = min(
            _DEFAULT_INITIAL_BACKOFF_SECONDS,
            maximum if maximum is not None else _DEFAULT_MAX_BACKOFF_SECONDS,
        )
    if maximum is None:
        maximum = max(_DEFAULT_MAX_BACKOFF_SECONDS, initial)
    return initial, maximum


def _retrieve_exception(task: asyncio.Task[Any]) -> None:
    # Marks the error retrieved; the waiters that saw it have handled it.
    if not task.cancelled():
        task.exception()


class _TACBuildBackoffError(RuntimeError):
    """Rejects a lookup while the account backs off after a failed build. The server
    logs it as a one-line warning: the failure itself was already logged once."""


@dataclass(frozen=True, init=False)
class TACConfigurationResult(Generic[ContextT]):
    """What the resolver returns for a known account.

    Attributes:
        config: The account's `TACConfig`, or a dict of its fields. `account_sid`
            may be left out; the cache fills it in.
        context: Anything `configure_tac_instance` needs to set the TAC up, such
            as the tenant's record from your database. It may be left out only
            when the context type allows `None`, and is then `None`.
    """

    config: TACConfig | Mapping[str, Any]
    context: ContextT

    # Leaving context out types the result as one whose context may be None, so a
    # configurer typed for a non-optional context can't be handed None.
    @overload
    def __init__(
        self: TACConfigurationResult[_T | None], config: TACConfig | Mapping[str, Any]
    ) -> None: ...

    @overload
    def __init__(self, config: TACConfig | Mapping[str, Any], context: ContextT) -> None: ...

    def __init__(self, config: TACConfig | Mapping[str, Any], context: Any = None) -> None:
        object.__setattr__(self, "config", config)
        object.__setattr__(self, "context", context)


@dataclass(frozen=True)
class TACInstanceCacheWarmFailure:
    """An account whose build failed during `TACInstanceCache.warm`."""

    account_sid: str
    error: BaseException


@dataclass
class TACInstanceCacheWarmResult:
    """Outcome of `TACInstanceCache.warm`, by Account SID, each list in input order."""

    ready: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    failed: list[TACInstanceCacheWarmFailure] = field(default_factory=list)


ConfigurationResolver = Callable[
    [str],
    "TACConfigurationResult[ContextT] | None | Awaitable[TACConfigurationResult[ContextT] | None]",
]
InstanceConfigurer = Callable[[TAC, str, ContextT], "None | Awaitable[None]"]
SignatureCheck = Callable[[str], bool]
"""Checks the request's Twilio signature against a tenant's auth token."""


@dataclass(frozen=True)
class _Lookup:
    generation: int
    # Validated only at build time, after the request's signature check, so a
    # forged request can't tell a tenant with a broken config from an unknown one.
    config: TACConfig | Mapping[str, Any]
    context: Any

    def auth_token(self) -> object:
        if isinstance(self.config, TACConfig):
            return self.config.auth_token
        return self.config.get("auth_token")


@dataclass(eq=False)
class _Slot:
    """One attempt to load an account: a shared lookup, then at most one build."""

    lookup: asyncio.Task[_Lookup | None]
    build: asyncio.Task[TAC] | None = None
    waiters: int = 0
    # Set once a caller that needs no signature check (a direct call or
    # `warm`) joins. Only then may a failed lookup back the account off.
    trusted: bool = False


@dataclass
class _Entry:
    tac: TAC
    last_used_at: float
    # False until a request waiting on the build has received the TAC and
    # could mark it busy; until then the cap must not evict it as idle.
    claimed: bool = False

    def last_active_at(self) -> float:
        return max(self.last_used_at, self.tac.last_active_at)


@dataclass
class _Failure:
    retry_at: float
    backoff: float


class TACInstanceCache(Generic[ContextT]):
    """TAC instances built on demand, one per Twilio account.

    Create one with `create_tac_instance_cache()` and pass its `get_tac` to a
    multi-tenant `TACFastAPIServer`.
    """

    def __init__(
        self,
        get_tac_configuration_for_account_sid: ConfigurationResolver[ContextT],
        configure_tac_instance: InstanceConfigurer[ContextT],
        *,
        max_tenants: int = 500,
        idle_timeout_seconds: float = 30 * 60,
        unknown_account_ttl_seconds: float = 60,
        build_retry_initial_backoff_seconds: float | _Unset = _UNSET,
        build_retry_max_backoff_seconds: float | _Unset = _UNSET,
        sweep_interval_seconds: float = 60,
    ) -> None:
        if not callable(get_tac_configuration_for_account_sid):
            raise TypeError("get_tac_configuration_for_account_sid must be callable")
        if not callable(configure_tac_instance):
            raise TypeError("configure_tac_instance must be callable")
        if not _is_number(max_tenants) or max_tenants < 1 or max_tenants != int(max_tenants):
            raise ValueError("max_tenants must be an integer of at least 1")
        idle_timeout = _positive("idle_timeout_seconds", idle_timeout_seconds)
        if not _is_number(unknown_account_ttl_seconds) or unknown_account_ttl_seconds < 0:
            raise ValueError("unknown_account_ttl_seconds must be a non-negative number")
        if (
            not _is_number(sweep_interval_seconds)
            or sweep_interval_seconds <= 0
            or sweep_interval_seconds > _MAX_SWEEP_INTERVAL_SECONDS
        ):
            raise ValueError(
                "sweep_interval_seconds must be a positive number of at most "
                "2147483647 milliseconds"
            )
        initial_backoff, max_backoff = _resolve_backoff(
            build_retry_initial_backoff_seconds, build_retry_max_backoff_seconds
        )

        self._resolve = get_tac_configuration_for_account_sid
        self._configure = configure_tac_instance
        self._max_tenants = int(max_tenants)
        self._idle_timeout = idle_timeout
        self._unknown_ttl = float(unknown_account_ttl_seconds)
        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._sweep_interval = float(sweep_interval_seconds)

        self._entries: dict[str, _Entry] = {}
        # The current generation's slot per account. Held until its build
        # finishes, or until its last waiter leaves without starting one.
        self._slots: dict[str, _Slot] = {}
        self._unknown_until: dict[str, float] = {}
        self._failures: dict[str, _Failure] = {}
        self._generations: dict[str, int] = {}
        self._sweeper: asyncio.Task[None] | None = None
        self._warned_all_busy = False
        self._closed = False
        # Before the first build too, so early warnings are formatted and masked.
        _configure_tac_logger_once()

    @property
    def size(self) -> int:
        """Number of TACs currently cached."""
        return len(self._entries)

    async def get_tac(self, account_sid: str, verify: SignatureCheck | None = None) -> TAC | None:
        """The account's TAC, built on first use. `None` for an account the resolver doesn't know.

        Args:
            account_sid: The tenant's Account SID.
            verify: Checks the request's signature with the tenant's auth token
                before a TAC is built for it. A rejected request gets `None` and
                builds nothing. `TACFastAPIServer` passes one; leave it out
                for your own calls.

        Raises:
            RuntimeError: While the account is backing off after a failed build,
                or after `shutdown()`. A resolver failure backs off only a call
                made without `verify`.
            TypeError: The resolver returned something other than a
                `TACConfigurationResult` or `None`.
            ValueError: The resolver's config names another account, or fails
                validation. Validation runs in the build, so only a request
                that passed `verify` (or a call without it) reaches it.
            Exception: Whatever the resolver, `TAC` or `configure_tac_instance`
                raised, for the request that ran the failed build.
        """
        if self._closed:
            raise RuntimeError("TAC instance cache is shut down")
        self._ensure_sweeper()
        now = _monotonic()

        entry = self._entries.get(account_sid)
        if entry is not None:
            entry.last_used_at = now
            entry.claimed = True
            return entry.tac

        unknown_until = self._unknown_until.get(account_sid)
        if unknown_until is not None:
            if now < unknown_until:
                return None
            del self._unknown_until[account_sid]

        failure = self._failures.get(account_sid)
        if failure is not None and now < failure.retry_at:
            raise _TACBuildBackoffError(
                f"TAC build for {account_sid} failed recently; backing off for "
                f"{round((failure.retry_at - now) * 1000)} ms"
            )

        slot = self._slots.get(account_sid) or self._open_slot(account_sid)
        slot.waiters += 1
        if verify is None:
            slot.trusted = True
        try:
            # Shielded so a cancelled request doesn't cancel the lookup or
            # build other requests for the account are waiting on.
            lookup = await asyncio.shield(slot.lookup)
            if lookup is None:
                return None
            # Per request, so a forged request can't fail a real one sharing the lookup.
            if verify is not None:
                auth_token = lookup.auth_token()
                if not isinstance(auth_token, str) or not verify(auth_token):
                    return None
            if slot.build is None:
                slot.build = self._start_build(account_sid, slot, lookup)
            tac = await asyncio.shield(slot.build)
        finally:
            slot.waiters -= 1
            self._close_if_unused(account_sid, slot)
            # The last waiter can leave (cancelled) after the build finished
            # without taking the TAC; nobody else would claim it.
            build = slot.build
            if slot.waiters == 0 and build is not None and build.done():
                self._claim_built(account_sid, build)
        self._claim(account_sid, tac)
        return tac

    async def warm(self, account_sids: Iterable[str]) -> TACInstanceCacheWarmResult:
        """Build the given accounts' TACs now, so their first requests don't wait.

        Never raises for a failed build: each lands in `failed`. Every list
        keeps the order of `account_sids`.
        """
        sids = list(account_sids)
        results = await asyncio.gather(*(self.get_tac(sid) for sid in sids), return_exceptions=True)
        outcome = TACInstanceCacheWarmResult()
        for sid, result in zip(sids, results, strict=True):
            if isinstance(result, BaseException):
                outcome.failed.append(TACInstanceCacheWarmFailure(account_sid=sid, error=result))
            elif result is None:
                outcome.unknown.append(sid)
            else:
                outcome.ready.append(sid)
        return outcome

    def invalidate(self, account_sid: str) -> None:
        """Forget the account's TAC and anything remembered about it.

        Call after changing a tenant's config. The next request builds a fresh
        TAC; a build already in flight still answers its waiters but isn't cached.
        The old TAC is only forgotten, not shut down: a request or call still
        using it, or the app holding it, keeps working.
        """
        self._generations[account_sid] = self._generations.get(account_sid, 0) + 1
        # Requests already waiting keep the old slot and share its build,
        # which isn't cached.
        self._slots.pop(account_sid, None)
        self._unknown_until.pop(account_sid, None)
        self._failures.pop(account_sid, None)
        if account_sid in self._entries:
            self._evict(account_sid, "invalidate")

    async def shutdown(self) -> None:
        """Stop the sweep, forget every TAC and flush analytics. `get_tac` raises afterwards.

        It does not end live calls: call it only after the server has stopped
        and open calls have drained. Calling it again does nothing.
        """
        if self._closed:
            return
        self._closed = True
        self._entries.clear()
        self._slots.clear()
        self._unknown_until.clear()
        self._failures.clear()
        sweeper, self._sweeper = self._sweeper, None
        try:
            if sweeper is not None:
                sweeper.cancel()
                await asyncio.gather(sweeper, return_exceptions=True)
        finally:
            # The flush joins a thread for up to a few seconds; keep the loop free.
            # Shielded: a cancel could drop it while queued, and `_closed` blocks a retry.
            flush = asyncio.ensure_future(asyncio.to_thread(shutdown_analytics))
            try:
                await asyncio.shield(flush)
            except asyncio.CancelledError:
                await asyncio.shield(flush)
                raise

    def _open_slot(self, account_sid: str) -> _Slot:
        generation = self._generations.get(account_sid, 0)
        slot: _Slot
        # A lookup runs before any signature check, so a forged request can
        # trigger one. Its failure backs the account off only for a trusted
        # caller; otherwise forged traffic could lock out the real tenant.
        lookup = asyncio.get_running_loop().create_task(
            self._guarded(
                account_sid,
                generation,
                self._look_up(account_sid, generation),
                backs_off=lambda: slot.trusted,
            )
        )
        lookup.add_done_callback(_retrieve_exception)
        slot = _Slot(lookup=lookup)
        # If every waiter was cancelled mid-lookup, nobody else will close it.
        lookup.add_done_callback(lambda done: self._close_if_unused(account_sid, slot))
        self._slots[account_sid] = slot
        return slot

    def _start_build(self, account_sid: str, slot: _Slot, lookup: _Lookup) -> asyncio.Task[TAC]:
        build = asyncio.get_running_loop().create_task(
            self._guarded(account_sid, lookup.generation, self._build(account_sid, lookup))
        )
        build.add_done_callback(_retrieve_exception)
        build.add_done_callback(lambda done: self._close_slot(account_sid, slot))
        # Runs before the build's waiters resume, so it claims only when none is left.
        build.add_done_callback(
            lambda done: self._claim_built(account_sid, done) if slot.waiters == 0 else None
        )
        return build

    def _claim_built(self, account_sid: str, build: asyncio.Task[TAC]) -> None:
        if not build.cancelled() and build.exception() is None:
            self._claim(account_sid, build.result())

    def _claim(self, account_sid: str, tac: TAC) -> None:
        """Make a new entry evictable once no request waiting on it can still mark it busy."""
        entry = self._entries.get(account_sid)
        if entry is not None and entry.tac is tac and not entry.claimed:
            entry.claimed = True
            # Deferred so the caller can mark the TAC busy first.
            asyncio.get_running_loop().call_soon(self._enforce_cap)

    def _close_if_unused(self, account_sid: str, slot: _Slot) -> None:
        """Close a slot no request can still build from: lookup done, no waiters, no build."""
        if slot.waiters == 0 and slot.build is None and slot.lookup.done():
            self._close_slot(account_sid, slot)

    def _close_slot(self, account_sid: str, slot: _Slot) -> None:
        if self._slots.get(account_sid) is slot:
            del self._slots[account_sid]

    async def _guarded(
        self,
        account_sid: str,
        generation: int,
        step: Awaitable[_T],
        backs_off: Callable[[], bool] = lambda: True,
    ) -> _T:
        """Run a lookup or build with the account in log context, backing off if it fails."""
        with log_context(account_sid=account_sid):
            try:
                return await step
            except Exception as error:
                if not self._closed and self._is_current(account_sid, generation) and backs_off():
                    self._record_failure(account_sid, error)
                raise

    async def _look_up(self, account_sid: str, generation: int) -> _Lookup | None:
        result = self._resolve(account_sid)
        if inspect.isawaitable(result):
            result = await result
        self._check_open()

        if result is None:
            if self._is_current(account_sid, generation):
                _remember(self._unknown_until, account_sid, _monotonic() + self._unknown_ttl)
                self._failures.pop(account_sid, None)
                logger.info("Account is not a tenant")
            return None

        if not isinstance(result, TACConfigurationResult) or not isinstance(
            result.config, (TACConfig, Mapping)
        ):
            raise TypeError(_WRONG_RESULT_SHAPE)
        config = result.config
        named = config.account_sid if isinstance(config, TACConfig) else config.get("account_sid")
        if named is not None and named != account_sid:
            raise ValueError(
                f"Tenant resolver returned a config for {named} when asked for {account_sid}"
            )
        return _Lookup(generation=generation, config=config, context=result.context)

    async def _build(self, account_sid: str, lookup: _Lookup) -> TAC:
        config = self._tenant_config(account_sid, lookup.config)
        # TAC's constructor fetches the Conversation Orchestrator configuration
        # with a blocking request, so it runs off the event loop.
        tac = await asyncio.to_thread(TAC, config)
        tac._enable_account_sid_in_callback_urls()

        configured = self._configure(tac, account_sid, lookup.context)
        if inspect.isawaitable(configured):
            await configured
        self._check_open()

        if not self._is_current(account_sid, lookup.generation):
            return tac
        self._failures.pop(account_sid, None)
        self._entries[account_sid] = _Entry(tac=tac, last_used_at=_monotonic())
        logger.info("Built TAC", size=len(self._entries))
        self._enforce_cap(protected=account_sid)
        return tac

    @staticmethod
    def _tenant_config(account_sid: str, config: TACConfig | Mapping[str, Any]) -> TACConfig:
        if isinstance(config, TACConfig):
            return config.model_copy()
        try:
            return TACConfig(**{**config, "account_sid": account_sid})
        except ValidationError as e:
            raise ValueError(f"Invalid configuration: {describe_error(e)}") from None

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("TAC instance cache is shut down")

    def _is_current(self, account_sid: str, generation: int) -> bool:
        return self._generations.get(account_sid, 0) == generation

    def _record_failure(self, account_sid: str, error: Exception) -> None:
        previous = self._failures.get(account_sid)
        backoff = (
            self._initial_backoff
            if previous is None
            else min(previous.backoff * 2, self._max_backoff)
        )
        wait = backoff * (0.5 + _random() / 2)
        _remember(
            self._failures, account_sid, _Failure(retry_at=_monotonic() + wait, backoff=backoff)
        )
        logger.error("TAC build failed", wait_ms=round(wait * 1000), **error_log_fields(error))

    def _evict(self, account_sid: str, reason: str) -> None:
        del self._entries[account_sid]
        if len(self._entries) <= self._max_tenants:
            self._warned_all_busy = False
        with log_context(account_sid=account_sid):
            logger.info("Evicting TAC", reason=reason)

    def _enforce_cap(self, protected: str | None = None) -> None:
        excess = len(self._entries) - self._max_tenants
        if excess <= 0:
            self._warned_all_busy = False
            return
        # Stable sort: ties keep insertion order, as in the TypeScript SDK.
        idle = sorted(
            (
                sid
                for sid, entry in self._entries.items()
                if sid != protected and entry.claimed and entry.tac.is_idle()
            ),
            key=lambda sid: self._entries[sid].last_active_at(),
        )
        for sid in idle[:excess]:
            self._evict(sid, "max_tenants")
        if len(self._entries) <= self._max_tenants:
            self._warned_all_busy = False
        elif not self._warned_all_busy:
            self._warned_all_busy = True
            # Cache-wide, so not tagged with the tenant whose build triggered it.
            with _without_log_context():
                logger.warning(
                    "Every cached TAC is busy; holding more than the tenant limit "
                    "until some go idle",
                    size=len(self._entries),
                    max_tenants=self._max_tenants,
                )

    def _sweep(self) -> None:
        now = _monotonic()
        for sid, entry in list(self._entries.items()):
            if entry.tac.is_idle() and now - entry.last_active_at() >= self._idle_timeout:
                self._evict(sid, "idle")
        self._enforce_cap()
        for sid, until in list(self._unknown_until.items()):
            if now >= until:
                del self._unknown_until[sid]
        for sid, failure in list(self._failures.items()):
            # Kept for one more backoff period so a failure soon after doubles it.
            if now >= failure.retry_at + failure.backoff:
                del self._failures[sid]

    def _ensure_sweeper(self) -> None:
        if self._sweeper is None or self._sweeper.done():
            self._sweeper = asyncio.get_running_loop().create_task(self._sweep_forever())

    async def _sweep_forever(self) -> None:
        while True:
            await asyncio.sleep(self._sweep_interval)
            try:
                self._sweep()
            except Exception as e:
                logger.error("TAC instance cache sweep failed", **error_log_fields(e))


def create_tac_instance_cache(
    get_tac_configuration_for_account_sid: ConfigurationResolver[ContextT],
    configure_tac_instance: InstanceConfigurer[ContextT],
    *,
    max_tenants: int = 500,
    idle_timeout_seconds: float = 30 * 60,
    unknown_account_ttl_seconds: float = 60,
    build_retry_initial_backoff_seconds: float | _Unset = _UNSET,
    build_retry_max_backoff_seconds: float | _Unset = _UNSET,
    sweep_interval_seconds: float = 60,
) -> TACInstanceCache[ContextT]:
    """Create a cache that builds one TAC per Twilio account, on demand.

    Pass its `get_tac` to `TACFastAPIServer(get_tac=...)` to serve several
    accounts from one server.

    ```python
    async def lookup(account_sid: str) -> TACConfigurationResult[Tenant] | None:
        tenant = await db.tenants.get(account_sid)
        if tenant is None:
            return None
        return TACConfigurationResult(config=tenant.tac_config, context=tenant)


    def configure(tac: TAC, account_sid: str, tenant: Tenant) -> None:
        tac.register_channel(VoiceChannel(tac))
        tac.on_message_ready(make_agent(tenant))


    tenants = create_tac_instance_cache(
        get_tac_configuration_for_account_sid=lookup,
        configure_tac_instance=configure,
    )
    server = TACFastAPIServer(get_tac=tenants.get_tac)
    ```

    Args:
        get_tac_configuration_for_account_sid: Looks up an account. Returns a
            `TACConfigurationResult`, or `None` for an account that isn't a
            tenant; anything else raises `TypeError`. An account it reports as
            unknown loses any failure backoff. Its config is validated when the
            TAC is built, after the request's signature check. May be async.
        configure_tac_instance: Sets up a new TAC: registers its channels and
            callbacks. Called with the TAC, the Account SID and the resolver's
            `context` (`None` when the result has no context). May be async.
        max_tenants: How many TACs to keep. Above it, the least recently used
            idle TAC is evicted. A busy TAC is never evicted, so the cache can
            run over while every TAC is busy. About 7 KB per voice-only TAC
            and 25 KB with Conversation Orchestrator.
        idle_timeout_seconds: Evict a TAC idle this long. Idle means no
            request or voice call in progress.
        unknown_account_ttl_seconds: How long to remember that an account
            isn't a tenant, so repeated requests for it don't reach the resolver.
        build_retry_initial_backoff_seconds: Wait before retrying an account
            whose build failed (default 1). It doubles on each further failure,
            up to `build_retry_max_backoff_seconds` (default 60). Left unset,
            either one moves only to resolve a conflict with the other: the
            initial drops to the max, the max rises to the initial. Each wait
            is randomly shortened by up to half, so tenants that failed
            together don't all retry at once. Requests for the account raise
            while it waits; cached TACs are unaffected. A failure is forgotten
            at the first sweep after it has been quiet for one backoff period
            past its retry time, and a successful build resets it.
        build_retry_max_backoff_seconds: See `build_retry_initial_backoff_seconds`.
        sweep_interval_seconds: How often to look for idle TACs, at most
            2,147,483.647 seconds.

    An evicted or invalidated TAC is only forgotten, not shut down: a TAC the
    app still holds keeps working. `shutdown()` does not end live calls, so
    call it only after the server has stopped and open calls have drained.

    Every TAC it builds tags its callback URLs with `accountSid`. Every log
    record from the TAC, its clients, channels and providers carries
    `account_sid`, inside a request or not. The cache logs through the `tac`
    logger; when that has no handler yet, creating the cache configures it at
    `TWILIO_LOG_LEVEL` (default `INFO`).
    """
    return TACInstanceCache(
        get_tac_configuration_for_account_sid,
        configure_tac_instance,
        max_tenants=max_tenants,
        idle_timeout_seconds=idle_timeout_seconds,
        unknown_account_ttl_seconds=unknown_account_ttl_seconds,
        build_retry_initial_backoff_seconds=build_retry_initial_backoff_seconds,
        build_retry_max_backoff_seconds=build_retry_max_backoff_seconds,
        sweep_interval_seconds=sweep_interval_seconds,
    )
