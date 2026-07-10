"""A wrapper that fails an agent run over to a second provider.

`FallbackAgent` runs a primary agent and, if the primary's provider errors out (a
rate limit, an outage, a bad key — anything in ``retry_on``), retries the whole run on
a fallback agent built for a different provider. It is deliberately **not** an `Agent`
subclass: it isn't one provider, so it has no endpoint/auth/body of its own. It is only
*run-compatible* — it exposes ``run``, ``setup_cache``, and ``count_tokens`` — so it
drops into the same call sites as a real agent.
"""

import inspect
import logging
from collections.abc import Awaitable, Callable

from .messages import Message
from .results import AgentResult, CacheSetup

logger = logging.getLogger(__name__)

# A hook called when the primary fails and the run is about to retry on the fallback.
# It receives the primary's exception; returning an awaitable (an async callback) is
# awaited. Use it to count a metric, log structured data, or notify a monitoring system.
FailoverHook = Callable[[BaseException], Awaitable[None] | None]


class FallbackAgent:
    """Runs ``primary``; on a provider/API error, retries the whole run on ``fallback``.

    Failover happens at the ``run()`` boundary, not mid-loop. That matters: the fallback
    restarts from the caller's neutral ``messages``, never from the primary's half-built
    transcript, whose provider-specific ``Message.raw`` (Gemini thought signatures /
    OpenAI encrypted reasoning) the other provider could not parse. The consequence is
    that any tool already executed in the failed primary attempt **runs again** in the
    fallback — keep tools idempotent, or accept the replay. A tool *raising* does not
    trigger failover: the loop turns that into a result string, so the primary still
    finishes normally. Only the provider's own API errors fail over.

    ``retry_on`` is the tuple of exception types that trigger failover (typically
    ``(httpx.HTTPError,)``); anything else propagates unchanged. ``on_failover``, if
    given, is called with the primary's exception the moment a failover happens — the
    hook for logging it, counting a metric, or notifying a monitoring system (it may be
    sync or async; an async hook is awaited). A hook that raises is logged and ignored
    so a broken monitor never sinks the run.
    """

    def __init__(
        self,
        primary,
        fallback,
        *,
        retry_on: tuple[type[BaseException], ...],
        on_failover: FailoverHook | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.retry_on = retry_on
        self.on_failover = on_failover

    async def run(self, messages: list[Message]) -> AgentResult:
        """Run the primary; on a ``retry_on`` error, run the fallback from scratch.

        If the fallback also fails, its error propagates with the primary's attached as
        ``__cause__`` so both are visible in the traceback.
        """
        try:
            return await self.primary.run(messages)
        except self.retry_on as primary_error:
            logger.warning(
                "%s: primary %s failed (%s); failing over to %s",
                type(self).__name__,
                type(self.primary).__name__,
                primary_error,
                type(self.fallback).__name__,
            )
            await self._notify_failover(primary_error)
            try:
                return await self.fallback.run(messages)
            except Exception as fallback_error:
                raise fallback_error from primary_error

    async def _notify_failover(self, error: BaseException) -> None:
        """Call ``on_failover``, awaiting an async hook. A raising hook is swallowed."""
        if self.on_failover is None:
            return
        try:
            outcome = self.on_failover(error)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception as hook_error:
            logger.warning(
                "%s: on_failover hook raised (%s); ignoring",
                type(self).__name__,
                hook_error,
            )

    async def setup_cache(self, *, ttl_seconds: int) -> CacheSetup:
        """Prepare each provider's prefix cache; return the primary's ``CacheSetup``.

        Both are prepared so either agent can serve a run (a provider without explicit
        caching, e.g. OpenAI, no-ops). The fallback's setup errors are logged and then
        ignored — priming the fallback must never block the primary path.
        """
        setup = await self.primary.setup_cache(ttl_seconds=ttl_seconds)
        try:
            await self.fallback.setup_cache(ttl_seconds=ttl_seconds)
        except Exception as exc:
            logger.warning(
                "%s: fallback %s setup_cache failed (%s); ignoring",
                type(self).__name__,
                type(self.fallback).__name__,
                exc,
            )
        return setup

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Token count from the primary, falling back to the secondary on error."""
        try:
            return await self.primary.count_tokens(messages)
        except self.retry_on:
            return await self.fallback.count_tokens(messages)
