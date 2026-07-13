"""One small authenticated HTTP call, shared by the agents and the embedding client.

The ReAct loop and the embedding client both need the same thing: a POST that applies
the provider's auth, retries on 5xx, and surfaces the error body rather than a bare
status. It lives here as a free function so neither has to duplicate the retry logic.
"""

import asyncio
from collections.abc import Callable

import httpx

# Adds credentials (params or headers) to the httpx request kwargs, in place.
ApplyAuth = Callable[[dict], None]


async def request_json(
    method: str,
    url: str,
    *,
    apply_auth: ApplyAuth,
    timeout_seconds: float,
    json: dict | None = None,
    client: httpx.AsyncClient | None = None,
) -> httpx.Response:
    """Make one authenticated request, retrying on 5xx and raising the error body.

    Pass ``client`` to reuse an open connection (the loop does this across steps);
    otherwise a short-lived client is opened and closed here.
    """
    kwargs: dict = {} if json is None else {"json": json}
    apply_auth(kwargs)
    owns = client is None
    client = client or httpx.AsyncClient(timeout=timeout_seconds)
    try:
        resp = await client.request(method, url, **kwargs)
        for retry in range(1, 3):  # up to two retries on server-side failures
            if resp.status_code < 500:
                break
            await asyncio.sleep(2 ** (retry - 1))  # backoff 1s then 2s
            resp = await client.request(method, url, **kwargs)
        if resp.is_error:
            # Include the response body — a bare status code hides the reason.
            raise httpx.HTTPStatusError(
                f"{resp.status_code} {resp.reason_phrase}: {resp.text}",
                request=resp.request,
                response=resp,
            )
        return resp
    finally:
        if owns:
            await client.aclose()
