"""Shared CLI helper: pick the provider for an example from the command line.

Every example resolves its provider from a ``--provider/-p NAME`` flag (default:
gemini) and reads that provider's API key from the environment. The flag is stripped
from the returned args, so an example's own positional argument (a query, some text)
is unaffected.
"""

import os
import sys

from llmka import Provider

# Provider -> the environment variable holding its API key.
_API_KEY_ENV = {
    Provider.GEMINI: "GEMINI_API_KEY",
    Provider.OPENAI: "OPENAI_API_KEY",
}


def cli_provider(argv: list[str] | None = None) -> tuple[Provider, str, list[str]]:
    """Resolve ``--provider/-p NAME`` (default gemini) to a provider + API key.

    Returns the chosen provider, its API key from the environment, and the remaining
    positional arguments (the flag and its value are removed).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    provider = Provider.GEMINI
    for flag in ("--provider", "-p"):
        if flag in args:
            i = args.index(flag)
            name = args[i + 1] if i + 1 < len(args) else ""
            try:
                provider = Provider(name.lower())
            except ValueError:
                choices = "/".join(p.value for p in Provider)
                raise SystemExit(f"--provider expects one of: {choices}") from None
            del args[i : i + 2]

    env = _API_KEY_ENV[provider]
    try:
        api_key = os.environ[env]
    except KeyError:
        raise SystemExit(f"set {env} to use provider {provider.value!r}") from None
    return provider, api_key, args
