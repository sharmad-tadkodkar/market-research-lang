"""Research tools for the investment advisory agents.

The Market Research agent uses ``web_search`` to ground its stock shortlist in
current information. Search is best-effort: if no SERPER_API_KEY is configured
the helpers degrade gracefully and the agents fall back to model knowledge.
"""

import os

from dotenv import load_dotenv

load_dotenv(override=True)


def _get_serper():
    """Return a configured Serper wrapper, or None if no key is available."""
    if not os.getenv("SERPER_API_KEY"):
        return None
    try:
        from langchain_community.utilities import GoogleSerperAPIWrapper

        return GoogleSerperAPIWrapper()
    except Exception:
        return None


_serper = _get_serper()


def web_search(query: str) -> str:
    """Run a web search and return a text blob of results.

    Returns an empty string when search is unavailable so callers can simply
    fall back to the model's own knowledge.
    """
    if _serper is None:
        return ""
    try:
        return _serper.run(query)
    except Exception as exc:  # pragma: no cover - network dependent
        return f"[search unavailable: {exc}]"


def gather_market_context(segment: str) -> str:
    """Collect a small bundle of search context for a market segment."""
    if _serper is None:
        return ""

    queries = [
        f"best listed stocks in {segment} sector value chain",
        f"{segment} industry leading public companies tickers fundamentals",
    ]
    chunks = []
    for q in queries:
        result = web_search(q)
        if result:
            chunks.append(f"### Search: {q}\n{result}")
    return "\n\n".join(chunks)
