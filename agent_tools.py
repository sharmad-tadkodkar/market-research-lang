"""Research tools for the investment advisory agents.

The Market Research agent uses ``web_search`` to ground its stock shortlist in
current information. Search is best-effort: if no SERPER_API_KEY is configured
the helpers degrade gracefully and the agents fall back to model knowledge.

The Market Research and Depth Research agents also pull live market data from
Yahoo Finance via ``yfinance``: ``validate_ticker`` prunes phantom / wrong-exchange
symbols, and ``get_stock_metrics`` supplies real fundamentals, computed technicals
and analyst consensus so the per-stock reports run on facts rather than guesses.
All market-data helpers fail open / degrade gracefully when the network or a
ticker is unavailable.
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


# --------------------------------------------------------------------------- #
# Live market data (Yahoo Finance via yfinance)
# --------------------------------------------------------------------------- #
def _yf_symbol(ticker: str, market: str = "US") -> str:
    """Normalise a raw ticker to Yahoo Finance format.

    Indian tickers need an exchange suffix (``.NS`` for NSE); US tickers are
    already in Yahoo's format. A ticker that already carries a ``.`` suffix is
    left untouched.
    """
    sym = (ticker or "").strip().upper()
    if market == "India" and "." not in sym:
        return f"{sym}.NS"
    return sym


def _rsi(close, period: int = 14):
    """Wilder's RSI for the latest bar, or None if not enough data."""
    if len(close) <= period:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    last_loss = loss.iloc[-1]
    if last_loss == 0:
        return 100.0
    rs = gain.iloc[-1] / last_loss
    return round(100 - (100 / (1 + rs)), 1)


def _macd(close):
    """MACD line and signal for the latest bar (12/26/9), or (None, None)."""
    if len(close) < 35:
        return None, None
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    return round(macd_line.iloc[-1], 2), round(signal.iloc[-1], 2)


def _round(value, digits: int = 2):
    """Round numeric values, passing through None/non-numeric untouched."""
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def get_stock_metrics(ticker: str, market: str = "US") -> dict | None:
    """Fetch real fundamentals, computed technicals and analyst consensus.

    Returns a metrics dict on success, or ``None`` when data is unavailable so
    the Depth Research agent falls back to its own reasoning.
    """
    sym = _yf_symbol(ticker, market)
    try:
        import yfinance as yf

        tk = yf.Ticker(sym)
        info = tk.info or {}
        hist = tk.history(period="1y")
    except Exception:
        return None

    if not info and (hist is None or hist.empty):
        return None

    close = hist["Close"].dropna() if hist is not None and not hist.empty else None

    technicals: dict = {}
    if close is not None and len(close) > 0:
        last = close.iloc[-1]
        macd_line, macd_signal = _macd(close)
        sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
        sma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None
        hi_52w = close.max()
        lo_52w = close.min()
        mom_idx = -63 if len(close) > 63 else 0  # ~3 trading months
        momentum_3m = (last / close.iloc[mom_idx] - 1) * 100 if mom_idx else None
        technicals = {
            "last_close": _round(last),
            "rsi_14": _rsi(close),
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_posture": (
                None
                if macd_line is None
                else ("bullish" if macd_line > macd_signal else "bearish")
            ),
            "sma_50": _round(sma50),
            "sma_200": _round(sma200),
            "trend": (
                None
                if sma50 is None or sma200 is None
                else ("golden-cross (50>200)" if sma50 > sma200 else "death-cross (50<200)")
            ),
            "pct_below_52w_high": _round((last / hi_52w - 1) * 100) if hi_52w else None,
            "pct_above_52w_low": _round((last / lo_52w - 1) * 100) if lo_52w else None,
            "momentum_3m_pct": _round(momentum_3m),
        }

    roe = info.get("returnOnEquity")
    op_margin = info.get("operatingMargins")
    rev_growth = info.get("revenueGrowth")
    div_yield = info.get("dividendYield")
    fundamentals = {
        "trailing_pe": _round(info.get("trailingPE")),
        "price_to_book": _round(info.get("priceToBook")),
        "roe_pct": _round(roe * 100) if isinstance(roe, (int, float)) else None,
        "debt_to_equity": _round(info.get("debtToEquity")),
        "revenue_growth_yoy_pct": _round(rev_growth * 100) if isinstance(rev_growth, (int, float)) else None,
        "operating_margin_pct": _round(op_margin * 100) if isinstance(op_margin, (int, float)) else None,
        "market_cap": info.get("marketCap"),
        # yfinance returns dividendYield already expressed as a percentage.
        "dividend_yield_pct": _round(div_yield) if isinstance(div_yield, (int, float)) else None,
    }

    analyst = {
        "recommendation": info.get("recommendationKey"),
        "target_mean_price": _round(info.get("targetMeanPrice")),
        "num_analysts": info.get("numberOfAnalystOpinions"),
    }

    return {
        "symbol": sym,
        "currency": info.get("currency"),
        "fundamentals": fundamentals,
        "technicals": technicals,
        "analyst": analyst,
    }


def _fmt(value, suffix: str = "") -> str:
    """Render a metric value for the markdown block, or 'n/a'."""
    if value is None or value == "":
        return "n/a"
    if isinstance(value, (int, float)) and suffix == "" and abs(value) >= 1_000_000:
        return f"{value:,.0f}"
    return f"{value}{suffix}"


def format_metrics_block(metrics: dict | None) -> str:
    """Render a metrics dict into a compact markdown block for prompt injection.

    Returns an empty string when no metrics are available so callers can simply
    omit the block.
    """
    if not metrics:
        return ""
    f = metrics.get("fundamentals", {})
    t = metrics.get("technicals", {})
    a = metrics.get("analyst", {})
    cur = metrics.get("currency") or ""
    lines = [
        f"LIVE MARKET DATA — {metrics.get('symbol', '')} (source: Yahoo Finance)",
        "Fundamentals:",
        f"  - Trailing P/E: {_fmt(f.get('trailing_pe'))} | P/B: {_fmt(f.get('price_to_book'))}",
        f"  - ROE: {_fmt(f.get('roe_pct'), '%')} | Operating margin: {_fmt(f.get('operating_margin_pct'), '%')}",
        f"  - Revenue growth YoY: {_fmt(f.get('revenue_growth_yoy_pct'), '%')} | Debt-to-Equity: {_fmt(f.get('debt_to_equity'))}",
        f"  - Market cap: {_fmt(f.get('market_cap'))} {cur} | Dividend yield: {_fmt(f.get('dividend_yield_pct'), '%')}",
        "Technicals:",
        f"  - Last close: {_fmt(t.get('last_close'))} {cur} | RSI(14): {_fmt(t.get('rsi_14'))}",
        f"  - MACD: {_fmt(t.get('macd_line'))} vs signal {_fmt(t.get('macd_signal'))} ({_fmt(t.get('macd_posture'))})",
        f"  - SMA50: {_fmt(t.get('sma_50'))} | SMA200: {_fmt(t.get('sma_200'))} | Trend: {_fmt(t.get('trend'))}",
        f"  - vs 52w high: {_fmt(t.get('pct_below_52w_high'), '%')} | vs 52w low: {_fmt(t.get('pct_above_52w_low'), '%')} | 3m momentum: {_fmt(t.get('momentum_3m_pct'), '%')}",
        "Analyst consensus:",
        f"  - Recommendation: {_fmt(a.get('recommendation'))} | Mean target: {_fmt(a.get('target_mean_price'))} {cur} | Analysts: {_fmt(a.get('num_analysts'))}",
    ]
    return "\n".join(lines)


def validate_ticker(ticker: str, market: str = "US") -> bool:
    """Return True if *ticker* exists and is listed on the expected exchange.

    Fails open: any exception (e.g. transient network error) returns True so a
    genuine pick is never dropped on a hiccup — only confirmed-empty symbols are
    pruned.
    """
    sym = _yf_symbol(ticker, market)
    try:
        import yfinance as yf

        hist = yf.Ticker(sym).history(period="5d")
        return hist is not None and not hist.empty
    except Exception:
        return True
