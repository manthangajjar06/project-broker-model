"""Load 2-hour candles from Kite's history server.

The request is a direct HTTP GET, the same kind of call as the 1-minute history
loader. No browser is started. The enctoken stays in Windows Credential Manager.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Awaitable, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

LOG = logging.getLogger("kite_history")

IST = ZoneInfo("Asia/Kolkata")
INTERVAL = "2hour"
CHUNK_DAYS = 180
SMALLEST_CHUNK_DAYS = 30
REFERER = "https://kite.zerodha.com/static/chart/tradingview/chart.html"
HISTORY_ROOT = "https://kite.zerodha.com/oms/instruments/historical"
Get = Callable[[str], Awaitable[tuple[int, dict]]]


class HistoryError(RuntimeError):
    """Kite answered, but the 2-hour history could not be loaded."""


class TokenRejected(HistoryError):
    """Zerodha did not accept the logged-in session."""


def normalize_token(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    if not text or (" " in text and not text.lower().startswith("enctoken ")):
        return ""
    if text.lower().startswith("enctoken "):
        secret = text.split(" ", 1)[1].strip().strip('"').strip("'")
        return f"enctoken {secret}" if secret and " " not in secret else ""
    return f"enctoken {text}"


def parse_enctoken_text(value: str) -> str:
    """Accept a pasted authorization value. Short codes and sentences are ignored."""

    token = normalize_token(value or "")
    if not token.startswith("enctoken "):
        return ""
    secret = token.split(" ", 1)[1]
    if len(secret) < 20:
        return ""
    return token


def instrument_from_chart_url(chart_url: str) -> str:
    """The instrument token is the last number in the Kite chart URL."""

    segment = chart_url.rstrip("/").rsplit("/", 1)[-1]
    if not segment.isdigit():
        raise HistoryError(f"Chart URL has no Kite instrument token: {chart_url}")
    return segment


def historical_url(instrument: str, user_id: str, start: str, end: str) -> str:
    query = [("oi", "1"), ("from", start), ("to", end)]
    if user_id:
        query.insert(0, ("user_id", user_id))
    return f"{HISTORY_ROOT}/{instrument}/{INTERVAL}?{urlencode(query)}"


def iso_date(value: Any) -> str:
    if isinstance(value, str):
        return value[:10]
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(IST)
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raise HistoryError(f"Cannot read a calendar date from {value!r}.")


def add_days(iso: str, days: int) -> str:
    return (date.fromisoformat(iso) + timedelta(days=days)).isoformat()


def inclusive_days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days + 1


def decode_kite_body(text: str) -> dict:
    stripped = text.lstrip()
    if stripped.startswith("<") or stripped.lower().startswith("<!doctype"):
        return {"status": "error", "message": "Kite returned a web page instead of candle data."}
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return {"status": "error", "message": "Kite returned an unreadable response."}
    if isinstance(body, dict):
        return body
    return {"status": "error", "message": "Kite returned an unexpected response."}


def candle_from_bar(bar: Any) -> dict[str, Any] | None:
    """One Kite candle: [time, open, high, low, close, volume, ...]."""

    if not isinstance(bar, (list, tuple)) or len(bar) < 5:
        return None
    try:
        prices = [float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4])]
        volume = float(bar[5]) if len(bar) > 5 and bar[5] is not None else 0.0
    except (TypeError, ValueError):
        return None
    if not all(map(_finite, [*prices, volume])):
        return None
    return {
        "timestamp": str(bar[0]),
        "open": prices[0],
        "high": prices[1],
        "low": prices[2],
        "close": prices[3],
        "volume": volume,
    }


def _finite(value: float) -> bool:
    return value == value and value not in {float("inf"), float("-inf")}


def _message(body: dict) -> str:
    message = body.get("message") if isinstance(body, dict) else ""
    return str(message or "")


def session_rejected(status: int, body: dict) -> bool:
    if status in {401, 403}:
        return True
    lowered = _message(body).lower()
    return "enctoken" in lowered or "authorization" in lowered


@dataclass
class KiteSession:
    """One logged-in history client. The enctoken stays inside ``get``."""

    user_id: str
    get: Get

    async def confirm(self, instrument: str) -> None:
        end = datetime.now(IST).date()
        start = end - timedelta(days=7)
        url = historical_url(instrument, self.user_id, start.isoformat(), end.isoformat())
        status, body = await _request(self.get, url, asyncio.sleep, LOG.info)
        message = _message(body)
        if "Basic Authorization" in message:
            message = "Zerodha rejected the session. Log in to Kite again, then run the scan again."
        if session_rejected(status, body):
            raise TokenRejected(message or f"Zerodha rejected the session ({status}).")
        if status != 200 or body.get("status") != "success":
            raise HistoryError(message or f"Kite returned {status} while checking the session.")

    async def candles(self, instrument: str, start: Any, end: Any, symbol: str = "") -> list[dict[str, Any]]:
        return await fetch_two_hour_candles(self.get, instrument, self.user_id, start, end, symbol=symbol)


async def fetch_two_hour_candles(
    get: Get,
    instrument: str,
    user_id: str,
    start: Any,
    end: Any,
    *,
    symbol: str = "",
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    log: Callable[[str], None] = LOG.info,
    chunk_days: int = CHUNK_DAYS,
) -> list[dict[str, Any]]:
    """Walk backward from ``end`` to ``start``, one server window at a time."""

    start_iso = iso_date(start)
    end_iso = iso_date(end)
    if start_iso > end_iso:
        raise HistoryError(f"{symbol or instrument} history start {start_iso} is after {end_iso}.")

    merged: dict[str, dict[str, Any]] = {}
    cursor_end = end_iso
    while cursor_end >= start_iso:
        cursor_start = max(start_iso, add_days(cursor_end, -(chunk_days - 1)))
        rows = await _load_span(get, instrument, user_id, cursor_start, cursor_end, sleep, log, symbol or instrument)
        for row in rows:
            merged[row["timestamp"]] = row
        log(f"{symbol or instrument} {cursor_start} -> {cursor_end}: {len(rows)} two-hour candles")
        if cursor_start <= start_iso:
            break
        cursor_end = add_days(cursor_start, -1)
        await sleep(0.4)

    candles = [merged[key] for key in sorted(merged)]
    if len(candles) < 3:
        raise HistoryError(f"{symbol or instrument} returned {len(candles)} two-hour candles.")
    return candles


async def _load_span(get, instrument, user_id, start, end, sleep, log, symbol) -> list[dict[str, Any]]:
    status, body = await _request(get, historical_url(instrument, user_id, start, end), sleep, log)
    if session_rejected(status, body):
        message = _message(body)
        if "Basic Authorization" in message:
            message = "Zerodha rejected the session. Log in to Kite again, then run the scan again."
        raise TokenRejected(message or f"Zerodha rejected the session ({status}).")
    if status == 200 and body.get("status") == "success":
        rows = []
        for bar in (body.get("data") or {}).get("candles") or []:
            candle = candle_from_bar(bar)
            if candle is not None:
                rows.append(candle)
        return rows
    if status == 429:
        raise HistoryError(f"Kite rate limited the 2-hour history request for {symbol}.")
    if 400 <= status < 500 and inclusive_days(start, end) > SMALLEST_CHUNK_DAYS:
        log(f"{symbol} {start} -> {end} was refused ({_message(body) or status}); requesting a shorter range.")
        half = inclusive_days(start, end) // 2
        mid = add_days(start, half - 1)
        left = await _load_span(get, instrument, user_id, start, mid, sleep, log, symbol)
        await sleep(0.4)
        right = await _load_span(get, instrument, user_id, add_days(mid, 1), end, sleep, log, symbol)
        return left + right
    raise HistoryError(_message(body) or f"Kite returned {status} for {symbol} {start} to {end}.")


async def _request(get: Get, url: str, sleep, log) -> tuple[int, dict]:
    for _attempt in range(5):
        status, body = await get(url)
        if status != 429:
            return status, body
        log("Kite rate limited the 2-hour history request; waiting 3s.")
        await sleep(3)
    return 429, {"status": "error", "message": "rate limited"}


def kite_get(url: str, authorization: str) -> tuple[int, dict]:
    """GET one history URL. The enctoken is the Authorization header, same as the 1-minute loader."""

    request = Request(
        url,
        headers={
            "accept": "*/*",
            "accept-language": "en-US,en;q=0.8",
            "authorization": authorization,
            "user-agent": "Mozilla/5.0",
            "referer": REFERER,
        },
    )
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, decode_kite_body(response.read().decode("utf-8"))
    except HTTPError as error:
        return error.code, decode_kite_body(error.read().decode("utf-8", "replace"))
    except URLError as error:
        raise HistoryError(f"Could not reach Kite: {error.reason}") from error


def bind_get(authorization: str) -> Get:
    async def get(url: str) -> tuple[int, dict]:
        return await asyncio.to_thread(kite_get, url, authorization)

    return get


@asynccontextmanager
async def open_direct_session(authorization: str, user_id: str = "", confirm_instrument: str = "1270529"):
    """Check the enctoken with one history request, then reuse it for the scan."""

    token = normalize_token(authorization)
    if not token:
        raise TokenRejected(
            "Zerodha enctoken is missing. Log in to Kite in the debug Brave window, then run the scan again."
        )
    session = KiteSession(user_id=user_id, get=bind_get(token))
    await session.confirm(confirm_instrument)
    who = f" ({user_id})" if user_id else ""
    LOG.info("Zerodha session accepted for 2-hour history%s.", who)
    yield session


READ_TOKEN_JS = r"""
() => {
  function fromWindow(win) {
    try {
      const storage = win.localStorage;
      const direct = storage.getItem("enctoken");
      const userId = storage.getItem("user_id") || storage.getItem("public_id") || "";
      if (direct) return { token: direct, userId };
      for (let index = 0; index < storage.length; index += 1) {
        const key = storage.key(index) || "";
        const value = storage.getItem(key) || "";
        if (/enctoken/i.test(key) && value && !value.trim().startsWith("{") && !value.trim().startsWith("[")) {
          return { token: value, userId };
        }
        if (!value.includes("enctoken")) continue;
        try {
          const data = JSON.parse(value);
          const token = data && (data.enctoken || data.enc_token);
          if (token) return { token: String(token), userId: String(data.user_id || data.userId || userId || "") };
        } catch (_) {}
      }
    } catch (_) {}
    return null;
  }
  const found = fromWindow(window);
  if (found) return found;
  for (const frame of document.querySelectorAll("iframe")) {
    try {
      const inner = fromWindow(frame.contentWindow);
      if (inner) return inner;
    } catch (_) {}
  }
  return null;
}
"""


async def read_browser_session(cdp_url: str) -> tuple[str, str]:
    """Read the enctoken from the logged-in Kite tab. No chart is opened."""

    try:
        from playwright.async_api import async_playwright
    except ImportError as error:
        raise RuntimeError(
            "Playwright is not installed. Run: python -m pip install -r crone-job/requirements.txt"
        ) from error

    async with async_playwright() as playwright:
        browser = await playwright.chromium.connect_over_cdp(cdp_url)
        if not browser.contexts:
            raise RuntimeError("Brave did not expose a browser context over CDP.")
        context = browser.contexts[0]
        page = None
        for candidate in context.pages:
            if "kite.zerodha.com" in (candidate.url or ""):
                page = candidate
                break
        created = False
        if page is None:
            page = await context.new_page()
            created = True
            await page.goto("https://kite.zerodha.com/dashboard", wait_until="domcontentloaded", timeout=45_000)
        found = await page.evaluate(READ_TOKEN_JS) or {}
        if created and len(context.pages) > 1:
            await page.close()
    authorization = normalize_token(str(found.get("token") or ""))
    user_id = str(found.get("userId") or "").strip()
    if not authorization:
        raise TokenRejected(
            "Zerodha enctoken is missing. Log in to Kite in the debug Brave window, then run the scan again."
        )
    return authorization, user_id
