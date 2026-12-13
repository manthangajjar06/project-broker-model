import asyncio
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kite_history import (
    TokenRejected,
    candle_from_bar,
    fetch_two_hour_candles,
    historical_url,
    instrument_from_chart_url,
    kite_get,
    parse_enctoken_text,
)


def _success(*bars):
    return 200, {"status": "success", "data": {"candles": list(bars)}}


def _bar(stamp: str) -> list:
    return [stamp, 1470, 1473.9, 1468, 1470, 100]


class DirectRequestTests(TestCase):
    def test_history_get_sends_the_enctoken_and_does_not_open_a_browser(self):
        captured = {}

        class Response:
            status = 200

            def read(self):
                return b'{"status":"success","data":{"candles":[]}}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(request, timeout=60):
            captured["authorization"] = request.get_header("Authorization")
            captured["url"] = request.full_url
            return Response()

        with patch("kite_history.urlopen", fake_urlopen):
            status, body = kite_get(
                "https://kite.zerodha.com/oms/instruments/historical/1270529/2hour?oi=1&from=2026-07-21&to=2026-07-29",
                "enctoken secret-value-not-a-real-token",
            )

        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "success")
        self.assertEqual(captured["authorization"], "enctoken secret-value-not-a-real-token")
        self.assertIn("/2hour", captured["url"])

    def test_a_sentence_is_not_saved_as_an_enctoken(self):
        self.assertEqual(parse_enctoken_text("please scan now"), "")
        self.assertEqual(parse_enctoken_text("123456"), "")
        self.assertTrue(parse_enctoken_text("enctoken " + ("a" * 20)).startswith("enctoken "))


class HistoryUrlTests(TestCase):
    def test_two_hour_url_matches_the_chart_request(self):
        url = historical_url("1270529", "IMN390", "2026-07-21", "2026-07-29")
        parsed = urlparse(url)
        self.assertEqual(parsed.path, "/oms/instruments/historical/1270529/2hour")
        self.assertEqual(
            parse_qs(parsed.query),
            {"user_id": ["IMN390"], "oi": ["1"], "from": ["2026-07-21"], "to": ["2026-07-29"]},
        )

    def test_instrument_token_is_the_last_number_in_the_chart_url(self):
        self.assertEqual(
            instrument_from_chart_url("https://kite.zerodha.com/chart/web/tvc/NSE/ICICIBANK/1270529"),
            "1270529",
        )

    def test_candle_keeps_the_exchange_timestamp_and_ohlcv(self):
        candle = candle_from_bar(["2026-07-21T09:15:00+0530", 1470, 1473.9, 1468, 1470, 20])
        self.assertEqual(candle["timestamp"], "2026-07-21T09:15:00+0530")
        self.assertEqual(candle["open"], 1470)
        self.assertEqual(candle["high"], 1473.9)
        self.assertEqual(candle["low"], 1468)
        self.assertEqual(candle["close"], 1470)
        self.assertEqual(candle["volume"], 20)


class HistoryFetchTests(TestCase):
    def test_pages_backward_until_the_requested_start(self):
        calls = []

        async def get(url: str):
            query = parse_qs(urlparse(url).query)
            calls.append((query["from"][0], query["to"][0]))
            start = query["from"][0]
            return _success(
                _bar(f"{start}T09:15:00+0530"),
                _bar(f"{start}T11:15:00+0530"),
                _bar(f"{start}T13:15:00+0530"),
            )

        candles = asyncio.run(
            fetch_two_hour_candles(
                get, "1270529", "IMN390", "2026-01-01", "2026-01-25",
                chunk_days=10, sleep=_no_sleep,
            )
        )

        self.assertEqual(
            calls,
            [("2026-01-16", "2026-01-25"), ("2026-01-06", "2026-01-15"), ("2026-01-01", "2026-01-05")],
        )
        self.assertEqual(len(candles), 9)
        self.assertEqual(candles[0]["timestamp"], "2026-01-01T09:15:00+0530")

    def test_rate_limit_is_retried(self):
        attempts = {"count": 0}

        async def get(_url: str):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return 429, {"status": "error", "message": "Too many requests"}
            return _success(_bar("2026-07-21T09:15:00+0530"), _bar("2026-07-21T11:15:00+0530"), _bar("2026-07-21T13:15:00+0530"))

        candles = asyncio.run(
            fetch_two_hour_candles(
                get, "1270529", "IMN390", "2026-07-21", "2026-07-29",
                sleep=_no_sleep, log=lambda _message: None,
            )
        )
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(len(candles), 3)

    def test_a_refused_long_window_is_split(self):
        calls = []

        async def get(url: str):
            query = parse_qs(urlparse(url).query)
            start, end = query["from"][0], query["to"][0]
            calls.append((start, end))
            if start == "2026-01-01" and end == "2026-02-09":
                return 400, {"status": "error", "message": "range too large"}
            return _success(_bar(f"{start}T09:15:00+0530"), _bar(f"{start}T11:15:00+0530"), _bar(f"{start}T13:15:00+0530"))

        candles = asyncio.run(
            fetch_two_hour_candles(
                get, "1270529", "", "2026-01-01", "2026-02-09",
                chunk_days=40, sleep=_no_sleep, log=lambda _message: None,
            )
        )
        self.assertEqual(calls[0], ("2026-01-01", "2026-02-09"))
        self.assertIn(("2026-01-01", "2026-01-20"), calls)
        self.assertIn(("2026-01-21", "2026-02-09"), calls)
        self.assertGreaterEqual(len(candles), 3)

    def test_rejected_session_stops_without_splitting(self):
        calls = {"count": 0}

        async def get(_url: str):
            calls["count"] += 1
            return 403, {"status": "error", "message": "Invalid enctoken"}

        with self.assertRaises(TokenRejected):
            asyncio.run(
                fetch_two_hour_candles(
                    get, "1270529", "IMN390", "2026-01-01", "2026-02-09",
                    chunk_days=40, sleep=_no_sleep,
                )
            )
        self.assertEqual(calls["count"], 1)


async def _no_sleep(_seconds: float) -> None:
    return None
