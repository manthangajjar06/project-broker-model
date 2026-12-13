import asyncio
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scan_fresh_zones import ScanConfiguration, SymbolScanResult, run, scan_symbol


class SingleSymbolScanTests(TestCase):
    def test_run_delegates_to_reusable_symbol_scan_then_writes_result(self):
        configuration = ScanConfiguration()
        result = SymbolScanResult(
            symbol=configuration.symbol,
            scanned_at=pd.Timestamp("2026-11-01 20:00", tz="Asia/Kolkata"),
            scan_start=pd.Timestamp("2024-11-01 20:00", tz="Asia/Kolkata"),
            zones=[],
        )

        with (
            patch("scan_fresh_zones.scan_symbol", new=AsyncMock(return_value=result)) as scan_symbol,
            patch("scan_fresh_zones.write_zones") as write_zones,
        ):
            exit_code = asyncio.run(run(configuration))

        self.assertEqual(exit_code, 0)
        scan_symbol.assert_awaited_once_with(configuration)
        write_zones.assert_called_once_with(result)

    def test_scan_symbol_asks_the_session_for_two_hour_candles(self):
        configuration = ScanConfiguration()
        seen = {}

        class Session:
            async def candles(self, instrument, start, end, symbol=""):
                seen["instrument"] = instrument
                seen["symbol"] = symbol
                seen["start"] = start
                seen["end"] = end
                return []

        with (
            patch("scan_fresh_zones.find_fresh_zones", return_value=[]) as find_fresh_zones,
            patch("scan_fresh_zones.open_direct_session") as open_direct_session,
        ):
            result = asyncio.run(scan_symbol(configuration, session=Session()))

        open_direct_session.assert_not_called()
        self.assertEqual(seen["instrument"], "1270529")
        self.assertEqual(seen["symbol"], "ICICIBANK")
        self.assertEqual(result.symbol, "NSE:ICICIBANK")
        self.assertEqual(result.zones, [])
        find_fresh_zones.assert_called_once()
        self.assertEqual(find_fresh_zones.call_args.args[0], [])


if __name__ == "__main__":
    import unittest

    unittest.main()
