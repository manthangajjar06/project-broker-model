"""Scan one NSE symbol's 2-hour history for untouched demand/supply zones.

Candles come from a direct request to Kite's history server (``/2hour``).
Brave is used only to log in and read the session. The only prompt is the
app code on Telegram. Zone detection still calls the existing scanner
functions directly. This job never starts or changes the live indicator
service, Tampermonkey script, model, or SQLite history database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


JOB_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = JOB_DIRECTORY.parent
API_DIRECTORY = PROJECT_DIRECTORY / "live_indicator" / "api"
OUTPUT_FILE = JOB_DIRECTORY / "zones.txt"

if str(JOB_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(JOB_DIRECTORY))
if str(API_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(API_DIRECTORY))

# These are the exact functions called by the existing fixed unified scanner.
from kite_history import (  # noqa: E402
    KiteSession,
    instrument_from_chart_url,
    open_direct_session,
    read_browser_session,
)
from scan_support_fixed import (  # noqa: E402
    WARMUP_BARS,
    build_zones,
    candidate_rows,
    detect_once,
    drop_forming_candle,
    prepare_dataframe,
    score_rows,
)


LOG = logging.getLogger("fresh_zone_scan")


@dataclass(frozen=True)
class ScanConfiguration:
    """One NSE symbol. The chart URL's last number is the Kite instrument token."""

    symbol: str = "NSE:ICICIBANK"
    chart_url: str = "https://kite.zerodha.com/chart/web/tvc/NSE/ICICIBANK/1270529"
    history_years: int = 2
    warmup_days: int = 90
    cdp_url: str = "http://127.0.0.1:9222"


@dataclass(frozen=True)
class SymbolScanResult:
    """Complete in-memory result of one successful symbol scan.

    This intentionally holds no batch-specific state. A later batch runner
    can call ``scan_symbol`` once per configured symbol and decide how to
    aggregate successful results and individual failures.
    """

    symbol: str
    scanned_at: pd.Timestamp
    scan_start: pd.Timestamp
    zones: list[dict[str, Any]]


def two_years_ago(now: pd.Timestamp, years: int) -> pd.Timestamp:
    """Return the same local date N years ago, including a safe leap-day case."""

    try:
        return now.replace(year=now.year - years)
    except ValueError:  # 29 February -> 28 February in a non-leap year.
        return now.replace(year=now.year - years, month=2, day=28)


def as_kolkata_naive(value: Any) -> pd.Timestamp:
    """Normalize an API timestamp for safe comparison with scanner timestamps."""

    timestamp = pd.Timestamp(value)
    return timestamp.tz_convert("Asia/Kolkata").tz_localize(None) if timestamp.tzinfo else timestamp


def find_fresh_zones(candles: list[dict[str, Any]], scan_start: pd.Timestamp, configuration: ScanConfiguration) -> list[dict[str, Any]]:
    """Run the same detector, lifecycle, and LightGBM scoring flow as /scan."""

    try:
        import lightgbm as lgb
    except ImportError as error:
        raise RuntimeError("LightGBM is required to validate zones. Install the existing live-indicator dependencies.") from error

    model_path = PROJECT_DIRECTORY / "live_indicator" / "model" / "model.txt"
    if not model_path.is_file():
        raise RuntimeError(f"The existing LightGBM model was not found: {model_path}")

    dataframe, dropped = prepare_dataframe(candles)
    dataframe = drop_forming_candle(dataframe)
    candidates = [candidate for candidate in detect_once(dataframe) if candidate["start_index"] >= WARMUP_BARS]
    zones = build_zones(dataframe, candidates, configuration.symbol)

    # Keep candidate and zone ordering identical, exactly as unified_server_fixed.py does.
    model = lgb.Booster(model_file=str(model_path))
    scores = score_rows(candidate_rows(dataframe, candidates), model)
    for zone, score in zip(zones, scores):
        zone["ml"] = score

    fresh_zones = [
        zone
        for zone in zones
        if zone["status"] == "fresh" and as_kolkata_naive(zone["formed_at"]) >= scan_start
    ]
    fresh_zones.sort(key=lambda zone: (zone["formed_at"], zone["pattern_type"], zone["leg_out_mode"]))
    LOG.info(
        "Processed %d candles (%d invalid/duplicate dropped); found %d fresh zones, all LightGBM-scored.",
        len(dataframe),
        dropped,
        len(fresh_zones),
    )
    return fresh_zones


def write_zones(result: SymbolScanResult) -> None:
    """Atomically replace zones.txt only after a complete successful scan."""

    display_symbol = result.symbol.split(":", maxsplit=1)[-1]
    lines = [
        f"{display_symbol} fresh-zone scan",
        f"Scanned at (Asia/Kolkata): {result.scanned_at.isoformat()}",
        f"Zone formation period: {result.scan_start.date()} through {result.scanned_at.date()}",
        f"Fresh zones found: {len(result.zones)}",
        "",
    ]
    for number, zone in enumerate(result.zones, start=1):
        lines.extend(
            [
                f"[{number}] {zone['pattern_type']} {zone['leg_out_mode']}",
                f"  Formed: {zone['formed_at']}",
                f"  Zone: {zone['zone_low']:.2f} - {zone['zone_high']:.2f}",
                f"  Entry: {zone['entry']['final_entry']:.2f}",
                "  Lifecycle: PENDING / UNTOUCHED (fresh zone)",
                f"  ML: {zone['ml']['label'].upper()} | acceptance probability: {zone['ml']['p_accept'] * 100:.2f}%",
                f"  Zone ID: {zone['zone_id']}",
                f"  Details: {json.dumps(zone, sort_keys=True, default=str)}",
                "",
            ]
        )

    temporary_file = OUTPUT_FILE.with_suffix(".txt.tmp")
    temporary_file.write_text("\n".join(lines), encoding="utf-8")
    temporary_file.replace(OUTPUT_FILE)


async def _candles_for(configuration: ScanConfiguration, session: KiteSession, start, end) -> list[dict[str, Any]]:
    token = instrument_from_chart_url(configuration.chart_url)
    symbol = configuration.symbol.split(":", maxsplit=1)[-1]
    return await session.candles(token, start, end, symbol=symbol)


async def scan_symbol(configuration: ScanConfiguration, session: KiteSession | None = None) -> SymbolScanResult:
    """Load 2-hour server candles for one symbol and return its fresh zones.

    Errors propagate to the caller. The batch runner records one symbol's
    failure and continues with the rest. A rejected Zerodha session still
    stops the whole batch.
    """

    scanned_at = pd.Timestamp.now(tz="Asia/Kolkata")
    scan_start = two_years_ago(scanned_at, configuration.history_years)
    warmup_start = scan_start - pd.Timedelta(days=configuration.warmup_days)

    if session is None:
        authorization, user_id = await read_browser_session(configuration.cdp_url)
        token = instrument_from_chart_url(configuration.chart_url)
        async with open_direct_session(authorization, user_id, token) as opened:
            candles = await _candles_for(configuration, opened, warmup_start, scanned_at)
    else:
        candles = await _candles_for(configuration, session, warmup_start, scanned_at)

    zones = find_fresh_zones(candles, scan_start.tz_localize(None), configuration)
    return SymbolScanResult(
        symbol=configuration.symbol,
        scanned_at=scanned_at,
        scan_start=scan_start,
        zones=zones,
    )


async def run(configuration: ScanConfiguration) -> int:
    """Run the one-symbol command and write its text result file."""

    result = await scan_symbol(configuration)
    write_zones(result)
    LOG.info("Saved complete scan result to %s", OUTPUT_FILE)
    return 0


def parse_arguments() -> ScanConfiguration:
    parser = argparse.ArgumentParser(description="Scan ICICIBANK's two-hour Kite history for fresh zones.")
    parser.add_argument("--cdp-url", default=ScanConfiguration.cdp_url, help="Brave remote-debugging URL (default: http://127.0.0.1:9222)")
    arguments = parser.parse_args()
    return ScanConfiguration(cdp_url=arguments.cdp_url)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return asyncio.run(run(parse_arguments()))
    except Exception as error:
        LOG.error("Fresh-zone scan failed: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
