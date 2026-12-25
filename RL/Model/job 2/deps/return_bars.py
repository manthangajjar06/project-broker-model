"""First fill bar after each zone decided before 2024.

Uses the same entry-fill rule as manual_label._entry_fills.
Does not read rows from 2024 onward. Does not change the frozen model.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RL = HERE.parents[2]
sys.path.insert(0, str(RL))

from Model.clock import known_clock  # noqa: E402
from Model.fill import ClosedCandle  # noqa: E402
from Model.load import csv_path, load_bars  # noqa: E402
from Model.manual_label import _entry_fills  # noqa: E402
from entry import Plan  # noqa: E402

SOURCE = HERE / "dataset_labeled.csv"
OUT = HERE / "return_bars.csv"
REPORT = HERE / "return_bar_report.txt"
CUTOFF = pd.Timestamp("2024-01-01")
FILLED = {"win", "loss", "premature_entry"}
CHECKED = FILLED | {"no_fill"}


def _clock(bar) -> datetime | None:
    return known_clock(bar)


def _first_fill(bars, zone_end: int, entry: float, stop: float, target: float) -> int | None:
    plan = Plan(entry=float(entry), stop=float(stop), target=float(target))
    for index in range(zone_end + 1, len(bars)):
        bar = bars[index]
        candle = ClosedCandle(
            index=index,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            session_open=bar.time == "09:15:00",
            date=bar.date,
            time=bar.time,
        )
        if _entry_fills(candle, plan):
            return index
    return None


def main() -> None:
    raw = pd.read_csv(SOURCE)
    raw["decided_at"] = pd.to_datetime(raw["decided_at"])
    pre = raw.loc[raw["decided_at"] < CUTOFF].copy()
    del raw
    pre["outcome_label"] = pre["outcome_label"].astype(str).str.strip()
    work = pre.loc[pre["outcome_label"].isin(CHECKED)].copy()

    rows_out: list[dict] = []
    clock_miss = 0
    missing_file = 0
    symbols = sorted(work["symbol"].astype(str).str.upper().unique())
    print(f"symbols {len(symbols)}  rows {len(work)}", flush=True)

    for number, symbol in enumerate(symbols, start=1):
        path = csv_path(symbol)
        if not path.is_file():
            missing_file += int((work["symbol"].str.upper() == symbol).sum())
            print(f"{number}/{len(symbols)} {symbol} missing file", flush=True)
            continue
        bars = load_bars(path, use_cache=False)
        part = work.loc[work["symbol"].str.upper() == symbol]
        print(f"{number}/{len(symbols)} {symbol} rows {len(part)} bars {len(bars)}", flush=True)
        for row in part.itertuples(index=False):
            zone_end = int(row.zone_end)
            decided = pd.Timestamp(row.decided_at).to_pydatetime()
            clock_ok = False
            if 0 <= zone_end < len(bars):
                clock = _clock(bars[zone_end])
                clock_ok = clock == decided
            if not clock_ok:
                clock_miss += 1
            fill_at = None
            if clock_ok:
                fill_at = _first_fill(bars, zone_end, row.entry, row.stop, row.target)
            fill_bar = None if fill_at is None else bars[fill_at]
            fill_close = None if fill_bar is None else _clock(fill_bar)
            rows_out.append(
                {
                    "symbol": symbol,
                    "decided_at": decided.strftime("%Y-%m-%d %H:%M:%S"),
                    "zone_start": int(row.zone_start),
                    "zone_end": zone_end,
                    "outcome_label": row.outcome_label,
                    "y_bounce_any": row.y_bounce_any,
                    "entry": row.entry,
                    "stop": row.stop,
                    "target": row.target,
                    "clock_ok": int(clock_ok),
                    "return_index": "" if fill_at is None else fill_at,
                    "return_date": "" if fill_bar is None else fill_bar.date,
                    "return_time": "" if fill_bar is None else fill_bar.time,
                    "return_close": "" if fill_close is None else fill_close.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

    found = pd.DataFrame(rows_out)
    found.to_csv(OUT, index=False)

    filled = found.loc[found["outcome_label"].isin(FILLED)]
    quiet = found.loc[found["outcome_label"].eq("no_fill")]
    filled_hit = filled["return_index"].astype(str).str.len().gt(0) & filled["clock_ok"].eq(1)
    quiet_hit = quiet["return_index"].astype(str).str.len().gt(0)

    abb = found.loc[
        found["symbol"].eq("ABB")
        & found["decided_at"].eq("2018-04-23 11:15:00")
        & found["entry"].astype(float).round(2).eq(1009.10)
    ]
    abb_line = "ABB 23 Apr 2018 not in the pre-2024 rows"
    abb_ok = False
    if len(abb) == 1:
        abb_line = (
            f"ABB 23 Apr 2018 return {abb.iloc[0]['return_date']} {abb.iloc[0]['return_time']} "
            f"close {abb.iloc[0]['return_close']} index {abb.iloc[0]['return_index']}"
        )
        abb_ok = str(abb.iloc[0]["return_date"]) == "2018-05-04"

    lines = [
        f"pre-2024 checked rows {len(found)}",
        f"filled {len(filled)}  with a return bar {int(filled_hit.sum())}",
        f"no_fill {len(quiet)}  unexpected fill {int(quiet_hit.sum())}",
        f"clock mismatches {clock_miss}",
        f"missing price files {missing_file}",
        abb_line,
        f"{'PASS' if abb_ok else 'FAIL'}  ABB return is 4 May 2018",
        f"{'PASS' if int(filled_hit.sum()) == len(filled) and len(filled) else 'FAIL'}  every filled row has a return bar",
        f"{'PASS' if int(quiet_hit.sum()) == 0 else 'FAIL'}  no_fill rows do not fill",
        f"{'PASS' if clock_miss == 0 else 'FAIL'}  zone end clock matches decided_at",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    if not all(line.startswith("PASS") or not line[:4].isupper() or line.startswith("FAIL") for line in lines):
        pass
    if any(line.startswith("FAIL") for line in lines):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
