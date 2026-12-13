# NIFTY 100 fresh-zone scanner (crone-job)

Downloads the official NIFTY 100 list, opens Brave only to log in to Kite, and
asks Kite's history server for each stock's 2-hour candles
(`/oms/instruments/historical/{token}/2hour`). Charts are not opened or panned.
Every untouched (`fresh`) demand zone, scored by the LightGBM model, is
written to `zones_nifty100.txt`.

It reuses the scanner functions in `../live_indicator/api` and changes nothing
there (no live API, Tampermonkey script, model or zone-history changes).
Keep `crone-job/`, `live_indicator/`, and `telegram/` side by side.

Telegram must already be set up (`python telegram/setup.py`). You can start a
scan from Telegram with `/scan` (`python telegram/bot.py` must be running), or
nightly at 9:00 PM via `telegram/install_nightly_task.ps1`. When the scan
starts you get a Telegram message. If Kite needs an app code, the bot asks for
the six digits there (up to three tries, 180 seconds each). That is the only
prompt. When the batch finishes, Telegram
gets a short summary plus the zone details as chat messages.
The local `zones_nifty100.txt` report is still written on disk; a Telegram
delivery problem does not delete that file or change the scan result.

## Files

| File | Purpose |
|---|---|
| `run_nifty100.py` | **Main entry point** - login, resolve tokens, scan all symbols |
| `kite_login.py` | Saved-account login (passwords in Windows Credential Manager) |
| `kite_telegram.py` | Asks Telegram for the app code and submits it to Kite |
| `kite_history.py` | Asks Kite's `/2hour` history URL for candles |
| `kite_instruments.py` | Symbol -> Kite instrument token -> chart URL |
| `nifty100.py` | Downloads/validates the official NIFTY 100 constituents |
| `batch_scan.py` | Scans many symbols; one failure never stops the batch |
| `scan_fresh_zones.py` | Loads one symbol from Kite's `/2hour` URL (ICICIBANK -> `zones.txt`) |
| `tests/` | Unit tests |

## One-time setup

```
python -m pip install -r crone-job/requirements.txt
python -m pip install -r telegram/requirements.txt
python telegram/setup.py
```

Close Brave completely, then the scanner starts it with a debugging port and a
separate profile when a scan begins. Keep that window open while the scan runs.

## Run (from the project root)

```
python crone-job/run_nifty100.py --limit 3     # quick test, first 3 stocks
python crone-job/run_nifty100.py               # full NIFTY 100
```

If Brave is not logged in to Kite, saved passwords are used automatically and
the 6-digit app code is requested on Telegram. Later runs skip the app code
when the Brave profile is still logged in. The enctoken is read from that
window and is not saved.

| Option | Meaning |
|---|---|
| `--add-account` | Save another Kite User ID + password |
| `--list-accounts` | Show saved IDs in retry order |
| `--remove-account ID` | Delete a saved account |
| `--skip-login` | Don't check or perform login |
| `--cdp-url URL` | Non-default debugging address |
| `--limit N` | Scan only the first N symbols |

## Where credentials live (not in git)

| Secret | Location |
|---|---|
| Kite user IDs | `%USERPROFILE%\.kite_zone_scanner\accounts.json` (outside this repo) |
| Kite passwords | Windows Credential Manager via `keyring` (service `kite-zone-scanner`) |
| Telegram bot token / chat id | Project-root `.env` (gitignored) |
| App codes (TOTP) | Never stored |

Do not put passwords in `app.json`, project JSON files, or the git repo.

Results are written to `crone-job/zones_nifty100.txt` only when the batch
finishes. Exit code 2 means at least one symbol failed (listed in the file).

## Troubleshooting

* `ECONNREFUSED 127.0.0.1:9222` - Brave is not running with the debugging port.
* `Zerodha enctoken is missing` or `Zerodha rejected the session` - log in
  again in the debug Brave window. The scan asks on Telegram if an app code
  is needed.
* Symbols under "NO KITE TOKEN" were renamed/delisted on Kite.

## Tests

```
python -m unittest discover -s crone-job/tests
```
