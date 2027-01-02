#!/usr/bin/env python3
"""
01_find_copies.py  --  READ-ONLY search for other copies of your dataset.

It looks for:
  A) any file (whatever its name/extension: .tmp, .bak, ~, no extension...) that
     starts with your CSV header  ->  other copies of dataset.csv, and tells you
     how many rows each has compared with the (half) file you have now.
  B) recently modified files that contain your column names (decided_at,
     outcome_label, path_notes ...)  ->  the app's real "source of truth"
     (a JSON / SQLite / JSONL file the CSV may be generated from).
  C) a list of recently modified data-like files.

Usage (PowerShell; run as Administrator so it can also read the Recycle Bin):
    python 01_find_copies.py --like "D:\\path\\to\\dataset.csv" --out "E:\\recovery"

Optional extra roots (e.g. a mounted shadow copy):
    python 01_find_copies.py C:\\shadow_mount --like ... --out ...

It never writes anything except the report file inside --out.
"""
import argparse, csv, os, string, sys, time
from datetime import datetime

SKIP_DIRS = {"windows", "program files", "program files (x86)", "$winreagent",
             "system volume information", "node_modules", "site-packages",
             "__pycache__", ".git", "winsxs", "$windows.~bt", "$windows.~ws"}
BIN_EXT = {".exe", ".dll", ".sys", ".mui", ".png", ".jpg", ".jpeg", ".gif", ".mp3",
           ".mp4", ".mkv", ".avi", ".mov", ".iso", ".msi", ".cab", ".pyc", ".pyd",
           ".so", ".whl", ".ttf", ".otf", ".woff", ".woff2", ".lnk", ".ico", ".zip",
           ".7z", ".rar", ".gz", ".vhd", ".vhdx", ".vmdk", ".etl", ".dat"}
DATA_EXT = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".sqlite", ".sqlite3", ".db",
            ".parquet", ".pkl", ".pickle", ".feather", ".bak", ".tmp", ".log", ".txt",
            ".xlsx", ".xls", ".old", ".orig", ".swp"}
TOKENS = [b"outcome_label", b"decided_at", b"path_notes", b"y_bounce", b"zone_start"]
DEFAULT_SIG = b"symbol,decided_at,resolved_at,split,zone_start"
MAX_DEPTH = 40


def walk(root):
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name.lower() in SKIP_DIRS or depth >= MAX_DEPTH:
                            continue
                        stack.append((e.path, depth + 1))
                    elif e.is_file(follow_symlinks=False):
                        yield e
                except OSError:
                    continue


def csv_stats(path, size, ncols):
    rows = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            rows += b.count(b"\n")
        f.seek(max(0, size - 65536))
        tail = f.read()
    ends_nl = tail.endswith(b"\n")
    lines = [l for l in tail.replace(b"\r", b"").split(b"\n") if l]
    last = lines[-1] if lines else b""
    try:
        nf = len(next(csv.reader([last.decode("utf-8", "replace")])))
    except Exception:
        nf = -1
    data_rows = rows - 1 + (0 if ends_nl else 1)
    return data_rows, last.split(b",", 1)[0].decode("ascii", "replace"), nf, ends_nl


def fmt_time(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", help="folders/drives to scan (default: all fixed drives)")
    ap.add_argument("--like", help="path to the half dataset.csv you still have")
    ap.add_argument("--days", type=int, default=7, help="'recent' window in days (default 7)")
    ap.add_argument("--out", default=".", help="folder for the report (use ANOTHER drive)")
    a = ap.parse_args()

    sig, ncols, base_rows, base_size = DEFAULT_SIG, None, None, None
    if a.like:
        with open(a.like, "rb") as f:
            header = f.readline().rstrip(b"\r\n")
        sig = header[:80]
        ncols = len(next(csv.reader([header.decode("utf-8")])))
        base_size = os.path.getsize(a.like)
        base_rows = csv_stats(a.like, base_size, ncols)[0]
        print(f"[base] {a.like}: {base_rows} rows, {ncols} columns")

    roots = a.roots
    if not roots:
        if os.name != "nt":
            sys.exit("Give at least one root folder.")
        roots = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "find_copies_report.txt")

    now = time.time()
    cands, sidecars, recent = [], [], []
    n = 0
    t0 = time.time()
    for root in roots:
        print(f"[scan] {root}")
        for e in walk(root):
            n += 1
            if n % 50000 == 0:
                print(f"   ...{n} files checked ({int(time.time() - t0)}s)", file=sys.stderr)
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            size, mtime = st.st_size, st.st_mtime
            ext = os.path.splitext(e.name)[1].lower()
            is_recent = (now - mtime) <= a.days * 86400
            if is_recent and ext in DATA_EXT:
                recent.append((mtime, size, e.path))
            if size < 20000 or ext in BIN_EXT or size > 8 << 30:
                continue
            want = (1 << 20) if (is_recent and size <= 2 << 30) else 4096
            try:
                with open(e.path, "rb") as f:
                    head = f.read(want)
            except OSError:
                continue
            if sig in head[:4096]:
                try:
                    cands.append((mtime, size, e.path, csv_stats(e.path, size, ncols)))
                except OSError:
                    pass
            elif is_recent:
                hit = [t.decode() for t in TOKENS if t in head]
                if hit:
                    sidecars.append((mtime, size, e.path, hit))

    lines = []
    P = lines.append
    P(f"Report generated {fmt_time(now)}; scanned {n} files in {roots}")
    P("")
    P("=== A) Files that START WITH YOUR CSV HEADER (other copies of the dataset) ===")
    if not cands:
        P("  none found")
    for mtime, size, path, (rows, last_sym, nf, ends_nl) in sorted(cands, reverse=True):
        flag = ""
        if base_rows is not None:
            if rows > base_rows:
                flag = f"  <== MORE ROWS than your base file (+{rows - base_rows})"
            elif rows == base_rows and size == base_size:
                flag = "  (same size as your base file)"
        ok = "" if (ncols is None or nf == ncols) else f"  [last row has {nf} fields: truncated?]"
        P(f"  {fmt_time(mtime)}  {size / 1e6:9.2f} MB  rows={rows:<6} last_symbol={last_sym:<12}{flag}{ok}")
        P(f"      {path}")
    P("")
    P("=== B) Recently modified files containing your column names (possible real data store) ===")
    if not sidecars:
        P("  none found")
    for mtime, size, path, hit in sorted(sidecars, reverse=True)[:60]:
        P(f"  {fmt_time(mtime)}  {size / 1e6:9.2f} MB  tokens={','.join(hit)}")
        P(f"      {path}")
    P("")
    P(f"=== C) Data-like files modified in the last {a.days} days (newest 60) ===")
    for mtime, size, path in sorted(recent, reverse=True)[:60]:
        P(f"  {fmt_time(mtime)}  {size / 1e6:9.2f} MB  {path}")

    text = "\n".join(lines)
    print("\n" + text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n[report saved] {out_path}")


if __name__ == "__main__":
    main()
