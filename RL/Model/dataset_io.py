"""Atomic dataset.csv writes with an in-process row cache.

The live file is replaced only after the new file is flushed. A crash during
the write leaves the previous dataset.csv unchanged. No extra backup copies.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Sequence

# path -> (mtime_ns, fieldnames, rows). Survives manual_label reloads.
_CACHE: dict[str, tuple[int, tuple[str, ...], list[dict]]] = {}


def read_rows(path: Path, fieldnames: Sequence[str]) -> list[dict]:
    """Load rows. Reuses the last good parse while the file is unchanged."""
    path = Path(path)
    names = tuple(fieldnames)
    if not path.exists():
        return []

    key = str(path.resolve())
    mtime = path.stat().st_mtime_ns
    hit = _CACHE.get(key)
    if hit is not None and hit[0] == mtime and hit[1] == names:
        return hit[2]

    raw = path.read_bytes().replace(b"\x00", b"")
    reader = csv.reader(raw.decode("utf-8", errors="replace").splitlines())
    try:
        header = next(reader)
    except StopIteration:
        return []
    index = {name: position for position, name in enumerate(header)}
    if any(name not in index for name in ("symbol", "decided_at")):
        return []
    width = len(header)
    rows: list[dict] = []
    for cells in reader:
        # A crash can leave a half-written last line. Skip it.
        if len(cells) != width:
            continue
        symbol = cells[index["symbol"]]
        decided = cells[index["decided_at"]]
        if not symbol or not decided:
            continue
        rows.append({name: cells[index[name]] if name in index else "" for name in names})
    _CACHE[key] = (mtime, names, rows)
    return rows


def write_rows_atomic(path: Path, fieldnames: Sequence[str], rows: list[dict]) -> None:
    """Write the full CSV, fsync it, then replace dataset.csv in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = tuple(fieldnames)
    buffer = _csv_bytes(names, rows)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"{path.stem}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(buffer)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        replaced = True
        _fsync_file(path)
    except Exception:
        if not replaced:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    _CACHE[str(path.resolve())] = (path.stat().st_mtime_ns, names, rows)


def append_row_atomic(path: Path, fieldnames: Sequence[str], row: dict) -> None:
    """Add one new row. The existing file is not rewritten.

    The line is flushed before this returns. A crash before the flush leaves
    the previous rows untouched. A half line is ignored on the next read.
    """
    path = Path(path)
    names = tuple(fieldnames)
    if not path.exists() or path.stat().st_size == 0:
        write_rows_atomic(path, names, [row])
        return

    line = _csv_line(names, row)
    with path.open("rb+") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() > 0:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) not in (b"\n", b"\r"):
                handle.write(b"\n")
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())

    key = str(path.resolve())
    hit = _CACHE.get(key)
    if hit is not None and hit[1] == names:
        hit[2].append(row)
        _CACHE[key] = (path.stat().st_mtime_ns, names, hit[2])
    else:
        _CACHE.pop(key, None)


def write_text_atomic(path: Path, text: str) -> None:
    """Same replace-after-flush rule for the small meta file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"{path.stem}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        replaced = True
        _fsync_file(path)
    except Exception:
        if not replaced:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _csv_bytes(fieldnames: Sequence[str], rows: Sequence[dict]) -> bytes:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for item in rows:
        writer.writerow(item)
    return buffer.getvalue().encode("utf-8")


def _csv_line(fieldnames: Sequence[str], row: dict) -> bytes:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _fsync_file(path: Path) -> None:
    """Flush file data. Windows rejects fsync on a read-only handle."""
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
