"""Verify ZERO external dependencies on legacy job 1/v2 or job 1/testing folders."""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORBIDDEN_PATTERNS = [
    r'parent\s*/\s*["\']testing["\']',
    r'parent\s*/\s*["\']v2["\']',
    r'sub testing',
    r'job 1[/\\]testing',
    r'job 1[/\\]v2',
]


def main() -> None:
    py_files = sorted(p for p in HERE.glob("*.py") if p.name != Path(__file__).name)
    violations: list[str] = []
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, stripped):
                    violations.append(f"{path.name}:{lineno}: matches {pat} -> {stripped}")
    if violations:
        raise SystemExit("FAIL: external legacy references found:\n" + "\n".join(violations))
    print(f"PASS: audited {len(py_files)} V3 scripts — zero references to legacy v2/ or testing/")


if __name__ == "__main__":
    main()
