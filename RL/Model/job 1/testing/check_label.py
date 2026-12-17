"""Add y_bounce_any on the testing copy and check the counts in updation.md.

Reads dataset_v2.csv in this folder. Writes the new column beside it.
Does not touch the live dataset or frozen_candidate.txt.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dataset_v2.csv"
OUT = HERE / "dataset_labeled.csv"
REPORT = HERE / "label_check.txt"

DROP = {"no_fill", "bad_entry", "nothing", "unresolved"}
BOUNCE = {"win", "premature_entry"}


def main() -> None:
    raw = pd.read_csv(SOURCE)
    raw["outcome_label"] = raw["outcome_label"].astype(str).str.strip()
    raw["y_bounce"] = raw["y_bounce"].astype(int)
    kept = raw.loc[~raw["outcome_label"].isin(DROP)].copy()

    labeled = raw.copy()
    labeled["y_bounce_any"] = pd.NA
    bounce = labeled["outcome_label"].isin(BOUNCE)
    loss = labeled["outcome_label"].eq("loss")
    labeled.loc[bounce, "y_bounce_any"] = 1
    labeled.loc[loss, "y_bounce_any"] = 0

    kept_any = labeled.loc[~labeled["outcome_label"].isin(DROP), "y_bounce_any"]
    wins = labeled.loc[labeled["outcome_label"].eq("win"), "y_bounce_any"]
    early = labeled.loc[labeled["outcome_label"].eq("premature_entry"), "y_bounce_any"]
    losses = labeled.loc[labeled["outcome_label"].eq("loss"), "y_bounce_any"]
    old_wins = kept.loc[kept["outcome_label"].eq("win"), "y_bounce"]
    old_early = kept.loc[kept["outcome_label"].eq("premature_entry"), "y_bounce"]
    old_losses = kept.loc[kept["outcome_label"].eq("loss"), "y_bounce"]

    counts = kept["outcome_label"].value_counts()
    n_win = int(counts.get("win", 0))
    n_early = int(counts.get("premature_entry", 0))
    n_loss = int(counts.get("loss", 0))
    n_ones = int(pd.to_numeric(kept_any, errors="coerce").sum())

    checks = [
        ("every win is 1", bool((wins == 1).all()) and len(wins) == n_win),
        ("every premature_entry is 1", bool((early == 1).all()) and len(early) == n_early),
        ("every loss is 0", bool((losses == 0).all()) and len(losses) == n_loss),
        ("ones equal win + premature_entry", n_ones == n_win + n_early),
        ("ones equal 1648", n_ones == 1648),
        ("old y_bounce still 1 only on win", bool((old_wins == 1).all()) and bool((old_early == 0).all()) and bool((old_losses == 0).all())),
        ("dropped rows have no y_bounce_any", bool(labeled.loc[labeled["outcome_label"].isin(DROP), "y_bounce_any"].isna().all())),
    ]

    lines = [
        f"rows {len(raw)}",
        f"kept {len(kept)}",
        f"win {n_win}",
        f"premature_entry {n_early}",
        f"loss {n_loss}",
        f"y_bounce_any ones {n_ones}",
        "",
    ]
    failed = False
    for name, ok in checks:
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        failed = failed or not ok

    labeled.to_csv(OUT, index=False)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
