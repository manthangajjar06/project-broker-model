"""Build and verify the reproducible Google Colab code package for IMC.

Creates `inter_model_comm_code.zip` inside the isolated inter-model
communication workspace (`RL/Model/inter model communication/`) with:
- Required `RL/` root helper (`RL/entry.py`), frozen zone scorer
  (`model.txt` for `Model.predict.load_frozen_model`), and transitive
  `RL/Model/*.py` helpers (never `RL/data/`).
- Isolated IMC scripts (including V2 Phase A modules), docs
  (`implementation_plan.md`, `steps.md`, `investigation_report_v2.md`), Colab
  notebook (`inter_model_comm_colab.ipynb`), top-level `*.json` configs,
  top-level `*.txt` reports (`v2_phase_a_report.txt`, etc., while excluding
  regenerable top-level CSVs like `v2_causal_pre2024.csv`),
  `artifacts/holdout_bundle/*`, and
  `feedback/sample_blind_replay_snapshot.json` (when present).
- Isolated `job 2` top-level `*.py`, `*.csv`, `*.json`, `*.txt`, and `deps/*`
  so Google Colab runs V1 Steps 1-5 and V2 Phase A identically and standalone
  without bundling large unused model binaries or diagnostic PNGs.

Usage:
    python build_colab_package.py
    python build_colab_package.py --verify-extract
    python build_colab_package.py --verify-only
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from imc_paths import (
    ARTIFACTS_DIR,
    FEEDBACK_DIR,
    IMC_DIR,
    JOB2_DEPS_DIR,
    JOB2_DIR,
    RL_ROOT,
)

OUT_ZIP: Path = IMC_DIR / "inter_model_comm_code.zip"
FIXED_ZIP_TIME: tuple[int, int, int, int, int, int] = (2024, 1, 1, 0, 0, 0)

IMC_ARC_PREFIX: str = "RL/Model/inter model communication"
JOB2_ARC_PREFIX: str = f"{IMC_ARC_PREFIX}/{JOB2_DIR.name}"
JOB2_DEPS_ARC_PREFIX: str = f"{JOB2_ARC_PREFIX}/{JOB2_DEPS_DIR.name}"

CORE_MODEL_SEEDS: tuple[str, ...] = (
    "__init__.py",
    "load.py",
    "clock.py",
    "fill.py",
    "higher.py",
    "snapshot.py",
    "manual_label.py",
)

REQUIRED_ARCHIVE_ENTRIES: tuple[str, ...] = (
    "RL/entry.py",
    "RL/RL/src/model/model.txt",
    "RL/Model/load.py",
    f"{IMC_ARC_PREFIX}/imc_paths.py",
    f"{IMC_ARC_PREFIX}/imc_contracts.py",
    f"{IMC_ARC_PREFIX}/imc_simulators.py",
    f"{IMC_ARC_PREFIX}/imc_signal_bridge.py",
    f"{IMC_ARC_PREFIX}/train_decision_model.py",
    f"{IMC_ARC_PREFIX}/predict_imc.py",
    f"{IMC_ARC_PREFIX}/export_imc_bundle.py",
    f"{IMC_ARC_PREFIX}/holdout_imc.py",
    f"{IMC_ARC_PREFIX}/imc_feedback_loop.py",
    f"{IMC_ARC_PREFIX}/test_imc_integrity.py",
    f"{IMC_ARC_PREFIX}/v2_validation_utils.py",
    f"{IMC_ARC_PREFIX}/v2_decoupled_simulators.py",
    f"{IMC_ARC_PREFIX}/v2_expand_pre2024_dataset.py",
    f"{IMC_ARC_PREFIX}/test_v2_integrity.py",
    f"{IMC_ARC_PREFIX}/v2_htf_zones.py",
    f"{IMC_ARC_PREFIX}/v2_footprint_sector.py",
    f"{IMC_ARC_PREFIX}/v2_feature_stability.py",
    f"{IMC_ARC_PREFIX}/v2_causal_bounce_dataset.py",
    f"{IMC_ARC_PREFIX}/v2_train_causal_bounce.py",
    f"{IMC_ARC_PREFIX}/v2_train_targets.py",
    f"{IMC_ARC_PREFIX}/test_v2_phase_b_integrity.py",
    f"{IMC_ARC_PREFIX}/v2_sequences.py",
    f"{IMC_ARC_PREFIX}/v2_train_ensemble.py",
    f"{IMC_ARC_PREFIX}/v2_selective_aplus.py",
    f"{IMC_ARC_PREFIX}/v2_exit_bandit.py",
    f"{IMC_ARC_PREFIX}/test_v2_phase_c_integrity.py",
    f"{IMC_ARC_PREFIX}/v2_holdout.py",
    f"{IMC_ARC_PREFIX}/inter_model_comm_colab.ipynb",
)

REQUIRED_IMPORT_MODULES: tuple[str, ...] = (
    "imc_paths",
    "imc_contracts",
    "imc_simulators",
    "predict_imc",
    "imc_feedback_loop",
    "v2_validation_utils",
    "v2_decoupled_simulators",
    "v2_expand_pre2024_dataset",
    "v2_htf_zones",
    "v2_footprint_sector",
    "v2_feature_stability",
    "v2_causal_bounce_dataset",
    "v2_train_causal_bounce",
    "v2_train_targets",
    "v2_sequences",
    "v2_train_ensemble",
    "v2_selective_aplus",
    "v2_exit_bandit",
    "v2_holdout",
)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ipynb_checkpoints",
        "_selftest_tmp",
    }
)

EXCLUDED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".zip", ".rar")


def _to_posix(rel: str | Path) -> str:
    return str(rel).replace("\\", "/").lstrip("/")


def _is_excluded_arcname(arcname: str) -> bool:
    """Return True if an archive entry must never enter the Colab zip."""
    norm = _to_posix(arcname)
    lower = norm.lower()
    parts = [p.lower() for p in norm.split("/") if p]

    if lower.startswith("rl/data/") or lower == "rl/data":
        return True
    if "/data/nse_" in lower or lower.startswith("data/nse_"):
        return True
    if any(p in EXCLUDED_DIR_NAMES for p in parts):
        return True
    if lower.endswith(EXCLUDED_SUFFIXES):
        return True
    return False


def _extract_imported_modules(py_path: Path) -> set[str]:
    """Parse a Python source file and return all imported module names."""
    source = py_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(py_path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _discover_core_model_files() -> list[Path]:
    """Return sorted transitive `RL/Model/*.py` files required at runtime."""
    model_dir = RL_ROOT / "Model"
    available: dict[str, Path] = {
        p.stem: p for p in sorted(model_dir.glob("*.py")) if p.is_file()
    }

    selected: set[str] = set()
    queue: list[Path] = []

    def enqueue_stem(stem: str) -> None:
        if stem in available and stem not in selected:
            selected.add(stem)
            queue.append(available[stem])

    for seed_name in CORE_MODEL_SEEDS:
        enqueue_stem(Path(seed_name).stem)

    scan_files: list[Path] = []
    entry_py = RL_ROOT / "entry.py"
    if entry_py.is_file():
        scan_files.append(entry_py)
    for folder in (IMC_DIR, JOB2_DIR, JOB2_DEPS_DIR):
        if folder.is_dir():
            scan_files.extend(sorted(folder.glob("*.py")))

    for src_py in scan_files:
        for mod in _extract_imported_modules(src_py):
            if mod.startswith("Model."):
                enqueue_stem(mod.split(".", 2)[1])

    while queue:
        current = queue.pop(0)
        for mod in _extract_imported_modules(current):
            if mod.startswith("Model."):
                enqueue_stem(mod.split(".", 2)[1])
            elif mod in available:
                enqueue_stem(mod)

    return [available[stem] for stem in sorted(selected)]


def collect_package_files() -> list[tuple[Path, str]]:
    """Collect and deterministically sort `(src_path, arcname)` pairs for the zip."""
    entries: dict[str, Path] = {}

    def add_file(src: Path, arcname: str) -> None:
        if not src.is_file():
            return
        norm_arc = _to_posix(arcname)
        if _is_excluded_arcname(norm_arc):
            return
        # Defensive guard: never pull raw market CSVs from RL/data.
        data_root = (RL_ROOT / "data").resolve()
        try:
            src.resolve().relative_to(data_root)
            raise ValueError(f"Refusing to package file from RL/data: {src}")
        except ValueError as exc:
            if "Refusing to package" in str(exc):
                raise
        entries[norm_arc] = src

    # 1. RL root helper, frozen zone model, and transitive RL/Model/*.py helpers (no RL/data)
    entry_py = RL_ROOT / "entry.py"
    if not entry_py.is_file():
        raise FileNotFoundError(f"Required RL root helper not found: {entry_py}")
    add_file(entry_py, "RL/entry.py")

    frozen_model_txt = RL_ROOT / "RL" / "src" / "model" / "model.txt"
    if not frozen_model_txt.is_file():
        raise FileNotFoundError(
            f"Required frozen zone model not found: {frozen_model_txt}"
        )
    add_file(frozen_model_txt, "RL/RL/src/model/model.txt")

    for model_py in _discover_core_model_files():
        add_file(model_py, f"RL/Model/{model_py.name}")

    # 2. Isolated IMC top-level code, docs, notebook, configs, and reports
    for pattern in ("*.py", "*.json", "*.txt"):
        for src in sorted(IMC_DIR.glob(pattern)):
            add_file(src, f"{IMC_ARC_PREFIX}/{src.name}")

    for named in ("implementation_plan.md", "steps.md", "investigation_report_v2.md", "inter_model_comm_colab.ipynb"):
        add_file(IMC_DIR / named, f"{IMC_ARC_PREFIX}/{named}")

    # 3. Exported holdout bundle artifacts (if built)
    bundle_dir = ARTIFACTS_DIR / "holdout_bundle"
    if bundle_dir.is_dir():
        for src in sorted(bundle_dir.rglob("*")):
            if src.is_file():
                rel = _to_posix(src.relative_to(IMC_DIR))
                add_file(src, f"{IMC_ARC_PREFIX}/{rel}")

    # 4. Feedback sample blind replay snapshot (if present; excludes _selftest_tmp)
    sample_snapshot = FEEDBACK_DIR / "sample_blind_replay_snapshot.json"
    if sample_snapshot.is_file():
        add_file(sample_snapshot, f"{IMC_ARC_PREFIX}/feedback/{sample_snapshot.name}")

    # 5. Isolated Job 2 helper scripts, pre-2024/holdout CSV tables, configs, reports, and deps
    if JOB2_DIR.is_dir():
        for pattern in ("*.py", "*.csv", "*.json", "*.txt"):
            for src in sorted(JOB2_DIR.glob(pattern)):
                add_file(src, f"{JOB2_ARC_PREFIX}/{src.name}")

    if JOB2_DEPS_DIR.is_dir():
        for src in sorted(JOB2_DEPS_DIR.rglob("*")):
            if src.is_file():
                rel = _to_posix(src.relative_to(JOB2_DEPS_DIR))
                add_file(src, f"{JOB2_DEPS_ARC_PREFIX}/{rel}")

    return [(entries[arc], arc) for arc in sorted(entries)]


def build_zip(out_zip: Path = OUT_ZIP) -> tuple[Path, list[str]]:
    """Deterministically write `inter_model_comm_code.zip` and return archive names."""
    items = collect_package_files()
    if not items:
        raise RuntimeError("No files collected for Colab package.")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".{out_zip.stem}.tmp.zip")
    if tmp_zip.exists():
        tmp_zip.unlink()

    arcnames: list[str] = []
    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            for src_path, arcname in items:
                raw_bytes = src_path.read_bytes()
                zinfo = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                zinfo.external_attr = 0o644 << 16
                zf.writestr(zinfo, raw_bytes)
                arcnames.append(arcname)
        os.replace(tmp_zip, out_zip)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    return out_zip, arcnames


def _run_extracted_import_check(tmp_root: Path) -> None:
    """Verify core IMC modules import cleanly from the extracted temp directory."""
    tmp_rl = tmp_root / "RL"
    tmp_imc = tmp_rl / "Model" / "inter model communication"
    if not (tmp_rl / "entry.py").is_file():
        raise AssertionError(f"Extracted archive missing RL/entry.py at {tmp_rl / 'entry.py'}")
    if not tmp_imc.is_dir():
        raise AssertionError(f"Extracted archive missing IMC dir at {tmp_imc}")

    mod_list = list(REQUIRED_IMPORT_MODULES)
    check_script = (
        "import importlib, pathlib, sys\n"
        f"tmp_root = pathlib.Path({str(tmp_root)!r}).resolve()\n"
        f"tmp_imc = pathlib.Path({str(tmp_imc)!r}).resolve()\n"
        "sys.path.insert(0, str(tmp_imc))\n"
        "import imc_paths\n"
        "imc_paths.ensure_sys_paths()\n"
        "import Model.predict as _mp\n"
        "_mp_path = pathlib.Path(_mp.MODEL_PATH).resolve()\n"
        "_mp_path.relative_to(tmp_root)\n"
        "_fm = _mp.load_frozen_model()\n"
        "assert len(_fm.trees) > 0, 'Frozen model loaded 0 trees'\n"
        "print(f'FROZEN MODEL OK: {len(_fm.trees)} trees -> {_mp_path.relative_to(tmp_root)}')\n"
        f"for name in {mod_list!r}:\n"
        "    mod = importlib.import_module(name)\n"
        "    mod_file = pathlib.Path(mod.__file__).resolve()\n"
        "    mod_file.relative_to(tmp_root)\n"
        "    print(f'IMPORT OK: {name} -> {mod_file.relative_to(tmp_root)}')\n"
    )

    env = os.environ.copy()
    env["RL_ROOT"] = str(tmp_rl)
    env.pop("IMC_DATA_DIR", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", check_script],
        cwd=str(tmp_imc),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.returncode != 0:
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        raise AssertionError(
            f"Subprocess import check failed with exit code {proc.returncode}"
        )


def verify_extracted_package(zip_path: Path = OUT_ZIP) -> None:
    """Validate zip cleanliness, required entries, and isolated subprocess imports."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Package zip not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise AssertionError(f"Not a valid zip archive: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise AssertionError(f"Corrupted zip entry detected: {bad_member}")
        names = [_to_posix(n) for n in zf.namelist()]

    name_set = set(names)
    errors: list[str] = []

    leaked_data = [
        n
        for n in names
        if n.lower().endswith(".csv")
        and (
            "rl/data/" in n.lower()
            or "/data/nse_" in n.lower()
            or n.lower().startswith("data/nse_")
        )
    ]
    if leaked_data:
        errors.append(f"Zip illegally contains RL/data CSVs: {leaked_data[:5]}")

    leaked_cache = [
        n
        for n in names
        if any(seg.lower() in EXCLUDED_DIR_NAMES for seg in n.split("/"))
        or n.lower().endswith(EXCLUDED_SUFFIXES)
    ]
    if leaked_cache:
        errors.append(f"Zip contains excluded cache/archive entries: {leaked_cache[:5]}")

    missing_required = [entry for entry in REQUIRED_ARCHIVE_ENTRIES if entry not in name_set]
    if missing_required:
        errors.append(f"Missing required archive entries: {missing_required}")

    excluded_imc_csvs = [
        n
        for n in names
        if n.startswith(f"{IMC_ARC_PREFIX}/")
        and not n.startswith(f"{JOB2_ARC_PREFIX}/")
        and n.count("/") == IMC_ARC_PREFIX.count("/") + 1
        and n.lower().endswith(".csv")
    ]
    if excluded_imc_csvs:
        errors.append(
            f"Zip unexpectedly contains regenerable top-level IMC CSVs: {excluded_imc_csvs}"
        )

    if (IMC_DIR / "v2_phase_a_report.txt").is_file():
        v2_report_arc = f"{IMC_ARC_PREFIX}/v2_phase_a_report.txt"
        if v2_report_arc not in name_set:
            errors.append(f"Missing expected V2 Phase A report in zip: {v2_report_arc}")

    with tempfile.TemporaryDirectory(prefix="imc_zip_verify_") as tmp_str:
        tmp_root = Path(tmp_str)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_root)
        _run_extracted_import_check(tmp_root)

    if errors:
        raise AssertionError("Package verification FAILED:\n  - " + "\n  - ".join(errors))

    print(
        f"VERIFY PASS: {zip_path.name} ({zip_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(names)} entries) — clean, complete, and isolated imports succeeded."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministically build and verify inter_model_comm_code.zip for Google Colab."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_ZIP,
        help=f"Destination zip path (default: {OUT_ZIP}).",
    )
    parser.add_argument(
        "--verify-extract",
        action="store_true",
        help="Extract the built zip into a temp dir and verify entries, cleanliness, and imports.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip rebuilding and only verify an existing zip file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_zip: Path = args.output.resolve()

    if not args.verify_only:
        built_path, arcnames = build_zip(out_zip)
        size_mb = built_path.stat().st_size / 1e6
        print(f"BUILT: {built_path} ({size_mb:.2f} MB, {len(arcnames)} files)")
        print(
            f"  RL/Model/*.py : {sum(1 for n in arcnames if n.startswith('RL/Model/') and n.count('/') == 2)}"
        )
        print(
            f"  IMC root/docs : {sum(1 for n in arcnames if n.startswith(IMC_ARC_PREFIX + '/') and not n.startswith(JOB2_ARC_PREFIX + '/'))}"
        )
        print(
            f"  job2 & deps   : {sum(1 for n in arcnames if n.startswith(JOB2_ARC_PREFIX + '/'))}"
        )

    if args.verify_extract or args.verify_only:
        verify_extracted_package(out_zip)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
