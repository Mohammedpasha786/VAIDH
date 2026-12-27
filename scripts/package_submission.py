"""Build the clean, reproducible VAIDH_Submission.zip package excluding venvs, caches, and source datasets."""
from __future__ import annotations

import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = BASE_DIR / "VAIDH_Submission.zip"

EXCLUDE_PREFIXES = (
    "data/",
    "venv/",
    ".venv/",
    "env/",
    ".git/",
    "__pycache__/",
    ".pytest_cache/",
    "artifacts/cache/",
    "artifacts/uploads/",
    "artifacts/indexes/",  # Large rebuildable FAISS/BM25 binary indexes (documented in README prepare_data.py)
)

EXCLUDE_NAMES = {
    "VAIDH_Submission.zip",
    "Applied_AI_Assignment.pdf",
    "DATA_FORMAT.md",
    "dataset_statistics.json",
    "file_manifest.json",
}

EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".tmp", ".key", ".pem", ".env")


def should_include(rel_posix: str, name: str) -> bool:
    if name in EXCLUDE_NAMES:
        return False
    if any(rel_posix == p.rstrip("/") or rel_posix.startswith(p) for p in EXCLUDE_PREFIXES):
        return False
    if "/__pycache__/" in f"/{rel_posix}/" or rel_posix.endswith(EXCLUDE_SUFFIXES):
        return False
    return True


def build_submission_zip() -> Path:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    count = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(BASE_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(BASE_DIR).as_posix()
            if not should_include(rel, path.name):
                continue
            zf.write(path, arcname=f"VAIDH/{rel}")
            count += 1
    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created {ZIP_PATH.name}: {count} files ({size_mb:.2f} MiB)")
    return ZIP_PATH


if __name__ == "__main__":
    build_submission_zip()
