"""SQLite-backed document identity, SHA-256 duplicate detection, and version history manager."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import BASE_DIR, DOCUMENT_MANIFEST_PATH, VERSIONING_DB_PATH


def compute_sha256(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DocumentVersionManager:
    """Tracks document identity, duplicate aliases, and non-destructive version chains."""

    def __init__(self, db_path: Path = VERSIONING_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    matter_scope TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    page_processed INTEGER NOT NULL DEFAULT 1,
                    extracted_text TEXT NOT NULL,
                    extraction_mode TEXT NOT NULL DEFAULT 'native',
                    is_latest INTEGER NOT NULL DEFAULT 1,
                    revision_of TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(document_id, version_id)
                );

                CREATE TABLE IF NOT EXISTS file_aliases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alias_path TEXT NOT NULL UNIQUE,
                    sha256 TEXT NOT NULL,
                    canonical_document_id TEXT NOT NULL,
                    canonical_version_id TEXT NOT NULL,
                    canonical_path TEXT NOT NULL,
                    matter_scope TEXT NOT NULL,
                    detected_at TEXT NOT NULL
                );
                """
            )

    def register_document(
        self,
        document_id: str,
        version_id: str,
        matter_scope: str,
        title: str,
        file_path: str | Path,
        extracted_text: str,
        language: str = "en",
        page_processed: int = 1,
        extraction_mode: str = "native",
        revision_of: Optional[str] = None,
        sha256_override: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Register a document upload handling three distinct cases:
        1. Identical upload (same SHA-256 bytes, same or different filename) -> returns duplicate status + alias.
        2. Corrected copy (same document_id, new SHA-256 / new version_id) -> preserves old version, marks new latest.
        3. Different document or matter -> registers new independent document identity.
        """
        rel_path = self._to_rel_path(file_path)
        sha = sha256_override or compute_sha256(file_path)
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            # Case 1: Identical content bytes already registered in same or shared scope
            existing_same_hash = conn.execute(
                """
                SELECT * FROM document_versions
                WHERE sha256 = ? AND matter_scope = ?
                ORDER BY id ASC LIMIT 1
                """,
                (sha, matter_scope),
            ).fetchone()

            if existing_same_hash is not None:
                if existing_same_hash["file_path"] != rel_path:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO file_aliases
                        (alias_path, sha256, canonical_document_id, canonical_version_id, canonical_path, matter_scope, detected_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rel_path,
                            sha,
                            existing_same_hash["document_id"],
                            existing_same_hash["version_id"],
                            existing_same_hash["file_path"],
                            matter_scope,
                            now,
                        ),
                    )
                return {
                    "case": "identical_upload",
                    "status": "duplicate_detected",
                    "sha256": sha,
                    "uploaded_path": rel_path,
                    "canonical_document_id": existing_same_hash["document_id"],
                    "canonical_version_id": existing_same_hash["version_id"],
                    "canonical_path": existing_same_hash["file_path"],
                    "re_extracted": False,
                    "message": (
                        f"Identical content detected (SHA-256 {sha[:12]}... matches "
                        f"'{existing_same_hash['file_path']}'). Retained alias without duplicating record."
                    ),
                }

            # Case 2: Same document_id + matter_scope, different SHA-256 -> Corrected version!
            prior_versions = conn.execute(
                """
                SELECT * FROM document_versions
                WHERE document_id = ? AND matter_scope = ?
                ORDER BY id ASC
                """,
                (document_id, matter_scope),
            ).fetchall()

            if prior_versions:
                latest_prior = prior_versions[-1]["version_id"]
                if version_id == latest_prior:
                    version_id = f"v{len(prior_versions) + 1}"
                conn.execute(
                    """
                    UPDATE document_versions
                    SET is_latest = 0
                    WHERE document_id = ? AND matter_scope = ?
                    """,
                    (document_id, matter_scope),
                )
                conn.execute(
                    """
                    INSERT INTO document_versions
                    (document_id, version_id, matter_scope, title, file_path, sha256, language,
                     page_processed, extracted_text, extraction_mode, is_latest, revision_of, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        document_id,
                        version_id,
                        matter_scope,
                        title,
                        rel_path,
                        sha,
                        language,
                        page_processed,
                        extracted_text,
                        extraction_mode,
                        revision_of or latest_prior,
                        now,
                    ),
                )
                return {
                    "case": "corrected_version",
                    "status": "new_version_registered",
                    "document_id": document_id,
                    "version_id": version_id,
                    "previous_version_id": latest_prior,
                    "sha256": sha,
                    "file_path": rel_path,
                    "message": (
                        f"Registered corrected copy {version_id} of '{document_id}'. "
                        f"Preserved {latest_prior} and its source citations."
                    ),
                }

            # Case 3: New distinct document or matter
            conn.execute(
                """
                INSERT INTO document_versions
                (document_id, version_id, matter_scope, title, file_path, sha256, language,
                 page_processed, extracted_text, extraction_mode, is_latest, revision_of, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    document_id,
                    version_id,
                    matter_scope,
                    title,
                    rel_path,
                    sha,
                    language,
                    page_processed,
                    extracted_text,
                    extraction_mode,
                    revision_of,
                    now,
                ),
            )
            return {
                "case": "new_document",
                "status": "registered",
                "document_id": document_id,
                "version_id": version_id,
                "sha256": sha,
                "file_path": rel_path,
                "message": f"Registered new document '{document_id}' ({version_id}) in scope '{matter_scope}'.",
            }

    def check_duplicate_file(self, file_path: str | Path, matter_scope: str = "public_corpus") -> dict[str, Any]:
        """Check whether a file's SHA-256 matches an already registered document without modifying state."""
        sha = compute_sha256(file_path)
        rel_path = self._to_rel_path(file_path)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_versions WHERE sha256 = ? AND matter_scope = ? ORDER BY id ASC LIMIT 1",
                (sha, matter_scope),
            ).fetchone()
        if row is None:
            return {"is_duplicate": False, "sha256": sha, "checked_path": rel_path}
        return {
            "is_duplicate": True,
            "sha256": sha,
            "checked_path": rel_path,
            "canonical_document_id": row["document_id"],
            "canonical_version_id": row["version_id"],
            "canonical_path": row["file_path"],
            "same_bytes": True,
            "different_filename": Path(rel_path).name != Path(row["file_path"]).name,
        }

    def get_document_version(
        self,
        document_id: str,
        version_id: Optional[str] = None,
        matter_scope: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Retrieve a specific version (preserving old versions) or the latest version, plus superseded notice."""
        with self._connect() as conn:
            if version_id:
                q = "SELECT * FROM document_versions WHERE document_id = ? AND version_id = ?"
                params: tuple[Any, ...] = (document_id, version_id)
                if matter_scope:
                    q += " AND matter_scope = ?"
                    params = (document_id, version_id, matter_scope)
                row = conn.execute(q, params).fetchone()
            else:
                q = "SELECT * FROM document_versions WHERE document_id = ? AND is_latest = 1"
                params = (document_id,)
                if matter_scope:
                    q += " AND matter_scope = ?"
                    params = (document_id, matter_scope)
                row = conn.execute(q, params).fetchone()

            if row is None:
                return None

            latest_row = conn.execute(
                "SELECT version_id, file_path FROM document_versions WHERE document_id = ? AND is_latest = 1",
                (document_id,),
            ).fetchone()

            result = dict(row)
            result["is_latest_version"] = bool(row["is_latest"])
            result["latest_version_id"] = latest_row["version_id"] if latest_row else row["version_id"]
            result["latest_file_path"] = latest_row["file_path"] if latest_row else row["file_path"]
            if not result["is_latest_version"]:
                result["superseded_notice"] = (
                    f"Historical version ({row['version_id']}): a newer corrected copy "
                    f"({result['latest_version_id']}: {result['latest_file_path']}) exists."
                )
            else:
                result["superseded_notice"] = None
            return result

    def list_versions(self, document_id: Optional[str] = None, matter_scope: Optional[str] = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            clauses = []
            params: list[Any] = []
            if document_id:
                clauses.append("document_id = ?")
                params.append(document_id)
            if matter_scope:
                clauses.append("matter_scope = ?")
                params.append(matter_scope)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(f"SELECT * FROM document_versions {where} ORDER BY id ASC", tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def list_aliases(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM file_aliases ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _to_rel_path(file_path: str | Path) -> str:
        p = Path(file_path)
        if p.is_absolute():
            try:
                return str(p.relative_to(BASE_DIR)).replace("\\", "/")
            except ValueError:
                return str(p).replace("\\", "/")
        return str(p).replace("\\", "/")
