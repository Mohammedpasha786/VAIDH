"""Task 1 complete document processing pipeline across required public PDFs and private client PDFs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from config.settings import (
    ARTIFACTS_DIR,
    BASE_DIR,
    DOCUMENT_MANIFEST_PATH,
    REQUIRED_INPUTS_PATH,
)
from modules.document_versioning import DocumentVersionManager, compute_sha256
from modules.entity_extractor import extract_entities
from modules.ocr_engine import extract_pdf_page_smart


PROCESSED_DOCS_PATH = ARTIFACTS_DIR / "datasets" / "processed_documents.json"


def process_required_documents(force_reprocess: bool = False) -> dict[str, Any]:
    """
    Process ONLY the exact specified pages in data/required_inputs.json:
    - English Contract Act: page 31
    - Hindi Contract Act: page 2
    - English synthetic OCR scan: page 1
    - Hindi synthetic OCR scan: page 1
    - All five 1-page client PDFs (matter-a and matter-b)
    - Verify the Hindi duplicate PDF via SHA-256 without re-extracting all pages.
    """
    if PROCESSED_DOCS_PATH.exists() and not force_reprocess:
        return json.loads(PROCESSED_DOCS_PATH.read_text(encoding="utf-8"))

    req = json.loads(REQUIRED_INPUTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(DOCUMENT_MANIFEST_PATH.read_text(encoding="utf-8"))
    vm = DocumentVersionManager()

    # Build lookup from manifest by path
    manifest_by_path: dict[str, dict] = {}
    for item in manifest.get("public_raw_documents", []):
        manifest_by_path[item["path"]] = {**item, "matter_scope": "public_corpus"}
    for item in manifest.get("private_matter_documents", []):
        manifest_by_path[item["path"]] = {**item, "matter_scope": item["matter_id"]}

    processed_records: list[dict[str, Any]] = []

    # 1. Process the 4 public PDF sample pages
    for spec in req["pdf_processing_samples"]:
        rel_path = spec["path"]
        meta = manifest_by_path.get(rel_path, {})
        doc_id = meta.get("document_id", Path(rel_path).stem)
        version_id = meta.get("version_id", "v1")
        lang = spec.get("language", "en")
        force_mode = "ocr" if spec.get("mode") == "ocr" else None

        for page_num in spec["pages"]:
            res = extract_pdf_page_smart(
                BASE_DIR / rel_path,
                page_number_1based=page_num,
                language=lang,
                force_mode=force_mode,
            )
            reg = vm.register_document(
                document_id=doc_id,
                version_id=version_id,
                matter_scope="public_corpus",
                title=meta.get("purpose", doc_id),
                file_path=rel_path,
                extracted_text=res["text"],
                language=lang,
                page_processed=page_num,
                extraction_mode=res["mode_used"],
            )
            entities = extract_entities(
                text=res["text"],
                document_id=doc_id,
                file_path=rel_path,
                version_id=version_id,
                page=page_num,
                matter_scope="public_corpus",
            )
            processed_records.append(
                {
                    "document_id": doc_id,
                    "version_id": version_id,
                    "matter_scope": "public_corpus",
                    "title": meta.get("purpose", doc_id),
                    "file_path": rel_path,
                    "page": page_num,
                    "language": lang,
                    "synthetic": spec.get("synthetic", False),
                    "sha256": compute_sha256(BASE_DIR / rel_path),
                    "extraction": res,
                    "versioning": reg,
                    "entities": entities,
                }
            )

    # 2. Check Hindi duplicate PDF (same bytes, different filename)
    dup_spec = req["duplicate_check"]
    dup_reg = vm.register_document(
        document_id="statute-contract-source-hi-alias",
        version_id="download-snapshot",
        matter_scope="public_corpus",
        title="Hindi Contract Act Duplicate Upload Check",
        file_path=dup_spec["alias"],
        extracted_text="",
        language="hi",
        page_processed=2,
        extraction_mode="duplicate_skipped",
    )

    # 3. Process all 5 one-page client PDFs (matter-a and matter-b)
    for matter_key, paths in [("matter-a", req["client_files"]["client_a"]), ("matter-b", req["client_files"]["client_b"])]:
        for rel_path in paths:
            meta = manifest_by_path[rel_path]
            doc_id = meta["document_id"]
            version_id = meta["version_id"]
            res = extract_pdf_page_smart(
                BASE_DIR / rel_path,
                page_number_1based=1,
                language=meta.get("language", "en"),
            )
            reg = vm.register_document(
                document_id=doc_id,
                version_id=version_id,
                matter_scope=matter_key,
                title=meta.get("title", doc_id),
                file_path=rel_path,
                extracted_text=res["text"],
                language=meta.get("language", "en"),
                page_processed=1,
                extraction_mode=res["mode_used"],
                revision_of=meta.get("revision_of"),
            )
            ver_info = vm.get_document_version(doc_id, version_id=version_id, matter_scope=matter_key)
            entities = extract_entities(
                text=res["text"],
                document_id=doc_id,
                file_path=rel_path,
                version_id=version_id,
                page=1,
                matter_scope=matter_key,
                is_latest_version=ver_info["is_latest_version"] if ver_info else True,
                latest_version_id=ver_info["latest_version_id"] if ver_info else version_id,
            )
            processed_records.append(
                {
                    "document_id": doc_id,
                    "version_id": version_id,
                    "matter_scope": matter_key,
                    "matter_id": matter_key,
                    "title": meta.get("title", doc_id),
                    "file_path": rel_path,
                    "page": 1,
                    "language": meta.get("language", "en"),
                    "synthetic": meta.get("synthetic", True),
                    "sha256": compute_sha256(BASE_DIR / rel_path),
                    "extraction": res,
                    "versioning": reg,
                    "entities": entities,
                }
            )

    payload = {
        "processed_count": len(processed_records),
        "duplicate_check": dup_reg,
        "records": processed_records,
    }
    PROCESSED_DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DOCS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def process_uploaded_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    matter_scope: str = "public_corpus",
    document_id: Optional[str] = None,
    version_id: str = "v1",
    language: str = "en",
    page_number: int = 1,
) -> dict[str, Any]:
    """Process a user-uploaded PDF in the UI, running duplicate & version checks."""
    upload_dir = ARTIFACTS_DIR / "uploads" / matter_scope
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename
    dest.write_bytes(file_bytes)

    vm = DocumentVersionManager()
    dup_info = vm.check_duplicate_file(dest, matter_scope=matter_scope)
    if dup_info["is_duplicate"]:
        canon = vm.get_document_version(
            dup_info["canonical_document_id"],
            version_id=dup_info["canonical_version_id"],
            matter_scope=matter_scope,
        )
        reg = vm.register_document(
            document_id=document_id or dup_info["canonical_document_id"],
            version_id=version_id,
            matter_scope=matter_scope,
            title=filename,
            file_path=dest,
            extracted_text=canon["extracted_text"] if canon else "",
            language=language,
            page_processed=page_number,
            extraction_mode="duplicate_skipped",
        )
        return {
            "status": "duplicate_detected",
            "versioning": reg,
            "text": canon["extracted_text"] if canon else "",
            "entities": [],
            "file_path": str(dest.relative_to(BASE_DIR)).replace("\\", "/"),
        }

    res = extract_pdf_page_smart(dest, page_number_1based=page_number, language=language)
    doc_id = document_id or Path(filename).stem
    reg = vm.register_document(
        document_id=doc_id,
        version_id=version_id,
        matter_scope=matter_scope,
        title=filename,
        file_path=dest,
        extracted_text=res["text"],
        language=language,
        page_processed=page_number,
        extraction_mode=res["mode_used"],
    )
    entities = extract_entities(
        text=res["text"],
        document_id=doc_id,
        file_path=str(dest.relative_to(BASE_DIR)).replace("\\", "/"),
        version_id=version_id,
        page=page_number,
        matter_scope=matter_scope,
    )
    return {
        "status": reg["status"],
        "versioning": reg,
        "extraction": res,
        "text": res["text"],
        "entities": entities,
        "file_path": str(dest.relative_to(BASE_DIR)).replace("\\", "/"),
    }
