"""Data validation script verifying manifest checksums, dataset counts, and span invariants."""
import hashlib
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    BASE_DIR,
    CLAIM_CHECKS_PATH,
    CORPUS_DOCUMENTS_PATH,
    CORPUS_SPLITS_PATH,
    DATASET_STATISTICS_PATH,
    DOCUMENT_MANIFEST_PATH,
    FILE_MANIFEST_PATH,
    MEETING_DEV_PATH,
    MEETING_LABEL_SCHEMA_PATH,
    MEETING_MANIFEST_PATH,
    MEETING_PUBLIC_EVAL_PATH,
    MEETING_TRAIN_PATH,
    METRICS_DIR,
    OCR_GT_PATH,
    REQUIRED_INPUTS_PATH,
    RETRIEVAL_QUERIES_PATH,
    RETRIEVAL_REFS_PATH,
    SCENARIO_CHECKS_PATH,
)
from config.labels import MEETING_ROLES


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_all(verify_all_checksums: bool = True) -> dict:
    report = {
        "status": "PASS",
        "checks": {},
        "errors": [],
    }

    # 1. Verify required JSON/JSONL files exist
    required_paths = [
        REQUIRED_INPUTS_PATH,
        DOCUMENT_MANIFEST_PATH,
        SCENARIO_CHECKS_PATH,
        DATASET_STATISTICS_PATH,
        FILE_MANIFEST_PATH,
        CORPUS_DOCUMENTS_PATH,
        CORPUS_SPLITS_PATH,
        RETRIEVAL_QUERIES_PATH,
        RETRIEVAL_REFS_PATH,
        OCR_GT_PATH,
        CLAIM_CHECKS_PATH,
        MEETING_MANIFEST_PATH,
        MEETING_TRAIN_PATH,
        MEETING_DEV_PATH,
        MEETING_PUBLIC_EVAL_PATH,
        MEETING_LABEL_SCHEMA_PATH,
    ]
    missing_files = [str(p.relative_to(BASE_DIR)) for p in required_paths if not p.exists()]
    report["checks"]["required_files_exist"] = len(missing_files) == 0
    if missing_files:
        report["errors"].append(f"Missing required files: {missing_files}")

    # 2. Verify file_manifest.json checksums
    file_manifest = json.loads(FILE_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_entries = file_manifest.get("files", [])
    checksum_mismatches = []
    missing_manifest_files = []
    if verify_all_checksums:
        for entry in manifest_entries:
            fpath = BASE_DIR / entry["path"]
            if not fpath.exists():
                missing_manifest_files.append(entry["path"])
                continue
            if fpath.stat().st_size != entry["bytes"]:
                checksum_mismatches.append({"path": entry["path"], "reason": "size_mismatch"})
                continue
            actual_hash = sha256_file(fpath)
            if actual_hash != entry["sha256"]:
                checksum_mismatches.append({"path": entry["path"], "reason": "sha256_mismatch"})
    report["checks"]["manifest_files_verified"] = len(manifest_entries)
    report["checks"]["manifest_checksums_ok"] = (
        len(missing_manifest_files) == 0 and len(checksum_mismatches) == 0
    )
    if missing_manifest_files or checksum_mismatches:
        report["errors"].append(
            f"Manifest issues: missing={missing_manifest_files}, mismatches={checksum_mismatches}"
        )

    # 3. Verify legal corpus (244 records, 1,000,000 words)
    stats = json.loads(DATASET_STATISTICS_PATH.read_text(encoding="utf-8"))
    corpus_docs = load_jsonl(CORPUS_DOCUMENTS_PATH)
    total_words = sum(len(d["text"].split()) for d in corpus_docs)
    splits_rows = load_jsonl(CORPUS_SPLITS_PATH)
    split_counts = {}
    for s in splits_rows:
        split_counts[s["split"]] = split_counts.get(s["split"], 0) + 1

    report["checks"]["corpus_records"] = len(corpus_docs)
    report["checks"]["corpus_words"] = total_words
    report["checks"]["corpus_splits"] = split_counts
    if len(corpus_docs) != stats["corpus_records"]:
        report["errors"].append(f"Expected {stats['corpus_records']} corpus records, got {len(corpus_docs)}")
    if total_words != stats["corpus_words"]:
        report["errors"].append(f"Expected {stats['corpus_words']} corpus words, got {total_words}")

    # 4. Verify required_inputs PDFs & duplicate SHA256
    req_inputs = json.loads(REQUIRED_INPUTS_PATH.read_text(encoding="utf-8"))
    dup_orig = BASE_DIR / req_inputs["duplicate_check"]["original"]
    dup_alias = BASE_DIR / req_inputs["duplicate_check"]["alias"]
    dup_match = dup_orig.exists() and dup_alias.exists() and sha256_file(dup_orig) == sha256_file(dup_alias)
    report["checks"]["hindi_duplicate_sha256_match"] = dup_match
    if not dup_match:
        report["errors"].append("Hindi duplicate PDF bytes do not match original")

    # 5. Verify evaluation queries, references, OCR GT, claim checks
    queries = load_jsonl(RETRIEVAL_QUERIES_PATH)
    refs = load_jsonl(RETRIEVAL_REFS_PATH)
    ocr_gt = load_jsonl(OCR_GT_PATH)
    claim_checks = load_jsonl(CLAIM_CHECKS_PATH)
    report["checks"]["retrieval_queries"] = len(queries)
    report["checks"]["retrieval_reference_queries"] = len(refs)
    report["checks"]["ocr_ground_truth_count"] = len(ocr_gt)
    report["checks"]["claim_checks_count"] = len(claim_checks)

    # Verify reference passages match exact substrings in documents.jsonl
    doc_by_id = {d["document_id"]: d for d in corpus_docs}
    ref_span_errors = []
    for ref_row in refs:
        for p in ref_row["relevant_passages"]:
            doc = doc_by_id.get(p["document_id"])
            if not doc:
                ref_span_errors.append(f"Missing doc {p['document_id']}")
                continue
            sliced = doc["text"][p["offset_start"]:p["offset_end"]]
            if sliced != p["exact_text"]:
                ref_span_errors.append(f"Offset mismatch in {p['document_id']} for {ref_row['query_id']}")
    report["checks"]["reference_passage_offsets_valid"] = len(ref_span_errors) == 0
    if ref_span_errors:
        report["errors"].extend(ref_span_errors)

    # 6. Verify meeting schema, splits (80/10/10), and span invariants (4,546 spans)
    schema = json.loads(MEETING_LABEL_SCHEMA_PATH.read_text(encoding="utf-8"))
    schema_names = [item["name"] for item in sorted(schema["labels"], key=lambda x: x["id"])]
    report["checks"]["meeting_schema_matches"] = schema_names == MEETING_ROLES
    if schema_names != MEETING_ROLES:
        report["errors"].append("Meeting schema labels mismatch config/labels.py")

    meeting_counts = {}
    span_counts = {}
    span_offset_errors = []
    for split_name, path in [
        ("train", MEETING_TRAIN_PATH),
        ("dev", MEETING_DEV_PATH),
        ("public_eval", MEETING_PUBLIC_EVAL_PATH),
    ]:
        rows = load_jsonl(path)
        meeting_counts[split_name] = len(rows)
        total_spans = 0
        for row in rows:
            src_path = BASE_DIR / row["source_file"]
            if not src_path.exists():
                span_offset_errors.append(f"Missing transcript: {row['source_file']}")
                continue
            transcript = src_path.read_text(encoding="utf-8")
            for sp in row["spans"]:
                total_spans += 1
                if transcript[sp["offset_start"]:sp["offset_end"]] != sp["text"]:
                    span_offset_errors.append(f"{row['meeting_id']}:{sp['span_id']}")
        span_counts[split_name] = total_spans

    report["checks"]["meeting_splits"] = meeting_counts
    report["checks"]["meeting_span_counts"] = span_counts
    report["checks"]["meeting_span_offsets_valid"] = len(span_offset_errors) == 0
    if meeting_counts != stats["meeting_splits"]:
        report["errors"].append(f"Meeting splits mismatch: {meeting_counts} != {stats['meeting_splits']}")
    if span_counts != stats["meeting_label_splits"]:
        report["errors"].append(f"Span splits mismatch: {span_counts} != {stats['meeting_label_splits']}")
    if span_offset_errors:
        report["errors"].append(f"Meeting span offset errors: {span_offset_errors[:5]}")

    if report["errors"]:
        report["status"] = "FAIL"

    out_path = METRICS_DIR / "data_validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = validate_all(verify_all_checksums=True)
    print(json.dumps(res, indent=2))
    if res["status"] != "PASS":
        sys.exit(1)
