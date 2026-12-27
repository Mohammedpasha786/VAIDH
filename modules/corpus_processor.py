"""Prepare context-preserving passages from data/clean_corpus/documents.jsonl without recleaning."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from config.settings import (
    CORPUS_DOCUMENTS_PATH,
    CORPUS_SPLITS_PATH,
    DATASETS_DIR,
    PASSAGE_MIN_WORDS,
    PASSAGE_OVERLAP_WORDS,
    PASSAGE_TARGET_WORDS,
)

PASSAGES_PATH = DATASETS_DIR / "corpus_passages.jsonl"
CORPUS_META_PATH = DATASETS_DIR / "corpus_metadata.json"


def _find_statutory_pdf_page(doc: dict[str, Any], start: int, end: int) -> tuple[Optional[int], Optional[str]]:
    page_map = doc.get("page_map") or []
    source_pdf = doc.get("source_pdf")
    if not page_map:
        return None, source_pdf
    best_page = None
    best_overlap = 0
    for entry in page_map:
        ps = entry.get("offset_start", 0)
        pe = entry.get("offset_end", 0)
        overlap = max(0, min(end, pe) - max(start, ps))
        if overlap > best_overlap:
            best_overlap = overlap
            best_page = entry.get("pdf_page") or entry.get("page")
    return best_page, entry_pdf(doc, best_page, source_pdf)


def entry_pdf(doc: dict[str, Any], best_page: Optional[int], default_pdf: Optional[str]) -> Optional[str]:
    if best_page is not None:
        for entry in doc.get("page_map") or []:
            pg = entry.get("pdf_page") or entry.get("page")
            if pg == best_page and entry.get("source_pdf"):
                return entry["source_pdf"]
    return default_pdf


def chunk_document_preserve_offsets(
    doc: dict[str, Any],
    target_words: int = PASSAGE_TARGET_WORDS,
    overlap_words: int = PASSAGE_OVERLAP_WORDS,
    min_words: int = PASSAGE_MIN_WORDS,
) -> list[dict[str, Any]]:
    """
    Split `doc['text']` into overlapping paragraph/sentence-aware passages while preserving
    exact zero-based Unicode code-point offsets (`text[offset_start:offset_end] == passage_text`).
    """
    text = doc["text"]
    doc_id = doc["document_id"]
    word_matches = list(re.finditer(r"\S+", text))
    if not word_matches:
        return []

    n_words = len(word_matches)
    if n_words <= target_words:
        spans = [(0, len(text))]
    else:
        spans = []
        i = 0
        while i < n_words:
            end_idx = min(n_words - 1, i + target_words - 1)
            char_start = word_matches[i].start()
            char_end = word_matches[end_idx].end()

            # Snap char_end forward slightly (up to 40 words) to paragraph or sentence boundary
            if end_idx < n_words - 1:
                search_limit = min(len(text), char_end + 350)
                para_break = text.find("\n\n", char_end, search_limit)
                sent_break = -1
                for m in re.finditer(r"[.!?]\s+", text[char_end:search_limit]):
                    sent_break = char_end + m.end()
                    break
                if para_break != -1:
                    char_end = para_break
                elif sent_break != -1:
                    char_end = sent_break

            # Avoid tiny trailing fragment: merge if remaining words < min_words
            rem_start_word = i + max(1, target_words - overlap_words)
            if n_words - rem_start_word < min_words:
                char_end = len(text)
                spans.append((char_start, char_end))
                break

            spans.append((char_start, char_end))
            # Advance by (target_words - overlap_words)
            i = rem_start_word

    passages: list[dict[str, Any]] = []
    for idx, (cs, ce) in enumerate(spans):
        ptext = text[cs:ce]
        if not ptext.strip():
            continue
        pdf_page, pdf_path = _find_statutory_pdf_page(doc, cs, ce)
        passages.append(
            {
                "passage_id": f"{doc_id}::p{idx:04d}",
                "document_id": doc_id,
                "case_family_id": doc.get("case_family_id"),
                "document_type": doc.get("document_type"),
                "title": doc.get("title"),
                "court": doc.get("court"),
                "decision_date": doc.get("decision_date"),
                "language": doc.get("language", "en"),
                "text_sha256": doc.get("text_sha256"),
                "offset_start": cs,
                "offset_end": ce,
                "word_count": len(ptext.split()),
                "text": ptext,
                "statutory_pdf_page": pdf_page,
                "statutory_pdf_path": pdf_path,
                "matter_scope": "public_corpus",
            }
        )
    return passages


def build_and_save_passages(force: bool = False) -> dict[str, Any]:
    """Read all 244 corpus records unchanged and save passage JSONL + coverage metadata."""
    if PASSAGES_PATH.exists() and CORPUS_META_PATH.exists() and not force:
        return json.loads(CORPUS_META_PATH.read_text(encoding="utf-8"))

    splits_map: dict[str, str] = {}
    if CORPUS_SPLITS_PATH.exists():
        with CORPUS_SPLITS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    splits_map[row["document_id"]] = row["split"]

    all_passages: list[dict[str, Any]] = []
    doc_count = 0
    total_words = 0
    with CORPUS_DOCUMENTS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_count += 1
            total_words += len(doc["text"].split())
            doc_passages = chunk_document_preserve_offsets(doc)
            for p in doc_passages:
                p["split"] = splits_map.get(doc["document_id"], "unknown")
            all_passages.extend(doc_passages)

    with PASSAGES_PATH.open("w", encoding="utf-8") as out:
        for p in all_passages:
            out.write(json.dumps(p, ensure_ascii=False) + "\n")

    meta = {
        "corpus_records_covered": doc_count,
        "corpus_words_covered": total_words,
        "total_passages": len(all_passages),
        "target_words_per_passage": PASSAGE_TARGET_WORDS,
        "overlap_words": PASSAGE_OVERLAP_WORDS,
        "passages_path": str(PASSAGES_PATH),
    }
    CORPUS_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_passages() -> list[dict[str, Any]]:
    if not PASSAGES_PATH.exists():
        build_and_save_passages()
    rows: list[dict[str, Any]] = []
    with PASSAGES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
