"""Clickable source citation schema and source resolver for PDFs, corpus passages, and transcripts."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json

from config.settings import BASE_DIR, CORPUS_DOCUMENTS_PATH


@dataclass
class SourceReference:
    """Traceable link back to an exact source location."""

    source_kind: str  # "pdf_page" | "corpus_passage" | "meeting_span"
    document_id: str
    title: str
    file_path: str
    version_id: str = "v1"
    page: Optional[int] = None
    offset_start: Optional[int] = None
    offset_end: Optional[int] = None
    exact_text: str = ""
    passage_id: Optional[str] = None
    span_id: Optional[str] = None
    turn_id: Optional[str] = None
    speaker: Optional[str] = None
    matter_scope: str = "public_corpus"
    is_latest_version: bool = True
    latest_version_id: Optional[str] = None
    superseded_notice: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def format_badge(self) -> str:
        loc = f"p.{self.page}" if self.page is not None else ""
        if self.offset_start is not None and self.offset_end is not None:
            span = f"chars {self.offset_start}:{self.offset_end}"
            loc = f"{loc}, {span}".strip(", ")
        ver = f" ({self.version_id})" if self.version_id else ""
        notice = f" [SUPERSEDED -> {self.latest_version_id}]" if not self.is_latest_version and self.latest_version_id else ""
        return f"{self.document_id}{ver} | {loc}{notice}".strip(" |")


_CORPUS_TEXT_CACHE: Optional[dict[str, dict]] = None


def _get_corpus_map() -> dict[str, dict]:
    global _CORPUS_TEXT_CACHE
    if _CORPUS_TEXT_CACHE is None:
        _CORPUS_TEXT_CACHE = {}
        if CORPUS_DOCUMENTS_PATH.exists():
            with CORPUS_DOCUMENTS_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        _CORPUS_TEXT_CACHE[row["document_id"]] = row
    return _CORPUS_TEXT_CACHE


def resolve_source_excerpt(ref: SourceReference | dict, context_chars: int = 250) -> dict:
    """Resolve an exact source excerpt and surrounding context from disk without mutating originals."""
    if isinstance(ref, dict):
        ref = SourceReference(**{k: v for k, v in ref.items() if k in SourceReference.__dataclass_fields__})

    if ref.source_kind == "corpus_passage":
        doc = _get_corpus_map().get(ref.document_id)
        if not doc:
            return {"found": False, "error": f"Corpus document {ref.document_id} not found."}
        text = doc["text"]
        s = max(0, ref.offset_start or 0)
        e = min(len(text), ref.offset_end or len(text))
        ctx_s = max(0, s - context_chars)
        ctx_e = min(len(text), e + context_chars)
        return {
            "found": True,
            "source_kind": ref.source_kind,
            "document_id": ref.document_id,
            "title": doc.get("title", ref.title),
            "court": doc.get("court"),
            "decision_date": doc.get("decision_date"),
            "document_type": doc.get("document_type"),
            "exact_text": text[s:e],
            "context_before": text[ctx_s:s],
            "context_after": text[e:ctx_e],
            "offset_start": s,
            "offset_end": e,
            "page": ref.page,
            "file_path": ref.file_path,
        }

    if ref.source_kind == "meeting_span":
        fpath = BASE_DIR / ref.file_path
        if not fpath.exists():
            return {"found": False, "error": f"Transcript {ref.file_path} not found."}
        text = fpath.read_text(encoding="utf-8")
        s = max(0, ref.offset_start or 0)
        e = min(len(text), ref.offset_end or len(text))
        ctx_s = max(0, s - context_chars)
        ctx_e = min(len(text), e + context_chars)
        return {
            "found": True,
            "source_kind": ref.source_kind,
            "document_id": ref.document_id,
            "span_id": ref.span_id,
            "turn_id": ref.turn_id,
            "speaker": ref.speaker,
            "exact_text": text[s:e],
            "context_before": text[ctx_s:s],
            "context_after": text[e:ctx_e],
            "offset_start": s,
            "offset_end": e,
            "file_path": ref.file_path,
        }

    # pdf_page
    fpath = BASE_DIR / ref.file_path
    return {
        "found": fpath.exists(),
        "source_kind": "pdf_page",
        "document_id": ref.document_id,
        "version_id": ref.version_id,
        "title": ref.title,
        "page": ref.page,
        "exact_text": ref.exact_text,
        "offset_start": ref.offset_start,
        "offset_end": ref.offset_end,
        "file_path": ref.file_path,
        "is_latest_version": ref.is_latest_version,
        "latest_version_id": ref.latest_version_id,
        "superseded_notice": ref.superseded_notice,
    }
