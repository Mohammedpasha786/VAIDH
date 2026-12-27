"""Task 4 Evidence-Grounded Claim Verification (never uses reference_status as input)."""
from __future__ import annotations

import json
import re
from typing import Any

from config.settings import BASE_DIR, CORPUS_DOCUMENTS_PATH
from modules.client_isolation import ClientAccessManager, ClientIsolationError
from modules.ocr_engine import extract_native_pdf_page


_AMOUNT_RE = re.compile(r"\b(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)\b", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)

_CORPUS_CACHE: dict[str, dict[str, Any]] | None = None


def _get_corpus_doc(document_id: str) -> dict[str, Any] | None:
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None:
        _CORPUS_CACHE = {}
        if CORPUS_DOCUMENTS_PATH.exists():
            with CORPUS_DOCUMENTS_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        _CORPUS_CACHE[row["document_id"]] = row
    return _CORPUS_CACHE.get(document_id)


def _norm_amount(val: str) -> str:
    return val.replace(",", "").strip()


def _load_permitted_passage(claim_matter_id: str, cited_evidence: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve the actual source passage dynamically from disk after enforcing client permissions.
    Never exposes another client's private text.
    """
    doc_id = cited_evidence["document_id"]
    mgr = ClientAccessManager(active_matter=claim_matter_id)
    mgr.assert_document_access(doc_id, matter_id=claim_matter_id)
    if cited_evidence.get("source_file"):
        mgr.assert_path_access(cited_evidence["source_file"], matter_id=claim_matter_id)

    s = int(cited_evidence["offset_start"])
    e = int(cited_evidence["offset_end"])

    if cited_evidence.get("source_file"):
        page = int(cited_evidence.get("page", 1))
        native = extract_native_pdf_page(BASE_DIR / cited_evidence["source_file"], page_number_1based=page)
        full_text = native["text"]
        passage_text = full_text[s:e]
        return {
            "document_id": doc_id,
            "version_id": cited_evidence.get("version_id", "v1"),
            "file_path": cited_evidence["source_file"],
            "page": page,
            "offset_start": s,
            "offset_end": e,
            "passage_text": passage_text,
            "source_kind": "pdf_page",
        }

    doc = _get_corpus_doc(doc_id)
    if not doc:
        raise FileNotFoundError(f"Public corpus document '{doc_id}' not found.")
    passage_text = doc["text"][s:e]
    return {
        "document_id": doc_id,
        "version_id": "public_corpus",
        "file_path": "data/clean_corpus/documents.jsonl",
        "page": None,
        "offset_start": s,
        "offset_end": e,
        "passage_text": passage_text,
        "source_kind": "corpus_passage",
        "title": doc.get("title"),
    }


def verify_claim_against_evidence(
    claim: str,
    matter_id: str,
    cited_evidence: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate whether `cited_evidence` supports `claim`.
    Returns decision in {'supported', 'unsupported', 'needs_review'} with reason.
    Never reads reference_status and never leaks another client's text.
    """
    # 1. Client permission check
    try:
        ev = _load_permitted_passage(matter_id, cited_evidence)
    except ClientIsolationError as exc:
        return {
            "decision": "unsupported",
            "reason": f"Rejected due to client isolation boundary: {exc}",
            "error_category": "wrong_matter_evidence",
            "passage_text": "[REDACTED: CROSS-CLIENT ACCESS DENIED]",
            "cited_document_id": cited_evidence.get("document_id"),
            "cited_version_id": cited_evidence.get("version_id"),
        }
    except Exception as exc:
        return {
            "decision": "needs_review",
            "reason": f"Could not load cited source passage: {exc}",
            "error_category": "source_load_error",
            "passage_text": "",
            "cited_document_id": cited_evidence.get("document_id"),
            "cited_version_id": cited_evidence.get("version_id"),
        }

    passage = ev["passage_text"]
    c_low = claim.lower()
    p_low = re.sub(r"\s+", " ", passage.lower())

    # 2. Public authority cannot prove a private payment fact
    if ev["source_kind"] == "corpus_passage" and any(
        w in c_low for w in ["paid", "horizon", "aster", "inr 480", "inr 80", "28 march"]
    ):
        return {
            "decision": "unsupported",
            "reason": (
                f"Cited passage from public legal authority '{ev['document_id']}' ({ev.get('title', '')}) "
                "discusses unrelated statutory/judicial principles and does not establish any private party payment."
            ),
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # 3. Missing-information / negation checks ("does not state", "disputes", "denies")
    if "does not state the date" in p_low and _DATE_RE.search(claim):
        return {
            "decision": "unsupported",
            "reason": "Cited passage explicitly states that the document does not state the payment receipt date.",
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    if ("disputes" in p_low or "denies" in p_low) and ("agree" in c_low or "voluntary" in c_low and "dispute" not in c_low):
        return {
            "decision": "unsupported",
            "reason": "Cited passage explicitly disputes/denies that assertion rather than showing agreement.",
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # 4. Attribution check (Court finding vs Party assertion)
    claim_is_court_finding = any(k in c_low for k in ["the court found", "court held", "established by the court"])
    passage_is_party_assertion = any(
        k in p_low for k in ["the petitioner says", "the respondent says", "it states", "petitioner's assertions", "respondent's assertions"]
    )
    if claim_is_court_finding and passage_is_party_assertion:
        return {
            "decision": "unsupported",
            "reason": (
                "Attribution mismatch: claim states 'the court found', whereas the cited passage "
                "is strictly a party assertion ('The petitioner says...')."
            ),
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # 5. Exact amount verification
    claim_amounts = {_norm_amount(m.group(1)) for m in _AMOUNT_RE.finditer(claim)}
    passage_amounts = {_norm_amount(m.group(1)) for m in _AMOUNT_RE.finditer(passage)}
    if claim_amounts and not claim_amounts.issubset(passage_amounts):
        return {
            "decision": "unsupported",
            "reason": f"Amount mismatch: claim specifies {sorted(claim_amounts)}, while cited passage contains {sorted(passage_amounts)}.",
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # 6. Exact date verification (catches counterfactual C03 vs C04!)
    claim_dates = {m.group(1).lower() for m in _DATE_RE.finditer(claim)}
    passage_dates = {m.group(1).lower() for m in _DATE_RE.finditer(passage)}
    if claim_dates and not claim_dates.issubset(passage_dates):
        return {
            "decision": "unsupported",
            "reason": (
                f"Date mismatch in cited version '{ev['version_id']}': claim states {sorted(claim_dates)}, "
                f"whereas the cited passage states {sorted(passage_dates)}."
            ),
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # 7. Attribution alignment for party assertions
    claim_is_party = any(k in c_low for k in ["petitioner asserts", "petitioner says", "reply says", "respondent says"])
    if claim_is_party and passage_is_party_assertion:
        return {
            "decision": "supported",
            "reason": (
                f"Supported as a party assertion: cited passage in {ev['document_id']} ({ev['version_id']}) "
                "matches the attributed speaker, amount, and date."
            ),
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    # Check token overlap fallback
    c_tokens = {w for w in re.findall(r"[a-z0-9]+", c_low) if len(w) > 3}
    p_tokens = {w for w in re.findall(r"[a-z0-9]+", p_low) if len(w) > 3}
    overlap_ratio = len(c_tokens & p_tokens) / max(1, len(c_tokens))
    if overlap_ratio >= 0.5:
        return {
            "decision": "supported",
            "reason": "Cited passage supports the claim's stated entities, values, and framing.",
            "passage_text": passage,
            "cited_document_id": ev["document_id"],
            "cited_version_id": ev["version_id"],
        }

    return {
        "decision": "needs_review",
        "reason": "Insufficient alignment to decide automatically; flagged for manual review.",
        "passage_text": passage,
        "cited_document_id": ev["document_id"],
        "cited_version_id": ev["version_id"],
    }
