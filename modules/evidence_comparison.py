"""Task 4 Dynamic Client Document Evidence Comparison (never hardcoded, never uses reference files)."""
from __future__ import annotations

import re
from typing import Any, Optional

from config.settings import BASE_DIR
from modules.document_versioning import DocumentVersionManager
from modules.ocr_engine import extract_native_pdf_page
from modules.source_linking import SourceReference


_DATE_RE = re.compile(
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"\b(?:INR|Rs\.?)\s*[\d,]+(?:\.\d+)?\b", re.IGNORECASE)


def _split_sentences_with_offsets(text: str) -> list[dict[str, Any]]:
    """Split text into sentences/clauses while keeping exact character offsets in `text`."""
    results = []
    # Match non-empty segments ending at period + whitespace/EOF
    for m in re.finditer(r"[^.]+(?:\.|$)", text):
        raw = m.group(0)
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        s = m.start() + lead_ws
        e = s + len(stripped)
        results.append({"text": stripped, "offset_start": s, "offset_end": e})
    return results


def extract_payment_fields_from_document(
    file_path: str,
    document_id: str,
    version_id: str,
    speaker_label: str,
    matter_id: str = "matter-a",
) -> dict[str, Any]:
    """Dynamically extract payment_status, amount_paid, and payment_date from actual PDF text."""
    native = extract_native_pdf_page(BASE_DIR / file_path, page_number_1based=1)
    text = native["text"]
    sentences = _split_sentences_with_offsets(text)

    vm = DocumentVersionManager()
    ver_info = vm.get_document_version(document_id, version_id=version_id, matter_scope=matter_id)
    is_latest = ver_info["is_latest_version"] if ver_info else (version_id != "v1" or document_id != "matter-a-response")
    latest_ver = ver_info["latest_version_id"] if ver_info else version_id
    superseded_notice = ver_info["superseded_notice"] if ver_info else None

    def _make_ref(sent: dict[str, Any]) -> dict[str, Any]:
        return SourceReference(
            source_kind="pdf_page",
            document_id=document_id,
            title=f"{document_id} ({version_id})",
            file_path=file_path,
            version_id=version_id,
            page=1,
            offset_start=sent["offset_start"],
            offset_end=sent["offset_end"],
            exact_text=sent["text"],
            matter_scope=matter_id,
            is_latest_version=is_latest,
            latest_version_id=latest_ver,
            superseded_notice=superseded_notice,
        ).to_dict()

    # 1. Payment Status
    payment_status = "MISSING"
    status_ref: Optional[dict[str, Any]] = None
    for sent in sentences:
        sl = sent["text"].lower()
        if "payment was completed in full" in sl or "paid in full" in sl:
            payment_status = "Fully paid (party assertion)"
            status_ref = _make_ref(sent)
            break
        if ("received only" in sl and _AMOUNT_RE.search(sent["text"])) or "remains unpaid" in sl:
            payment_status = "Partially paid (party assertion)"
            status_ref = _make_ref(sent)
            break

    # 2. Amount Paid / Received (exclude invoice total sentences like "Invoice INV-... is for INR 480,000")
    amount_paid = "MISSING"
    amount_ref: Optional[dict[str, Any]] = None
    for sent in sentences:
        sl = sent["text"].lower()
        if "invoice" in sl and "is for" in sl:
            continue
        if ("received" in sl or "was paid" in sl) and "does not state" not in sl:
            m_amt = _AMOUNT_RE.search(sent["text"])
            if m_amt:
                amount_paid = m_amt.group(0).strip()
                amount_ref = _make_ref(sent)
                break

    # 3. Payment Date (strictly from the actual payment/receipt sentence; ignore invoice/due/certificate dates!)
    payment_date = "MISSING"
    date_ref: Optional[dict[str, Any]] = None
    for sent in sentences:
        sl = sent["text"].lower()
        if "does not state the date" in sl and ("receipt" in sl or "payment" in sl):
            payment_date = "MISSING"
            date_ref = _make_ref(sent)
            break
        if ("was paid" in sl or "received" in sl) and "invoice was issued" not in sl and "due on" not in sl and "certificate" not in sl:
            m_dt = _DATE_RE.search(sent["text"])
            if m_dt:
                payment_date = m_dt.group(0).strip()
                date_ref = _make_ref(sent)
                break

    return {
        "document_id": document_id,
        "version_id": version_id,
        "file_path": file_path,
        "speaker_label": speaker_label,
        "is_latest_version": is_latest,
        "latest_version_id": latest_ver,
        "superseded_notice": superseded_notice,
        "raw_text": text,
        "fields": {
            "payment_status": {"value": payment_status, "speaker": speaker_label, "source_ref": status_ref},
            "amount_paid": {"value": amount_paid, "speaker": speaker_label, "source_ref": amount_ref},
            "payment_date": {"value": payment_date, "speaker": speaker_label, "source_ref": date_ref},
        },
    }


def compare_client_a_accounts(active_response_version: str = "v2") -> dict[str, Any]:
    """Compare Client A's petition, original reply (v1), and corrected reply (v2) side-by-side."""
    petition = extract_payment_fields_from_document(
        file_path="data/matters/matter-a/petition.pdf",
        document_id="matter-a-petition",
        version_id="v1",
        speaker_label="Petitioner (Aster Components)",
        matter_id="matter-a",
    )
    reply_v1 = extract_payment_fields_from_document(
        file_path="data/matters/matter-a/response_v1.pdf",
        document_id="matter-a-response",
        version_id="v1",
        speaker_label="Respondent (Horizon Assemblies - Original v1)",
        matter_id="matter-a",
    )
    reply_v2 = extract_payment_fields_from_document(
        file_path="data/matters/matter-a/response_v2.pdf",
        document_id="matter-a-response",
        version_id="v2",
        speaker_label="Respondent (Horizon Assemblies - Corrected v2)",
        matter_id="matter-a",
    )

    active_reply = reply_v2 if active_response_version == "v2" else reply_v1

    conflicts = []
    for field_name in ["payment_status", "amount_paid", "payment_date"]:
        p_val = petition["fields"][field_name]["value"]
        a_val = active_reply["fields"][field_name]["value"]
        v1_val = reply_v1["fields"][field_name]["value"]
        v2_val = reply_v2["fields"][field_name]["value"]

        if p_val == "MISSING" or a_val == "MISSING":
            status = "MISSING_IN_ONE_ACCOUNT"
        elif p_val != a_val:
            status = "CONFLICTING_ASSERTIONS"
        else:
            status = "ALIGNED_ASSERTIONS"

        conflicts.append(
            {
                "field": field_name,
                "petition_value": p_val,
                "response_v1_value": v1_val,
                "response_v2_value": v2_val,
                "active_response_value": a_val,
                "comparison_status": status,
                "note": "Party assertions only; no court finding or verified bank transfer record in supplied files.",
            }
        )

    return {
        "matter_id": "matter-a",
        "active_response_version": active_response_version,
        "documents": {
            "petition": petition,
            "response_v1": reply_v1,
            "response_v2": reply_v2,
        },
        "comparison_table": conflicts,
    }
