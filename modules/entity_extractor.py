"""Named Entity Recognition (NER) with exact source offsets and Precision/Recall/F1 evaluation."""
from __future__ import annotations

import re
from typing import Any, Optional

from modules.source_linking import SourceReference


_ORG_SUFFIXES = (
    r"(?:Components|Assemblies|Trading|Devices|Ltd\.?|Limited|Pvt\.?\s*Ltd\.?|"
    r"Corporation|Corp\.?|Industries|Enterprises|Associates|Bank|Authority|Union\s+of\s+India|"
    r"Government\s+of\s+India|Supreme\s+Court\s+of\s+India|High\s+Court)"
)

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # MONEY / AMOUNT (English + Hindi)
    (
        "MONEY",
        re.compile(
            r"(?:(?:INR|Rs\.?|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?|thousand))?|"
            r"\d[\d,]*(?:\.\d+)?\s*(?:rupees|रुपये|रुपए|लाख|करोड़))",
            re.IGNORECASE,
        ),
    ),
    # DATE (English + Hindi)
    (
        "DATE",
        re.compile(
            r"(?:\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|"
            r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|"
            r"\d{1,2}\s+(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)\s+\d{4})",
            re.IGNORECASE,
        ),
    ),
    # LEGAL_REFERENCE (Sections, Articles, Orders, Acts, Citations)
    (
        "LEGAL_REFERENCE",
        re.compile(
            r"(?:\b(?:Section|Sections|Sec\.?|s\.|Article|Order\s+[IVXLC]+(?:\s+Rule\s+\d+)?)\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Z][A-Za-z\s,]+\d{4})?|"
            r"\b(?:Indian\s+Contract\s+Act,\s*1872|Arbitration\s+and\s+Conciliation\s+Act,\s*1996|"
            r"Limitation\s+Act,\s*1963|Sale\s+of\s+Goods\s+Act,\s*1930|"
            r"Transfer\s+of\s+Property\s+Act,\s*1882|Code\s+of\s+Civil\s+Procedure,\s*1908|"
            r"Bharatiya\s+Sakshya\s+Adhiniyam,\s*2023)\b|"
            r"(?:भारतीय\s+संविदा\s+अधिनियम,?\s*1872|धारा\s*\d+[कखग]?))",
        ),
    ),
    # ORGANIZATION
    (
        "ORGANIZATION",
        re.compile(
            rf"\b[A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){{0,4}}\s+{_ORG_SUFFIXES}\b"
        ),
    ),
]

_KNOWN_PERSON_NAMES = [
    "Nisha",
    "Arjun",
    "Meera",
    "Ramesh",
    "Suresh",
    "K. Ramaswamy",
    "B.N. Srikrishna",
]


def extract_entities(
    text: str,
    document_id: str,
    file_path: str,
    version_id: str = "v1",
    page: Optional[int] = 1,
    matter_scope: str = "public_corpus",
    source_kind: str = "pdf_page",
    is_latest_version: bool = True,
    latest_version_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Extract PERSON, ORGANIZATION, DATE, MONEY, and LEGAL_REFERENCE entities with clickable source links."""
    raw_spans: list[tuple[int, int, str, str]] = []

    for ent_type, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            raw_spans.append((m.start(), m.end(), ent_type, m.group(0).strip()))

    # PERSON: honorifics, 'Justice ...', 'Shri ...', 'Mr./Ms. ...', or known speaker/party names
    person_patterns = [
        re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Justice|Shri|Smt\.|Adv\.?)\s+[A-Z][A-Za-z.]+(?:\s+[A-Z][A-Za-z.]+){0,2}"),
        re.compile(r"^\[M\d+\]\s+([A-Z][a-z]+):", re.MULTILINE),
    ]
    for pat in person_patterns:
        for m in pat.finditer(text):
            grp = 1 if pat.groups else 0
            raw_spans.append((m.start(grp), m.end(grp), "PERSON", m.group(grp).strip()))

    for name in _KNOWN_PERSON_NAMES:
        for m in re.finditer(rf"\b{re.escape(name)}\b", text):
            raw_spans.append((m.start(), m.end(), "PERSON", m.group(0)))

    # Deduplicate overlapping spans (prefer longer spans, then earlier start)
    raw_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    selected: list[tuple[int, int, str, str]] = []
    for s, e, etype, val in raw_spans:
        if any(not (e <= ps or s >= pe) for ps, pe, _, _ in selected):
            continue
        selected.append((s, e, etype, val))

    entities: list[dict[str, Any]] = []
    for s, e, etype, val in selected:
        # Extract surrounding sentence/line as context
        line_start = text.rfind("\n", 0, s) + 1
        line_end = text.find("\n", e)
        if line_end == -1:
            line_end = len(text)
        sentence = text[line_start:line_end].strip()

        ref = SourceReference(
            source_kind=source_kind,
            document_id=document_id,
            title=document_id,
            file_path=file_path,
            version_id=version_id,
            page=page,
            offset_start=s,
            offset_end=e,
            exact_text=sentence or val,
            matter_scope=matter_scope,
            is_latest_version=is_latest_version,
            latest_version_id=latest_version_id,
        )
        entities.append(
            {
                "value": val,
                "entity_type": etype,
                "document_id": document_id,
                "version_id": version_id,
                "page": page,
                "offset_start": s,
                "offset_end": e,
                "context_sentence": sentence,
                "source_ref": ref.to_dict(),
            }
        )
    return entities


def evaluate_ner(
    predictions: list[tuple[str, str, str]],
    gold: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """
    Exact span+label matching: items are tuples (document_id, normalized_value, entity_type).
    Computes precision, recall, F1, correct (TP), extra (FP), missed (FN).
    """
    pred_set = {(d, v.strip(), t) for d, v, t in predictions}
    gold_set = {(d, v.strip(), t) for d, v, t in gold}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "sample_size_entities": len(gold_set),
        "predicted_count": len(pred_set),
        "correct_tp": tp,
        "extra_fp": fp,
        "missed_fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives": sorted(list(pred_set - gold_set)),
        "false_negatives": sorted(list(gold_set - pred_set)),
    }
