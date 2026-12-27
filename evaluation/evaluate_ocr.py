"""Task 1 OCR CER evaluation (against ocr_ground_truth.jsonl) & checked NER precision/recall/F1."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import METRICS_DIR, OCR_GT_PATH, PREDICTIONS_DIR
from modules.document_processor import process_required_documents
from modules.entity_extractor import evaluate_ner, extract_entities
from modules.ocr_engine import compute_cer


# Checked gold NER sample over the 5 short one-page client PDFs + synthetic English OCR reference
# Each tuple is (document_id, exact_entity_value, entity_type)
CHECKED_NER_GOLD: list[tuple[str, str, str]] = [
    ("matter-a-petition", "Aster Components", "ORGANIZATION"),
    ("matter-a-petition", "Horizon Assemblies", "ORGANIZATION"),
    ("matter-a-petition", "INR 480,000", "MONEY"),
    ("matter-a-petition", "12 February 2026", "DATE"),
    ("matter-a-petition", "15 March 2026", "DATE"),
    ("matter-a-petition", "INR 80,000", "MONEY"),
    ("matter-a-petition", "INR 400,000", "MONEY"),
    ("matter-a-petition", "29 March 2026", "DATE"),
    ("matter-a-response-v1", "Horizon Assemblies", "ORGANIZATION"),
    ("matter-a-response-v1", "Aster Components", "ORGANIZATION"),
    ("matter-a-response-v1", "INR 480,000", "MONEY"),
    ("matter-a-response-v1", "28 March 2026", "DATE"),
    ("matter-a-response-v1", "29 March 2026", "DATE"),
    ("matter-b-note", "Malabar Trading", "ORGANIZATION"),
    ("matter-b-note", "Coastal Devices", "ORGANIZATION"),
    ("matter-b-note", "INR 480,000", "MONEY"),
    ("matter-b-note", "INR 160,000", "MONEY"),
    ("matter-b-note", "7 April 2026", "DATE"),
    ("matter-b-note", "INR 320,000", "MONEY"),
    ("matter-b-note", "INR 210,000", "MONEY"),
]


def evaluate_task1_ocr_and_ner(force_reprocess: bool = False) -> dict[str, Any]:
    processed = process_required_documents(force_reprocess=force_reprocess)
    records = processed["records"]
    by_doc_ver = {(r["document_id"], r["version_id"]): r for r in records}

    # 1. OCR Evaluation against data/references/ocr_ground_truth.jsonl
    gt_rows = [json.loads(line) for line in OCR_GT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    ocr_results = []
    for gt in gt_rows:
        doc_id = gt["document_id"]
        rec = next((r for r in records if r["document_id"] == doc_id), None)
        pred_text = rec["extraction"]["text"] if rec else ""
        ref_text = gt["reference_text"]

        exact_metrics = compute_cer(pred_text, ref_text, normalize_whitespace=False)
        norm_metrics = compute_cer(pred_text, ref_text, normalize_whitespace=True)

        # Critical semantic preservation checks (amounts & negations)
        preserved_not = ("NOT" in pred_text or "not" in pred_text) if gt["language"] == "en" else ("नहीं" in pred_text)
        preserved_480k = ("480,000" in pred_text or "4,80,000" in pred_text)
        preserved_80k = "80,000" in pred_text

        ocr_results.append(
            {
                "document_id": doc_id,
                "language": gt["language"],
                "page": gt["page"],
                "ocr_engine": rec["extraction"].get("ocr_engine", rec["extraction"].get("mode_used")) if rec else "none",
                "exact_cer": exact_metrics["cer"],
                "exact_edit_distance": exact_metrics["edit_distance"],
                "exact_ref_chars": exact_metrics["reference_char_count"],
                "normalized_cer": norm_metrics["cer"],
                "normalized_edit_distance": norm_metrics["edit_distance"],
                "normalized_ref_chars": norm_metrics["reference_char_count"],
                "preserved_negation": preserved_not,
                "preserved_480k": preserved_480k,
                "preserved_80k": preserved_80k,
                "predicted_text": pred_text,
                "reference_text": ref_text,
            }
        )

    avg_exact_cer = round(sum(r["exact_cer"] for r in ocr_results) / max(1, len(ocr_results)), 6)
    avg_norm_cer = round(sum(r["normalized_cer"] for r in ocr_results) / max(1, len(ocr_results)), 6)

    # 2. NER Evaluation on checked sample
    pred_ner: list[tuple[str, str, str]] = []
    target_docs = [
        ("matter-a-petition", "v1", "matter-a-petition"),
        ("matter-a-response", "v1", "matter-a-response-v1"),
        ("matter-b-note", "v1", "matter-b-note"),
    ]
    for doc_id, ver_id, eval_doc_key in target_docs:
        rec = by_doc_ver.get((doc_id, ver_id))
        if rec:
            for ent in rec["entities"]:
                if ent["entity_type"] in {"ORGANIZATION", "MONEY", "DATE"}:
                    pred_ner.append((eval_doc_key, ent["value"], ent["entity_type"]))

    ner_metrics = evaluate_ner(pred_ner, CHECKED_NER_GOLD)

    # 3. Check Hindi Contract Act p.2 quality switch
    hi_statute = by_doc_ver.get(("statute-contract-source-hi", "download-snapshot"))
    en_statute = by_doc_ver.get(("statute-contract-extract-source", "download-snapshot"))

    summary = {
        "ocr_evaluation": {
            "sample_size": len(ocr_results),
            "normalization_rule": "NFC Unicode normalization + collapsed ASCII/Unicode whitespace (applied identically to prediction and reference)",
            "average_exact_cer": avg_exact_cer,
            "average_normalized_cer": avg_norm_cer,
            "individual_results": ocr_results,
            "limitations": [
                "Synthetic OCR ground truth covers only 2 controlled pages (1 English, 1 Hindi).",
                "Devanagari matra/conjunct errors or line-break differences increase exact CER even when key numeric amounts and negations ('NOT'/'नहीं') are preserved.",
                "Native PDF extraction of Hindi statute page 2 contains corrupted legacy glyph encodings ('अविवियम' instead of 'अधिनियम'); quality gate automatically triggers OCR fallback.",
            ],
        },
        "ner_evaluation": ner_metrics,
        "statute_checks": {
            "english_page_31_mode": en_statute["extraction"]["mode_used"] if en_statute else None,
            "hindi_page_2_mode": hi_statute["extraction"]["mode_used"] if hi_statute else None,
            "hindi_page_2_native_quality": hi_statute["extraction"]["native_quality"] if hi_statute else None,
        },
        "duplicate_check": processed["duplicate_check"],
    }

    (METRICS_DIR / "task1_ocr_ner_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task1_ocr_predictions.json").write_text(
        json.dumps(ocr_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = evaluate_task1_ocr_and_ner()
    print(json.dumps({k: v for k, v in res.items() if k != "ocr_evaluation"}, indent=2, ensure_ascii=False))
    print("OCR avg exact CER:", res["ocr_evaluation"]["average_exact_cer"])
    print("OCR avg normalized CER:", res["ocr_evaluation"]["average_normalized_cer"])
    for r in res["ocr_evaluation"]["individual_results"]:
        print(f"  {r['document_id']} ({r['language']}): exact_cer={r['exact_cer']}, norm_cer={r['normalized_cer']}, neg={r['preserved_negation']}, 480k={r['preserved_480k']}, 80k={r['preserved_80k']}")
