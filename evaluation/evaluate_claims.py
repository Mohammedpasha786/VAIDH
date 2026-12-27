"""Task 4 Claim Verification Evaluation across all 9 cases C01-C09 in claim_checks.jsonl."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import CLAIM_CHECKS_PATH, METRICS_DIR, PREDICTIONS_DIR
from modules.claim_verification import verify_claim_against_evidence


def evaluate_task4_claims() -> dict[str, Any]:
    rows = [json.loads(line) for line in CLAIM_CHECKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    results = []
    # 1. Predict first WITHOUT reading reference_status
    for row in rows:
        pred = verify_claim_against_evidence(
            claim=row["claim"],
            matter_id=row["matter_id"],
            cited_evidence=row["cited_evidence"],
        )
        results.append(
            {
                "claim_id": row["claim_id"],
                "matter_id": row["matter_id"],
                "claim": row["claim"],
                "cited_document_id": row["cited_evidence"]["document_id"],
                "cited_version_id": row["cited_evidence"].get("version_id", "public_corpus"),
                "counterfactual_of": row.get("counterfactual_of"),
                "predicted_decision": pred["decision"],
                "reason": pred["reason"],
                "passage_text": pred["passage_text"],
            }
        )

    # 2. Score against reference_status AFTER prediction
    correct_count = 0
    supported_total = 0
    supported_accepted = 0
    unsupported_total = 0
    unsupported_wrongly_accepted = 0
    decision_counts = {"supported": 0, "unsupported": 0, "needs_review": 0}

    for res, row in zip(results, rows):
        ref_raw = row["reference_status"]
        expected = "supported" if ref_raw == "supported_as_party_assertion" else "unsupported"
        pred_dec = res["predicted_decision"]
        decision_counts[pred_dec] = decision_counts.get(pred_dec, 0) + 1

        is_correct = pred_dec == expected  # 'needs_review' is undecided and NOT correct
        if is_correct:
            correct_count += 1

        if expected == "supported":
            supported_total += 1
            if pred_dec == "supported":
                supported_accepted += 1
        else:
            unsupported_total += 1
            if pred_dec == "supported":
                unsupported_wrongly_accepted += 1

        res["reference_status_raw"] = ref_raw
        res["expected_decision"] = expected
        res["is_correct"] = is_correct

    total = len(results)
    accuracy = round(correct_count / total, 4) if total else 0.0
    far = round(unsupported_wrongly_accepted / unsupported_total, 4) if unsupported_total else 0.0

    # Counterfactual pair C03 vs C04
    c03 = next((r for r in results if r["claim_id"] == "C03"), None)
    c04 = next((r for r in results if r["claim_id"] == "C04"), None)

    summary = {
        "total_claims": total,
        "correct_decisions": correct_count,
        "accuracy": accuracy,
        "false_acceptance_rate": far,
        "supported_accepted": f"{supported_accepted}/{supported_total}",
        "unsupported_wrongly_accepted": f"{unsupported_wrongly_accepted}/{unsupported_total}",
        "decision_counts": decision_counts,
        "counterfactual_c03_vs_c04": {
            "fixed_claim": c03["claim"] if c03 else None,
            "c03_original_v1_decision": c03["predicted_decision"] if c03 else None,
            "c04_corrected_v2_decision": c04["predicted_decision"] if c04 else None,
        },
        "limitations": [
            "Rule-based claim verifier handles attribution ('court found' vs 'party says'), exact amount/date verification, negation cues, and client isolation cleanly on structured disputes, but could return 'needs_review' on unseen paraphrased legal nuances without an NLI cross-encoder."
        ],
        "per_case": results,
    }

    (METRICS_DIR / "task4_claim_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task4_claim_predictions.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = evaluate_task4_claims()
    print(f"Accuracy: {out['accuracy']} ({out['correct_decisions']}/{out['total_claims']}), FAR: {out['false_acceptance_rate']}")
    print("Decision counts:", out["decision_counts"])
    for r in out["per_case"]:
        print(f"  {r['claim_id']}: pred={r['predicted_decision']} expected={r['expected_decision']} correct={r['is_correct']}")
