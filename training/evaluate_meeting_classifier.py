"""Task 4 Evaluate Initial Baseline vs Fine-Tuned Meeting Classifier on public_eval + Generate Client A Minutes."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import MEETING_PUBLIC_EVAL_PATH, METRICS_DIR, PREDICTIONS_DIR
from modules.meeting_classifier import (
    MeetingRoleClassifier,
    compute_macro_f1_metrics,
    load_meeting_split_examples,
)
from modules.meeting_minutes import generate_meeting_minutes
from training.train_meeting_classifier import BASELINE_MODEL_DIR, FINETUNED_MODEL_DIR


def evaluate_meeting_models() -> dict[str, Any]:
    eval_examples = load_meeting_split_examples(MEETING_PUBLIC_EVAL_PATH)
    gold_ids = [ex["label_id"] for ex in eval_examples]

    baseline_clf = MeetingRoleClassifier(BASELINE_MODEL_DIR)
    finetuned_clf = MeetingRoleClassifier(FINETUNED_MODEL_DIR)

    base_preds = baseline_clf.predict_examples(eval_examples, batch_size=64, max_length=96)
    ft_preds = finetuned_clf.predict_examples(eval_examples, batch_size=64, max_length=96)

    base_metrics = compute_macro_f1_metrics(gold_ids, [p["predicted_label_id"] for p in base_preds])
    ft_metrics = compute_macro_f1_metrics(gold_ids, [p["predicted_label_id"] for p in ft_preds])

    # Generate Client A's structured minutes strictly from fine-tuned model's predicted roles
    client_a_preds = [p for p in ft_preds if p["meeting_id"] == "matter-a-meeting"]
    client_a_minutes = generate_meeting_minutes(client_a_preds, matter_id="matter-a")

    comparison = {
        "public_eval_meetings": 10,
        "public_eval_spans": len(eval_examples),
        "baseline_explanation": baseline_clf.meta.get("explanation"),
        "initial_baseline": base_metrics,
        "fine_tuned": ft_metrics,
        "macro_f1_gain": round(ft_metrics["macro_f1"] - base_metrics["macro_f1"], 4),
        "limitations": [
            "Synthetic legal meetings contain only 80 training transcripts (3,893 spans) with recurring template phrases, limiting generalization to spontaneous or unscripted meeting speech.",
            "Boundary cases such as RECOMMENDATION vs ACTION_ITEM (polite requests) and DECISION vs ACTION_ITEM depend heavily on surrounding-turn context.",
        ],
    }

    (METRICS_DIR / "task4_meeting_metrics.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task4_meeting_baseline_predictions.json").write_text(
        json.dumps(base_preds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task4_meeting_finetuned_predictions.json").write_text(
        json.dumps(ft_preds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "client_a_minutes.json").write_text(
        json.dumps(client_a_minutes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return comparison


if __name__ == "__main__":
    res = evaluate_meeting_models()
    print(f"Baseline Macro-F1: {res['initial_baseline']['macro_f1']} | Fine-tuned Macro-F1: {res['fine_tuned']['macro_f1']}")
    for row in res["fine_tuned"]["per_class"]:
        print(f"  {row['label']:22s} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} (n={row['reference_count']})")
