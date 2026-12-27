"""End-to-end training script for both mandatory ML components (Task 3 Rerankers + Task 4 Meeting Classifier)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.create_relevance_pairs import build_relevance_dataset
from training.train_meeting_classifier import train_meeting_classifier
from training.train_reranker import run_reranker_training_and_ablation


def main() -> None:
    print("[1/3] Verifying Task 3 checked relevance pairs dataset...")
    rel = build_relevance_dataset()
    print(f"      {rel['total_pairs']} pairs ({rel['train_pairs']} train, {rel['val_pairs']} val).")

    print("[2/3] Training Task 3 Passage Reranker Config A & Config B (val ablation + full retrain)...")
    rerank_summary = run_reranker_training_and_ablation()
    print(json.dumps(rerank_summary["validation_results"], indent=2))

    print("[3/3] Saving baseline & fine-tuning Task 4 Contextual Meeting Role Classifier...")
    meet_summary = train_meeting_classifier()
    print(
        f"      Selected epoch {meet_summary['selected_epoch_on_dev']} "
        f"(dev Macro-F1: {meet_summary['best_dev_macro_f1']} vs baseline {meet_summary['baseline_dev_macro_f1']})."
    )


if __name__ == "__main__":
    main()
