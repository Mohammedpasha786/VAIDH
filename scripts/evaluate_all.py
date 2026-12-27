"""End-to-end evaluation script executing Tasks 1 through 5 and saving all metrics/predictions."""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.evaluate_claims import evaluate_task4_claims
from evaluation.evaluate_graph import evaluate_task2_graph
from evaluation.evaluate_ocr import evaluate_task1_ocr_and_ner
from evaluation.evaluate_performance import evaluate_task5_performance_and_scenarios
from evaluation.evaluate_retrieval import evaluate_task2_retrieval
from training.evaluate_meeting_classifier import evaluate_meeting_models
from training.evaluate_reranker import evaluate_task3_rerankers


def main() -> None:
    print("[1/7] Evaluating Task 1 OCR (CER) & NER...")
    t1 = evaluate_task1_ocr_and_ner()
    print(f"      Avg exact CER={t1['ocr_evaluation']['average_exact_cer']}, NER F1={t1['ner_evaluation']['f1']}")

    print("[2/7] Evaluating Task 2 Retrieval (Sparse vs Dense vs Hybrid, Q01-Q10)...")
    t2 = evaluate_task2_retrieval()
    print(f"      Hybrid MRR@5={t2['aggregate_metrics']['hybrid']['mean_passage_mrr_at_5']}")

    print("[3/7] Evaluating Task 2 Knowledge Graph (OFF vs ON on Q01, Q04, Q09)...")
    t2g = evaluate_task2_graph()
    print(
        f"      Graph OFF MRR@5={t2g['aggregate_graph_disabled']['mean_passage_mrr_at_5']} | "
        f"ON MRR@5={t2g['aggregate_graph_enabled']['mean_passage_mrr_at_5']}"
    )

    print("[4/7] Evaluating Task 3 Rerankers (Hybrid vs Config A vs Config B on shared pool<=20)...")
    t3 = evaluate_task3_rerankers()
    print(f"      Aggregate A MRR@5={t3['aggregate_metrics']['hybrid_plus_reranker_a']['mean_passage_mrr_at_5']}, B MRR@5={t3['aggregate_metrics']['hybrid_plus_reranker_b']['mean_passage_mrr_at_5']}")

    print("[5/7] Evaluating Task 4 Claim Verification (C01-C09)...")
    t4c = evaluate_task4_claims()
    print(f"      Accuracy={t4c['accuracy']}, FAR={t4c['false_acceptance_rate']}")

    print("[6/7] Evaluating Task 4 Meeting Role Classifier + Generating Client A Minutes...")
    t4m = evaluate_meeting_models()
    print(f"      Baseline Macro-F1={t4m['initial_baseline']['macro_f1']} -> Fine-tuned Macro-F1={t4m['fine_tuned']['macro_f1']}")

    print("[7/7] Evaluating Task 5 Optimization Benchmark & Scenario Checks...")
    t5 = evaluate_task5_performance_and_scenarios()
    print(f"      Latency reduction={t5['performance_benchmark']['latency_reduction_pct']}%, Scenarios={t5['scenario_checks']['passed_scenarios']}/{t5['scenario_checks']['total_scenarios']}")


if __name__ == "__main__":
    main()
