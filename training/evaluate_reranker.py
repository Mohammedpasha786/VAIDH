"""Task 3 Public Evaluation: Identical Top-20 Hybrid Candidate Pool -> Frozen Reranker A & B."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    EVAL_TOP_K,
    HYBRID_CANDIDATE_POOL_SIZE,
    LOGS_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    RETRIEVAL_QUERIES_PATH,
    RETRIEVAL_REFS_PATH,
)
from evaluation.evaluate_retrieval import score_ranked_results
from modules.hybrid_retrieval import HybridRetriever, derive_question_from_petition
from modules.passage_reranker import PassageReranker
from training.train_reranker import RERANKER_A_CKPT, RERANKER_B_CKPT


def evaluate_task3_rerankers(hybrid: HybridRetriever | None = None) -> dict[str, Any]:
    hybrid = hybrid or HybridRetriever()
    reranker_a = PassageReranker(RERANKER_A_CKPT, encoder_model=hybrid.dense._load_encoder())
    reranker_b = PassageReranker(RERANKER_B_CKPT, encoder_model=hybrid.dense._load_encoder())

    queries = [json.loads(l) for l in RETRIEVAL_QUERIES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {
        r["query_id"]: r["relevant_passages"]
        for r in [json.loads(l) for l in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    q10_q = derive_question_from_petition()["generated_question"]

    per_question = []
    predictions_dump = {}

    for q_row in queries:
        qid = q_row["query_id"]
        q_text = q10_q if q_row.get("input_type") == "petition" else q_row["question"]
        court = q_row.get("court")
        date_to = q_row.get("decision_date_to")
        doc_type = q_row.get("document_type")
        ref_passages = refs.get(qid, [])

        # Retrieve up to 20 Hybrid candidate passages (never inserting missing positive passages!)
        pool = hybrid.search(
            q_text,
            top_k=HYBRID_CANDIDATE_POOL_SIZE,
            court=court,
            decision_date_to=date_to,
            document_type=doc_type,
        )

        # Supply identical candidate pool to both frozen rerankers
        enc = reranker_a._get_encoder()
        q_emb = enc.encode([q_text], normalize_embeddings=True, convert_to_numpy=True)[0]
        p_embs = enc.encode([c["text"] for c in pool], normalize_embeddings=True, convert_to_numpy=True) if pool else None

        ranked_a = reranker_a.score_and_rerank(q_text, pool, query_embedding=q_emb, passage_embeddings=p_embs)
        ranked_b = reranker_b.score_and_rerank(q_text, pool, query_embedding=q_emb, passage_embeddings=p_embs)

        h_score = score_ranked_results(pool, ref_passages, k=EVAL_TOP_K)
        a_score = score_ranked_results(ranked_a, ref_passages, k=EVAL_TOP_K)
        b_score = score_ranked_results(ranked_b, ref_passages, k=EVAL_TOP_K)

        per_question.append(
            {
                "query_id": qid,
                "pool_size": len(pool),
                "question": q_text,
                "hybrid": h_score,
                "hybrid_plus_reranker_a": a_score,
                "hybrid_plus_reranker_b": b_score,
            }
        )

        predictions_dump[qid] = {
            "question": q_text,
            "pool_size": len(pool),
            "candidate_pool_passage_ids": [p["passage_id"] for p in pool],
            "hybrid_top5": [{"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["score"]} for p in pool[:5]],
            "reranker_a_top5": [{"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["reranker_score"], "hybrid_rank": p["hybrid_rank"]} for p in ranked_a[:5]],
            "reranker_b_top5": [{"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["reranker_score"], "hybrid_rank": p["hybrid_rank"]} for p in ranked_b[:5]],
        }

    def _agg(key: str) -> dict[str, float]:
        n = max(1, len(per_question))
        return {
            "mean_passage_recall_at_5": round(sum(r[key]["passage_recall_at_5"] for r in per_question) / n, 4),
            "mean_passage_mrr_at_5": round(sum(r[key]["passage_mrr_at_5"] for r in per_question) / n, 4),
            "mean_doc_recall_at_5": round(sum(r[key]["doc_recall_at_5"] for r in per_question) / n, 4),
            "mean_doc_mrr_at_5": round(sum(r[key]["doc_mrr_at_5"] for r in per_question) / n, 4),
        }

    train_log_path = LOGS_DIR / "task3_reranker_training_log.json"
    train_log = json.loads(train_log_path.read_text(encoding="utf-8")) if train_log_path.exists() else {}

    summary = {
        "candidate_pool_max_size": HYBRID_CANDIDATE_POOL_SIZE,
        "validation_selected_configuration": train_log.get("validation_results", {}).get("preferred_configuration_selected_on_val"),
        "aggregate_metrics": {
            "hybrid": _agg("hybrid"),
            "hybrid_plus_reranker_a": _agg("hybrid_plus_reranker_a"),
            "hybrid_plus_reranker_b": _agg("hybrid_plus_reranker_b"),
        },
        "per_question": per_question,
    }

    (METRICS_DIR / "task3_reranker_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task3_reranker_predictions.json").write_text(
        json.dumps(predictions_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = evaluate_task3_rerankers()
    print("Aggregate:", json.dumps(res["aggregate_metrics"], indent=2))
    for r in res["per_question"]:
        print(
            f"  {r['query_id']} (pool={r['pool_size']}): "
            f"H(MRR={r['hybrid']['passage_mrr_at_5']}, R@5={r['hybrid']['passage_recall_at_5']}) | "
            f"A(MRR={r['hybrid_plus_reranker_a']['passage_mrr_at_5']}, R@5={r['hybrid_plus_reranker_a']['passage_recall_at_5']}) | "
            f"B(MRR={r['hybrid_plus_reranker_b']['passage_mrr_at_5']}, R@5={r['hybrid_plus_reranker_b']['passage_recall_at_5']})"
        )
