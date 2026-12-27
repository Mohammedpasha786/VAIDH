"""Task 2 Retrieval Evaluation across Q01-Q10 for Sparse, Dense, and Hybrid."""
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
    METRICS_DIR,
    PASSAGE_OVERLAP_MIN_RATIO,
    PREDICTIONS_DIR,
    RETRIEVAL_QUERIES_PATH,
    RETRIEVAL_REFS_PATH,
)
from modules.hybrid_retrieval import (
    HybridRetriever,
    derive_question_from_petition,
    generate_grounded_answer,
)


def passage_matches_reference(
    retrieved: dict[str, Any],
    ref: dict[str, Any],
    min_overlap_ratio: float = PASSAGE_OVERLAP_MIN_RATIO,
) -> bool:
    """
    Declared passage-matching rule (fixed prior to comparison):
    1. Same document_id (and matching text_sha256 when available).
    2. Character span overlap / reference span length >= min_overlap_ratio (0.25).
    """
    if retrieved.get("document_id") != ref.get("document_id"):
        return False
    if ref.get("text_sha256") and retrieved.get("text_sha256") and retrieved["text_sha256"] != ref["text_sha256"]:
        return False
    rs, re_ = int(retrieved["offset_start"]), int(retrieved["offset_end"])
    gs, ge = int(ref["offset_start"]), int(ref["offset_end"])
    overlap = max(0, min(re_, ge) - max(rs, gs))
    ref_len = max(1, ge - gs)
    return (overlap / ref_len) >= min_overlap_ratio


def score_ranked_results(
    ranked_passages: list[dict[str, Any]],
    reference_passages: list[dict[str, Any]],
    k: int = EVAL_TOP_K,
    min_overlap_ratio: float = PASSAGE_OVERLAP_MIN_RATIO,
) -> dict[str, Any]:
    """Compute both passage-level and document-level Recall@k and MRR@k."""
    top_k = ranked_passages[:k]
    n_refs = len(reference_passages)

    # Passage-level: count each reference once
    matched_ref_indices: set[int] = set()
    first_passage_hit_rank: int | None = None
    for rank_idx, cand in enumerate(top_k, start=1):
        for ref_i, ref in enumerate(reference_passages):
            if ref_i in matched_ref_indices:
                continue
            if passage_matches_reference(cand, ref, min_overlap_ratio=min_overlap_ratio):
                matched_ref_indices.add(ref_i)
                if first_passage_hit_rank is None:
                    first_passage_hit_rank = rank_idx

    passage_recall = len(matched_ref_indices) / n_refs if n_refs else 0.0
    passage_mrr = (1.0 / first_passage_hit_rank) if first_passage_hit_rank is not None else 0.0

    # Document-level: deduplicate by document_id before taking top k
    seen_docs: list[str] = []
    for cand in ranked_passages:
        did = cand["document_id"]
        if did not in seen_docs:
            seen_docs.append(did)
        if len(seen_docs) >= k:
            break

    ref_doc_ids = []
    for ref in reference_passages:
        if ref["document_id"] not in ref_doc_ids:
            ref_doc_ids.append(ref["document_id"])

    doc_hits = [d for d in seen_docs if d in ref_doc_ids]
    first_doc_rank = next((idx for idx, d in enumerate(seen_docs, start=1) if d in ref_doc_ids), None)
    doc_recall = len(doc_hits) / len(ref_doc_ids) if ref_doc_ids else 0.0
    doc_mrr = (1.0 / first_doc_rank) if first_doc_rank is not None else 0.0

    return {
        "passage_recall_at_5": round(passage_recall, 4),
        "passage_mrr_at_5": round(passage_mrr, 4),
        "first_passage_hit_rank": first_passage_hit_rank,
        "matched_ref_count": len(matched_ref_indices),
        "total_ref_count": n_refs,
        "doc_recall_at_5": round(doc_recall, 4),
        "doc_mrr_at_5": round(doc_mrr, 4),
        "first_doc_hit_rank": first_doc_rank,
        "top_5_document_ids": seen_docs,
    }


def evaluate_task2_retrieval(hybrid: HybridRetriever | None = None) -> dict[str, Any]:
    hybrid = hybrid or HybridRetriever()
    sparse = hybrid.sparse
    dense = hybrid.dense

    queries = [json.loads(line) for line in RETRIEVAL_QUERIES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    refs_rows = [json.loads(line) for line in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in refs_rows}

    # Derive Q10 automatically from Client A's petition and keep identical across methods
    petition_info = derive_question_from_petition()
    q10_question = petition_info["generated_question"]

    per_question: list[dict[str, Any]] = []
    predictions_dump: dict[str, Any] = {}

    for q_row in queries:
        qid = q_row["query_id"]
        q_text = q10_question if q_row.get("input_type") == "petition" else q_row["question"]
        court = q_row.get("court")
        date_to = q_row.get("decision_date_to")
        doc_type = q_row.get("document_type")
        ref_passages = refs_by_qid.get(qid, [])

        s_res = sparse.search(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
        d_res = dense.search(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
        h_res = hybrid.search(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)

        s_score = score_ranked_results(s_res, ref_passages, k=EVAL_TOP_K)
        d_score = score_ranked_results(d_res, ref_passages, k=EVAL_TOP_K)
        h_score = score_ranked_results(h_res, ref_passages, k=EVAL_TOP_K)

        qa_hybrid = generate_grounded_answer(q_text, h_res[:5])

        per_question.append(
            {
                "query_id": qid,
                "input_type": q_row.get("input_type"),
                "question_used": q_text,
                "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                "sparse": s_score,
                "dense": d_score,
                "hybrid": h_score,
                "first_doc_ids": {
                    "sparse": s_res[0]["document_id"] if s_res else None,
                    "dense": d_res[0]["document_id"] if d_res else None,
                    "hybrid": h_res[0]["document_id"] if h_res else None,
                },
            }
        )

        predictions_dump[qid] = {
            "question_used": q_text,
            "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
            "sparse_top5": [
                {"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["score"], "offset_start": p["offset_start"], "offset_end": p["offset_end"]}
                for p in s_res[:5]
            ],
            "dense_top5": [
                {"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["score"], "offset_start": p["offset_start"], "offset_end": p["offset_end"]}
                for p in d_res[:5]
            ],
            "hybrid_top5": [
                {"passage_id": p["passage_id"], "document_id": p["document_id"], "score": p["score"], "offset_start": p["offset_start"], "offset_end": p["offset_end"]}
                for p in h_res[:5]
            ],
            "hybrid_answer": qa_hybrid,
        }

    def _agg(method: str) -> dict[str, float]:
        n = max(1, len(per_question))
        return {
            "mean_passage_recall_at_5": round(sum(r[method]["passage_recall_at_5"] for r in per_question) / n, 4),
            "mean_passage_mrr_at_5": round(sum(r[method]["passage_mrr_at_5"] for r in per_question) / n, 4),
            "mean_doc_recall_at_5": round(sum(r[method]["doc_recall_at_5"] for r in per_question) / n, 4),
            "mean_doc_mrr_at_5": round(sum(r[method]["doc_mrr_at_5"] for r in per_question) / n, 4),
        }

    summary = {
        "coverage": hybrid.get_coverage(),
        "petition_q10_derived": petition_info,
        "matching_rule": {
            "passage": f"Same document_id (and text_sha256) + span overlap >= {PASSAGE_OVERLAP_MIN_RATIO*100:.0f}% of reference span; each reference counted once.",
            "document": "Same document_id, deduplicated before taking top-5.",
        },
        "aggregate_metrics": {
            "sparse": _agg("sparse"),
            "dense": _agg("dense"),
            "hybrid": _agg("hybrid"),
        },
        "per_question": per_question,
    }

    (METRICS_DIR / "task2_retrieval_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task2_retrieval_predictions.json").write_text(
        json.dumps(predictions_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = evaluate_task2_retrieval()
    print("Coverage:", json.dumps(res["coverage"], indent=2))
    print("Aggregate:", json.dumps(res["aggregate_metrics"], indent=2))
    for r in res["per_question"]:
        print(
            f"  {r['query_id']}: "
            f"S(P-MRR={r['sparse']['passage_mrr_at_5']}, D-MRR={r['sparse']['doc_mrr_at_5']}) | "
            f"D(P-MRR={r['dense']['passage_mrr_at_5']}, D-MRR={r['dense']['doc_mrr_at_5']}) | "
            f"H(P-MRR={r['hybrid']['passage_mrr_at_5']}, D-MRR={r['hybrid']['doc_mrr_at_5']})"
        )
