"""Task 2 Part 2 GraphRAG Evaluation: Graph Disabled vs Graph Enabled on 3 cases (including Q09)."""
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
    PREDICTIONS_DIR,
    RETRIEVAL_QUERIES_PATH,
    RETRIEVAL_REFS_PATH,
)
from evaluation.evaluate_retrieval import score_ranked_results
from modules.hybrid_retrieval import HybridRetriever, generate_grounded_answer
from modules.knowledge_graph import GRAPH_RECORD_IDS, LegalGraphRAG


GRAPH_TEST_QIDS = ["Q01", "Q04", "Q09"]


def evaluate_task2_graph(hybrid: HybridRetriever | None = None) -> dict[str, Any]:
    hybrid = hybrid or HybridRetriever()
    graph_rag = LegalGraphRAG(passages=hybrid.sparse.passages)

    queries = {
        r["query_id"]: r
        for r in [json.loads(l) for l in RETRIEVAL_QUERIES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    refs = {
        r["query_id"]: r["relevant_passages"]
        for r in [json.loads(l) for l in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }

    per_case: list[dict[str, Any]] = []
    for qid in GRAPH_TEST_QIDS:
        q_row = queries[qid]
        q_text = q_row["question"]
        court = q_row.get("court")
        date_to = q_row.get("decision_date_to")
        doc_type = q_row.get("document_type")
        ref_passages = refs[qid]

        # Fixed Hybrid retrieval baseline (Graph OFF)
        base_res = hybrid.search(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
        off_score = score_ranked_results(base_res, ref_passages, k=EVAL_TOP_K)
        off_answer = generate_grounded_answer(q_text, base_res[:5])

        # GraphRAG enabled (Graph ON)
        gr_out = graph_rag.retrieve_via_graph(
            query=q_text,
            seed_results=base_res,
            court=court,
            decision_date_to=date_to,
            document_type=doc_type,
        )
        on_res = gr_out["fused_results"]
        on_score = score_ranked_results(on_res, ref_passages, k=EVAL_TOP_K)
        on_answer = generate_grounded_answer(q_text, on_res[:5])

        per_case.append(
            {
                "query_id": qid,
                "question": q_text,
                "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                "graph_disabled": off_score,
                "graph_enabled": on_score,
                "examined_paths": gr_out["examined_paths"],
                "graph_added_passages": [
                    {
                        "passage_id": p["passage_id"],
                        "document_id": p["document_id"],
                        "graph_path": p.get("graph_path"),
                        "offset_start": p["offset_start"],
                        "offset_end": p["offset_end"],
                    }
                    for p in gr_out["graph_added_passages"]
                ],
                "answer_graph_disabled": off_answer,
                "answer_graph_enabled": on_answer,
            }
        )

    n = len(per_case)
    agg_off = {
        "mean_passage_recall_at_5": round(sum(c["graph_disabled"]["passage_recall_at_5"] for c in per_case) / n, 4),
        "mean_passage_mrr_at_5": round(sum(c["graph_disabled"]["passage_mrr_at_5"] for c in per_case) / n, 4),
        "mean_doc_recall_at_5": round(sum(c["graph_disabled"]["doc_recall_at_5"] for c in per_case) / n, 4),
        "mean_doc_mrr_at_5": round(sum(c["graph_disabled"]["doc_mrr_at_5"] for c in per_case) / n, 4),
    }
    agg_on = {
        "mean_passage_recall_at_5": round(sum(c["graph_enabled"]["passage_recall_at_5"] for c in per_case) / n, 4),
        "mean_passage_mrr_at_5": round(sum(c["graph_enabled"]["passage_mrr_at_5"] for c in per_case) / n, 4),
        "mean_doc_recall_at_5": round(sum(c["graph_enabled"]["doc_recall_at_5"] for c in per_case) / n, 4),
        "mean_doc_mrr_at_5": round(sum(c["graph_enabled"]["doc_mrr_at_5"] for c in per_case) / n, 4),
    }

    summary = {
        "graph_records": GRAPH_RECORD_IDS,
        "graph_node_count": graph_rag.graph.number_of_nodes(),
        "graph_edge_count": graph_rag.graph.number_of_edges(),
        "questions_tested": GRAPH_TEST_QIDS,
        "fixed_retrieval_method": "Hybrid (RRF)",
        "aggregate_graph_disabled": agg_off,
        "aggregate_graph_enabled": agg_on,
        "per_case": per_case,
        "notes": [
            "All graph nodes come strictly from the 12 public legal corpus records; private client files are excluded.",
            "Filters (court, decision_date_to, document_type) are enforced on graph-expanded passages so Q01's 2005-12-31 cutoff filters out post-2005 cases and Q09's statutory_extract filter retains Section 74 even though its court/date metadata are null.",
        ],
    }

    (METRICS_DIR / "task2_graph_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PREDICTIONS_DIR / "task2_graph_predictions.json").write_text(
        json.dumps(per_case, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = evaluate_task2_graph()
    print("Graph OFF:", res["aggregate_graph_disabled"])
    print("Graph ON :", res["aggregate_graph_enabled"])
    for c in res["per_case"]:
        print(f"  {c['query_id']}: OFF={c['graph_disabled']['passage_mrr_at_5']} ON={c['graph_enabled']['passage_mrr_at_5']} paths={len(c['examined_paths'])}")
