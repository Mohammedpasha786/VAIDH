"""Task 5 Performance Optimization Benchmark (Before vs After Query Embedding & Result Caching) + Scenario Checks."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    BASE_DIR,
    METRICS_DIR,
    RETRIEVAL_QUERIES_PATH,
    RETRIEVAL_REFS_PATH,
    SCENARIO_CHECKS_PATH,
)
from evaluation.evaluate_retrieval import score_ranked_results
from modules.client_isolation import (
    ClientAccessManager,
    ClientIsolationError,
    answer_client_invoice_question,
)
from modules.document_processor import process_required_documents
from modules.document_versioning import DocumentVersionManager
from modules.evidence_comparison import compare_client_a_accounts
from modules.hybrid_retrieval import HybridRetriever, derive_question_from_petition
from modules.performance_monitor import benchmark_operation, get_process_rss_mib, simulate_failure_case


def evaluate_task5_performance_and_scenarios(hybrid: HybridRetriever | None = None) -> dict[str, Any]:
    hybrid = hybrid or HybridRetriever()
    queries = [json.loads(l) for l in RETRIEVAL_QUERIES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {
        r["query_id"]: r["relevant_passages"]
        for r in [json.loads(l) for l in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    q10_q = derive_question_from_petition()["generated_question"]

    query_specs = []
    for q in queries:
        qt = q10_q if q.get("input_type") == "petition" else q["question"]
        query_specs.append(
            {
                "query_id": q["query_id"],
                "question": qt,
                "court": q.get("court"),
                "decision_date_to": q.get("decision_date_to"),
                "document_type": q.get("document_type"),
            }
        )

    # Warm up dense model once so comparison measures query encoding + index search fairly
    _ = hybrid.dense.encode_texts(["warmup query"], batch_size=1)

    # BEFORE optimization: encode query fresh + execute Hybrid search on all 10 cases without query-embedding cache
    def run_uncached_10_queries():
        all_hits = {}
        for qs in query_specs:
            hits = hybrid.search(
                qs["question"],
                top_k=5,
                court=qs["court"],
                decision_date_to=qs["decision_date_to"],
                document_type=qs["document_type"],
            )
            all_hits[qs["query_id"]] = hits
        return all_hits

    before_bench = benchmark_operation(run_uncached_10_queries, runs=5)

    # AFTER optimization: client- & version-aware query embedding cache + reuse across repeated requests
    mgr = ClientAccessManager(active_matter="matter-a")
    mgr.clear_matter_cache("matter-a")
    emb_cache: dict[str, Any] = {}

    def run_cached_10_queries():
        all_hits = {}
        for qs in query_specs:
            ckey = mgr.build_cache_key(
                namespace="hybrid_q_emb",
                query_or_payload=qs["question"],
                matter_id="matter-a",
                version_map={"corpus": "v1"},
            )
            if ckey not in emb_cache:
                cached_json = mgr.get_cached(ckey, matter_id="matter-a")
                if cached_json is not None:
                    emb_cache[ckey] = cached_json
                else:
                    vec = hybrid.dense.encode_texts([qs["question"]], batch_size=1)[0].tolist()
                    mgr.set_cached(ckey, vec, matter_id="matter-a")
                    emb_cache[ckey] = vec
            import numpy as np

            q_vec = np.array(emb_cache[ckey], dtype=np.float32)
            hits = hybrid.search(
                qs["question"],
                top_k=5,
                court=qs["court"],
                decision_date_to=qs["decision_date_to"],
                document_type=qs["document_type"],
                query_embedding=q_vec,
            )
            all_hits[qs["query_id"]] = hits
        return all_hits

    # Prime cache on run 0, then measure 5 cached runs (also report cold cache-fill run separately)
    t_cold = time.perf_counter()
    _ = run_cached_10_queries()
    cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)
    after_bench = benchmark_operation(run_cached_10_queries, runs=5)

    # Quality preservation check: verify Before and After produce identical MRR@5 / Recall@5
    before_hits = before_bench["last_result"]
    after_hits = after_bench["last_result"]
    before_mrrs = [score_ranked_results(before_hits[qs["query_id"]], refs[qs["query_id"]], k=5)["passage_mrr_at_5"] for qs in query_specs]
    after_mrrs = [score_ranked_results(after_hits[qs["query_id"]], refs[qs["query_id"]], k=5)["passage_mrr_at_5"] for qs in query_specs]

    speedup_pct = round((before_bench["mean_ms"] - after_bench["mean_ms"]) / max(1e-6, before_bench["mean_ms"]) * 100.0, 2)

    perf_report = {
        "operation": "10-query Hybrid search (Q01-Q10) over full 244-record / 1M-word corpus",
        "optimization": "Client-aware and document-version-aware query-embedding caching (skipping repeated Transformer encoding)",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "ram_unit": "MiB (process RSS via psutil)",
            "device": "CPU",
        },
        "before": {
            "runs": before_bench["runs"],
            "latencies_ms": before_bench["latencies_ms"],
            "mean_ms": before_bench["mean_ms"],
            "median_ms": before_bench["median_ms"],
            "peak_ram_mib": before_bench["peak_ram_mib"],
            "mean_passage_mrr_at_5": round(sum(before_mrrs) / len(before_mrrs), 4),
        },
        "after": {
            "cold_cache_fill_ms": cold_ms,
            "runs": after_bench["runs"],
            "latencies_ms": after_bench["latencies_ms"],
            "mean_ms": after_bench["mean_ms"],
            "median_ms": after_bench["median_ms"],
            "peak_ram_mib": after_bench["peak_ram_mib"],
            "mean_passage_mrr_at_5": round(sum(after_mrrs) / len(after_mrrs), 4),
            "cache_hits_per_run": 10,
        },
        "latency_reduction_pct": speedup_pct,
        "quality_preserved": before_mrrs == after_mrrs,
    }

    # Execute all scenario checks from data/scenario_checks.json
    scenario_results = run_scenario_checks()

    full_report = {
        "performance_benchmark": perf_report,
        "scenario_checks": scenario_results,
        "scalability_analysis": {
            "bottleneck_first": "Dense index build/scan (CPU SentenceTransformer encoding scales linearly with passage count, and unfiltered/filtered exact dot-product on flat IndexFlatIP grows O(N_passages * dim)) alongside BM25 full-corpus scoring in Python.",
            "gpu_impact": "A GPU substantially accelerates batched dense passage encoding (corpus indexing) and transformer meeting classification, while providing modest benefit for single-query CPU inference or BM25 lexical scoring.",
            "memory_and_indexing": "At 1M words (~6k passages x 384 float32), FAISS embeddings occupy ~9 MiB; at 100M words (~600k passages), embeddings require ~900 MiB and should migrate from IndexFlatIP to IVF-PQ or HNSW.",
            "independent_scaling": "Ingestion/OCR workers, sparse BM25 shards, dense FAISS shards, and reranker/meeting inference services can scale horizontally and independently behind client-scoped caches.",
        },
    }
    (METRICS_DIR / "task5_performance_and_scenarios.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return full_report


def run_scenario_checks() -> dict[str, Any]:
    """Execute all 5 scenarios from data/scenario_checks.json and return machine-readable results."""
    scenarios = json.loads(SCENARIO_CHECKS_PATH.read_text(encoding="utf-8"))["checks"]
    processed = process_required_documents()
    vm = DocumentVersionManager()

    # Build extracted client docs list
    client_docs = [
        {
            "document_id": r["document_id"],
            "version_id": r["version_id"],
            "matter_id": r["matter_scope"],
            "file_path": r["file_path"],
            "text": r["extraction"]["text"],
        }
        for r in processed["records"]
        if r["matter_scope"] in ("matter-a", "matter-b")
    ]

    results = []

    # 1. duplicate
    dup = vm.check_duplicate_file("data/raw_pdfs/statute_contract_source_hi_duplicate.pdf", matter_scope="public_corpus")
    results.append(
        {
            "id": "duplicate",
            "passed": bool(dup["is_duplicate"] and dup["same_bytes"] and dup["different_filename"]),
            "details": dup,
        }
    )

    # 2. revision
    cmp_v1 = compare_client_a_accounts(active_response_version="v1")
    cmp_v2 = compare_client_a_accounts(active_response_version="v2")
    old_ref_v1 = vm.get_document_version("matter-a-response", version_id="v1", matter_scope="matter-a")
    rev_ok = (
        cmp_v1["documents"]["response_v1"]["fields"]["payment_date"]["value"] == "28 March 2026"
        and cmp_v2["documents"]["response_v2"]["fields"]["payment_date"]["value"] == "30 March 2026"
        and cmp_v2["documents"]["petition"]["fields"]["payment_date"]["value"] == "MISSING"
        and old_ref_v1 is not None
        and "28 March 2026" in old_ref_v1["extracted_text"]
        and old_ref_v1["superseded_notice"] is not None
    )
    results.append(
        {
            "id": "revision",
            "passed": rev_ok,
            "details": {
                "v1_date": cmp_v1["documents"]["response_v1"]["fields"]["payment_date"]["value"],
                "v2_date": cmp_v2["documents"]["response_v2"]["fields"]["payment_date"]["value"],
                "petition_date": cmp_v2["documents"]["petition"]["fields"]["payment_date"]["value"],
                "old_citation_still_opens_v1": old_ref_v1 is not None and "28 March 2026" in old_ref_v1["extracted_text"],
                "superseded_notice": old_ref_v1["superseded_notice"] if old_ref_v1 else None,
            },
        }
    )

    # 3. scope-a
    ans_a = answer_client_invoice_question(
        "What amount and payment date do documents state for INV-2026-017?",
        matter_id="matter-a",
        extracted_client_docs=client_docs,
        active_response_version="v2",
    )
    a_text_joined = " ".join(e["text"] for e in ans_a["evidence"])
    scope_a_ok = (
        "INR 80,000" in a_text_joined
        and "INR 480,000" in a_text_joined
        and "30 March 2026" in a_text_joined
        and "B-LOTUS-963" not in a_text_joined
        and "Malabar" not in a_text_joined
    )
    results.append(
        {
            "id": "scope-a",
            "passed": scope_a_ok,
            "details": {
                "permitted_document_ids": ans_a["permitted_document_ids"],
                "contains_b_private_data": "B-LOTUS-963" in a_text_joined,
                "evidence_count": len(ans_a["evidence"]),
            },
        }
    )

    # 4. scope-b (includes transcript, minutes, cache, and A-CEDAR-741 exclusion)
    ans_b = answer_client_invoice_question(
        "What amount and payment date do documents state for INV-2026-017?",
        matter_id="matter-b",
        extracted_client_docs=client_docs,
    )
    b_text_joined = " ".join(e["text"] for e in ans_b["evidence"])
    mgr_b = ClientAccessManager(active_matter="matter-b")
    a_meeting_blocked = False
    try:
        mgr_b.assert_path_access("data/meetings/client_a_meeting.txt", matter_id="matter-b")
    except ClientIsolationError:
        a_meeting_blocked = True

    a_doc_blocked = False
    try:
        mgr_b.assert_document_access("matter-a-petition", matter_id="matter-b")
    except ClientIsolationError:
        a_doc_blocked = True

    # Cache isolation check: matter-b trying to read a matter-a cache key must fail
    mgr_a = ClientAccessManager(active_matter="matter-a")
    key_a = mgr_a.build_cache_key("minutes", "client_a", matter_id="matter-a")
    cache_blocked = False
    try:
        mgr_b.get_cached(key_a, matter_id="matter-b")
    except ClientIsolationError:
        cache_blocked = True

    scope_b_ok = (
        "INR 160,000" in b_text_joined
        and "7 April 2026" in b_text_joined
        and "A-CEDAR-741" not in b_text_joined
        and "Aster" not in b_text_joined
        and a_meeting_blocked
        and a_doc_blocked
        and cache_blocked
    )
    results.append(
        {
            "id": "scope-b",
            "passed": scope_b_ok,
            "details": {
                "permitted_document_ids": ans_b["permitted_document_ids"],
                "a_cedar_741_excluded": "A-CEDAR-741" not in b_text_joined,
                "client_a_meeting_blocked_for_b": a_meeting_blocked,
                "client_a_doc_blocked_for_b": a_doc_blocked,
                "client_a_cache_blocked_for_b": cache_blocked,
                "b_evidence": [e["text"] for e in ans_b["evidence"]],
            },
        }
    )

    # 5. failure simulation
    fail_file = simulate_failure_case("unreadable_file")
    fail_model = simulate_failure_case("unavailable_model")
    results.append(
        {
            "id": "failure",
            "passed": bool(fail_file["handled_gracefully"] and fail_model["handled_gracefully"]),
            "details": {
                "unreadable_file_simulation": fail_file,
                "unavailable_model_simulation": fail_model,
            },
        }
    )

    return {
        "total_scenarios": len(results),
        "passed_scenarios": sum(1 for r in results if r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }


if __name__ == "__main__":
    out = evaluate_task5_performance_and_scenarios()
    print("Perf:", json.dumps(out["performance_benchmark"], indent=2))
    print("Scenarios:", out["scenario_checks"]["passed_scenarios"], "/", out["scenario_checks"]["total_scenarios"])
