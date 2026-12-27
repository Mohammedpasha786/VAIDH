"""Task 5 Performance Monitoring, Query Embedding Cache Optimization, & Failure Simulation."""
from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any, Callable, Optional

import psutil

from config.settings import CACHE_DIR


def get_process_rss_mib() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def benchmark_operation(fn: Callable[[], Any], runs: int = 5) -> dict[str, Any]:
    """Run an operation multiple times and capture latency (ms) and peak RSS RAM (MiB)."""
    times_ms: list[float] = []
    rss_samples: list[float] = []
    last_out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(round(elapsed_ms, 2))
        rss_samples.append(get_process_rss_mib())

    return {
        "runs": runs,
        "latencies_ms": times_ms,
        "mean_ms": round(statistics.mean(times_ms), 2),
        "median_ms": round(statistics.median(times_ms), 2),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "peak_ram_mib": max(rss_samples),
        "mean_ram_mib": round(statistics.mean(rss_samples), 2),
        "last_result": last_out,
    }


def simulate_failure_case(failure_type: str = "unreadable_file") -> dict[str, Any]:
    """
    Deliberately simulate a failure (unreadable PDF or unavailable model) and return
    a predictable structured error with diagnostics without crashing the application.
    """
    if failure_type == "unreadable_file":
        from modules.ocr_engine import ExtractionError, extract_pdf_page_smart

        bad_path = CACHE_DIR / "simulated_corrupt_test.pdf"
        bad_path.write_bytes(b"%PDF-1.4\n%%CORRUPT_BINARY_GARBAGE_NOT_A_VALID_STREAM")
        try:
            extract_pdf_page_smart(bad_path, page_number_1based=1, language="en")
        except ExtractionError as exc:
            return {
                "simulated_failure": failure_type,
                "handled_gracefully": True,
                "failed_step": exc.diagnostic.get("step", "pdf_extraction"),
                "error_message": str(exc),
                "diagnostic": exc.diagnostic,
                "recovery_message": "Application remained stable. Verify PDF file integrity or upload a readable copy.",
            }
        except Exception as exc:
            return {
                "simulated_failure": failure_type,
                "handled_gracefully": True,
                "failed_step": "pdf_extraction",
                "error_message": str(exc),
                "diagnostic": {"error_type": type(exc).__name__},
                "recovery_message": "Application caught unexpected extraction error safely.",
            }

    if failure_type == "unavailable_model":
        from modules.dense_retrieval import DenseRetriever

        try:
            DenseRetriever(force_unavailable=True)
        except Exception as exc:
            return {
                "simulated_failure": failure_type,
                "handled_gracefully": True,
                "failed_step": "dense_encoder_initialization",
                "error_message": str(exc),
                "diagnostic": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "reason": "simulated_unavailable"},
                "recovery_message": (
                    "Degraded mode reported clearly: Dense embedding encoder unavailable; "
                    "application can fall back to Sparse BM25 search without fabricating neural results."
                ),
            }

    return {
        "simulated_failure": failure_type,
        "handled_gracefully": True,
        "failed_step": "unknown",
        "error_message": f"Unknown simulation type: {failure_type}",
        "diagnostic": {},
        "recovery_message": "Choose 'unreadable_file' or 'unavailable_model'.",
    }
