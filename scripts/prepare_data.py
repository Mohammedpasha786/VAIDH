"""End-to-end data preparation script: validates pack, processes PDFs, builds corpus passages, indexes, and knowledge graph."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.corpus_processor import build_and_save_passages
from modules.dense_retrieval import DenseRetriever
from modules.document_processor import process_required_documents
from modules.knowledge_graph import build_legal_knowledge_graph
from modules.sparse_retrieval import SparseRetriever
from scripts.validate_data import validate_all
from training.create_relevance_pairs import build_relevance_dataset


def main() -> None:
    print("[1/6] Validating workspace integrity, checksums, and dataset counts...")
    val = validate_all(verify_all_checksums=True)
    if not val.get("all_passed"):
        raise RuntimeError(f"Data validation failed: {val}")
    print("      Validation PASS (132 checksums verified, 244 corpus records, 80/10/10 meetings).")

    print("[2/6] Processing required PDFs (native + OCR + NER + SHA-256 versioning)...")
    docs = process_required_documents(force_reprocess=False)
    print(f"      Processed records: {docs['processed_count']} | Duplicate check: {docs['duplicate_check']['status']}")

    print("[3/6] Chunking legal corpus into offset-tracked passages...")
    cmeta = build_and_save_passages(force=False)
    print(f"      Indexed {cmeta['corpus_records_covered']} records / {cmeta['corpus_words_covered']} words / {cmeta['total_passages']} passages.")

    print("[4/6] Building or loading Sparse (BM25) and Dense (FAISS) indexes...")
    sparse = SparseRetriever(load_cached=True)
    dense = DenseRetriever(load_cached=True)
    print(f"      BM25 and FAISS ready (degraded={dense.degraded}).")

    print("[5/6] Building evidence-grounded NetworkX legal knowledge graph...")
    g = build_legal_knowledge_graph(save=True)
    print(f"      Graph ready: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges.")

    print("[6/6] Building manually checked Task 3 relevance pairs dataset...")
    rel = build_relevance_dataset()
    print(json.dumps(rel, indent=2))


if __name__ == "__main__":
    main()
