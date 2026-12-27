"""Task 2 Sparse Retrieval (BM25Okapi) over all 244 corpus records / 1M words."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from config.settings import INDEXES_DIR
from modules.corpus_processor import CORPUS_META_PATH, build_and_save_passages, load_passages


BM25_INDEX_PATH = INDEXES_DIR / "bm25_index.pkl"


def tokenize_legal(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


def matches_filters(
    passage: dict[str, Any],
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
) -> bool:
    if court is not None:
        if (passage.get("court") or "").strip().lower() != court.strip().lower():
            return False
    if document_type is not None:
        if (passage.get("document_type") or "").strip().lower() != document_type.strip().lower():
            return False
    if decision_date_to is not None:
        d = passage.get("decision_date")
        if not d or d > decision_date_to:
            return False
    return True


class SparseRetriever:
    """BM25 lexical retriever indexing every passage across all 244 legal records."""

    def __init__(self, passages: Optional[list[dict[str, Any]]] = None, load_cached: bool = True):
        if passages is None:
            passages = load_passages()
        self.passages = passages
        self.meta = (
            json.loads(CORPUS_META_PATH.read_text(encoding="utf-8"))
            if CORPUS_META_PATH.exists()
            else build_and_save_passages()
        )
        if load_cached and BM25_INDEX_PATH.exists():
            with BM25_INDEX_PATH.open("rb") as f:
                data = pickle.load(f)
            if len(data.get("passages_len", -1)) if isinstance(data.get("passages_len"), list) else data.get("passages_len") == len(self.passages):
                self.bm25 = data["bm25"]
                return
        self._build_and_save()

    def _build_and_save(self) -> None:
        tokenized = [tokenize_legal(p["text"]) for p in self.passages]
        self.bm25 = BM25Okapi(tokenized)
        with BM25_INDEX_PATH.open("wb") as f:
            pickle.dump({"bm25": self.bm25, "passages_len": len(self.passages)}, f)

    def get_coverage(self) -> dict[str, Any]:
        unique_docs = {p["document_id"] for p in self.passages}
        return {
            "method": "Sparse (BM25Okapi)",
            "records_indexed": len(unique_docs),
            "corpus_words": self.meta.get("corpus_words_covered", 1000000),
            "passages_indexed": len(self.passages),
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        tokens = tokenize_legal(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        scored_indices = sorted(range(len(self.passages)), key=lambda i: float(scores[i]), reverse=True)

        results: list[dict[str, Any]] = []
        for idx in scored_indices:
            p = self.passages[idx]
            if not matches_filters(p, court=court, decision_date_to=decision_date_to, document_type=document_type):
                continue
            sc = float(scores[idx])
            if sc <= 0.0 and len(results) >= top_k:
                break
            item = dict(p)
            item["score"] = round(sc, 6)
            item["retrieval_method"] = "sparse"
            item["rank"] = len(results) + 1
            results.append(item)
            if len(results) >= top_k:
                break
        return results
