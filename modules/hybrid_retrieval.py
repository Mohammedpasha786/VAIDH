"""Task 2 Hybrid Retrieval (Reciprocal Rank Fusion), Petition Question Generation, and Grounded QA."""
from __future__ import annotations

import re
from typing import Any, Optional

from config.settings import BASE_DIR, DEFAULT_PETITION_QUERY_FALLBACK, RRF_K
from modules.dense_retrieval import DenseRetriever
from modules.ocr_engine import extract_pdf_page_smart
from modules.sparse_retrieval import SparseRetriever


class HybridRetriever:
    """Combines full-corpus Sparse (BM25) and Dense (FAISS) via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        sparse: Optional[SparseRetriever] = None,
        dense: Optional[DenseRetriever] = None,
        rrf_k: int = RRF_K,
    ):
        self.sparse = sparse or SparseRetriever()
        self.dense = dense or DenseRetriever(passages=self.sparse.passages)
        self.rrf_k = rrf_k

    def get_coverage(self) -> dict[str, Any]:
        s_cov = self.sparse.get_coverage()
        d_cov = self.dense.get_coverage()
        return {
            "method": f"Hybrid (RRF k={self.rrf_k}: Sparse + Dense)",
            "records_indexed": s_cov["records_indexed"],
            "corpus_words": s_cov["corpus_words"],
            "passages_indexed": s_cov["passages_indexed"],
            "sparse_coverage": s_cov,
            "dense_coverage": d_cov,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        pool_depth: int = 60,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
        query_embedding: Optional[Any] = None,
    ) -> list[dict[str, Any]]:
        fetch_k = max(pool_depth, top_k * 3)
        sparse_hits = self.sparse.search(
            query, top_k=fetch_k, court=court, decision_date_to=decision_date_to, document_type=document_type
        )
        dense_hits = self.dense.search(
            query,
            top_k=fetch_k,
            court=court,
            decision_date_to=decision_date_to,
            document_type=document_type,
            query_embedding=query_embedding,
        )

        rrf_scores: dict[str, float] = {}
        passage_by_id: dict[str, dict[str, Any]] = {}
        sparse_ranks: dict[str, int] = {}
        dense_ranks: dict[str, int] = {}
        sparse_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}

        for rank, item in enumerate(sparse_hits, start=1):
            pid = item["passage_id"]
            passage_by_id[pid] = item
            sparse_ranks[pid] = rank
            sparse_scores[pid] = item["score"]
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, item in enumerate(dense_hits, start=1):
            pid = item["passage_id"]
            if pid not in passage_by_id:
                passage_by_id[pid] = item
            dense_ranks[pid] = rank
            dense_scores[pid] = item["score"]
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (self.rrf_k + rank)

        ordered_pids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for rank_i, pid in enumerate(ordered_pids, start=1):
            item = dict(passage_by_id[pid])
            item["score"] = round(rrf_scores[pid], 6)
            item["sparse_rank"] = sparse_ranks.get(pid)
            item["dense_rank"] = dense_ranks.get(pid)
            item["sparse_score"] = sparse_scores.get(pid, 0.0)
            item["dense_score"] = dense_scores.get(pid, 0.0)
            item["retrieval_method"] = "hybrid"
            item["rank"] = rank_i
            results.append(item)
        return results


def derive_question_from_petition(petition_pdf_path: str = "data/matters/matter-a/petition.pdf") -> dict[str, Any]:
    """
    Dynamically read petition.pdf, extract its central legal issue, and formulate
    a deterministic search question without requiring user typing.
    """
    import unicodedata

    extracted = extract_pdf_page_smart(BASE_DIR / petition_pdf_path, page_number_1based=1, language="en")
    text = extracted["text"]
    norm_text = unicodedata.normalize("NFKC", text)

    # Look for key legal issue indicators in the extracted text
    has_no_dues = bool(re.search(r"no[-\s]?dues\s+certificate", norm_text, re.IGNORECASE))
    has_arbitration = bool(re.search(r"\barbitration\b", norm_text, re.IGNORECASE))
    has_further_claims = bool(re.search(r"further\s+payment\s+claims|remains\s+unpaid|disputes", norm_text, re.IGNORECASE))

    if has_no_dues and (has_arbitration or has_further_claims):
        question = (
            "Does a disputed no-dues certificate or full-and-final settlement discharge "
            "prevent a contractor from raising further unpaid payment claims or seeking arbitration?"
        )
    else:
        # Fallback extraction of sentence containing 'requests research on'
        m = re.search(r"requests\s+research\s+on\s+([^.\n]+)", norm_text, re.IGNORECASE)
        if m:
            issue = re.sub(r"\s+", " ", m.group(1)).strip()
            question = f"What does the supplied legal corpus say on {issue}?"
        else:
            question = DEFAULT_PETITION_QUERY_FALLBACK

    return {
        "source_file": petition_pdf_path,
        "extracted_issue_context": text,
        "generated_question": question,
    }


_OPPOSING_CUES = [
    "binding",
    "valid",
    "estopped",
    "free choice",
    "voluntary",
    "no threat",
    "no coercion",
    "cannot be any subsequent claim",
    "not entitled",
    "barred",
    "time-barred",
    "refuse",
    "discharge",
    "unless",
    "however",
    "exception",
]

_SUPPORTING_CUES = [
    "not an absolute bar",
    "not barred",
    "cannot reject",
    "entitled",
    "genuine",
    "coercion",
    "duress",
    "reasonable compensation",
    "penalty",
    "impracticable",
    "impossible",
]


def generate_grounded_answer(
    question: str,
    passages: list[dict[str, Any]],
    min_lexical_overlap: int = 2,
) -> dict[str, Any]:
    """
    Produce a 3-5 sentence evidence-grounded answer strictly from retrieved passages,
    highlighting both supporting and opposing/limiting evidence, or explicitly stating
    'Insufficient evidence in the supplied legal corpus.' when support is absent.
    """
    if not passages:
        return {
            "sufficient_evidence": False,
            "answer": "Insufficient evidence in the supplied legal corpus.",
            "citations": [],
            "supporting_sentences": [],
            "opposing_or_limiting_sentences": [],
        }

    q_words = {
        w
        for w in re.findall(r"[a-z0-9]+", question.lower())
        if len(w) > 3 and w not in {"what", "when", "where", "which", "does", "from", "with", "that", "this", "have", "they", "their", "about"}
    }

    scored_sentences: list[dict[str, Any]] = []
    for p_idx, p in enumerate(passages[:5], start=1):
        # Split passage into sentences cleanly
        sents = re.split(r"(?<=[.!?])\s+", p["text"].replace("\n", " "))
        for s in sents:
            s_clean = s.strip()
            if len(s_clean) < 30 or len(s_clean) > 450:
                continue
            s_lower = s_clean.lower()
            s_words = set(re.findall(r"[a-z0-9]+", s_lower))
            overlap = len(q_words & s_words)
            if overlap == 0:
                continue
            has_opp = any(cue in s_lower for cue in _OPPOSING_CUES)
            has_sup = any(cue in s_lower for cue in _SUPPORTING_CUES)
            stance = "opposing_or_limiting" if (has_opp and not has_sup) else "supporting"
            scored_sentences.append(
                {
                    "sentence": s_clean,
                    "overlap": overlap,
                    "stance": stance,
                    "citation_idx": p_idx,
                    "document_id": p["document_id"],
                    "passage_id": p["passage_id"],
                    "title": p.get("title"),
                    "offset_start": p["offset_start"],
                    "offset_end": p["offset_end"],
                    "statutory_pdf_page": p.get("statutory_pdf_page"),
                    "statutory_pdf_path": p.get("statutory_pdf_path"),
                    "passage_rank": p_idx,
                }
            )

    if not scored_sentences or max(s["overlap"] for s in scored_sentences) < min_lexical_overlap:
        return {
            "sufficient_evidence": False,
            "answer": "Insufficient evidence in the supplied legal corpus.",
            "citations": [],
            "supporting_sentences": [],
            "opposing_or_limiting_sentences": [],
        }

    scored_sentences.sort(key=lambda x: (x["overlap"], -x["passage_rank"]), reverse=True)

    # Pick up to 3 supporting and up to 2 opposing/limiting sentences from distinct passages if possible
    supporting = []
    opposing = []
    seen_texts = set()

    for item in scored_sentences:
        norm = item["sentence"][:80]
        if norm in seen_texts:
            continue
        if item["stance"] == "opposing_or_limiting" and len(opposing) < 2:
            opposing.append(item)
            seen_texts.add(norm)
        elif item["stance"] == "supporting" and len(supporting) < 3:
            supporting.append(item)
            seen_texts.add(norm)
        if len(supporting) >= 3 and len(opposing) >= 2:
            break

    # Ensure 3-5 sentences total when available
    combined = supporting + opposing
    if len(combined) < 3:
        for item in scored_sentences:
            norm = item["sentence"][:80]
            if norm not in seen_texts:
                combined.append(item)
                seen_texts.add(norm)
            if len(combined) >= 4:
                break
    combined = combined[:5]

    answer_lines = []
    for item in combined:
        tag = f"[{item['document_id']} | {item['passage_id']}]"
        prefix = "Limiting/opposing consideration: " if item["stance"] == "opposing_or_limiting" else ""
        answer_lines.append(f"{prefix}{item['sentence']} {tag}")

    answer_text = " ".join(answer_lines)
    return {
        "sufficient_evidence": True,
        "answer": answer_text,
        "citations": combined,
        "supporting_sentences": supporting,
        "opposing_or_limiting_sentences": opposing,
        "disclaimer": "Research summary grounded strictly in supplied corpus passages; not legal advice.",
    }
