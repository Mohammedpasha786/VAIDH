"""Task 2 Dense Retrieval (SentenceTransformer + FAISS) over all 244 corpus records / 1M words."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import faiss  # type: ignore
except Exception:
    faiss = None

from config.settings import EMBEDDING_MODEL_NAME, INDEXES_DIR
from modules.corpus_processor import CORPUS_META_PATH, build_and_save_passages, load_passages
from modules.sparse_retrieval import matches_filters

DENSE_EMB_PATH = INDEXES_DIR / "dense_embeddings.npy"
FAISS_INDEX_PATH = INDEXES_DIR / "faiss_index.bin"
DENSE_STATUS_PATH = INDEXES_DIR / "dense_status.json"


class DenseRetriever:
    """Semantic dense retriever with SentenceTransformers + FAISS and explicit CPU fallback."""

    def __init__(
        self,
        passages: Optional[list[dict[str, Any]]] = None,
        model_name: str = EMBEDDING_MODEL_NAME,
        load_cached: bool = True,
        force_unavailable: bool = False,
    ):
        if passages is None:
            passages = load_passages()
        self.passages = passages
        self.model_name = model_name
        self.meta = (
            json.loads(CORPUS_META_PATH.read_text(encoding="utf-8"))
            if CORPUS_META_PATH.exists()
            else build_and_save_passages()
        )
        self.model: Any = None
        self.degraded = False
        self.fallback_reason: Optional[str] = None
        self.force_unavailable = force_unavailable

        if force_unavailable:
            self.degraded = True
            self.fallback_reason = f"Simulated unavailability of dense embedding model '{model_name}'."
            raise RuntimeError(self.fallback_reason)

        if load_cached and DENSE_EMB_PATH.exists() and DENSE_STATUS_PATH.exists():
            status = json.loads(DENSE_STATUS_PATH.read_text(encoding="utf-8"))
            if status.get("passages_len") == len(self.passages) and status.get("model_name") == model_name:
                self.embeddings = np.load(DENSE_EMB_PATH)
                self.index = faiss.read_index(str(FAISS_INDEX_PATH)) if (faiss is not None and FAISS_INDEX_PATH.exists()) else None
                self.degraded = status.get("degraded", False)
                self.fallback_reason = status.get("fallback_reason")
                return

        self._build_and_save()

    def _load_encoder(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self.model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(self.model_name, device="cpu")
        return self.model

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.degraded:
            # Deterministic TF-IDF + SVD fallback if pretrained model cannot be loaded
            return self._encode_tfidf_fallback(texts)
        try:
            encoder = self._load_encoder()
            emb = encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return emb.astype(np.float32)
        except Exception as exc:
            self.degraded = True
            self.fallback_reason = f"SentenceTransformer unavailable ({exc}); using TF-IDF+SVD fallback."
            return self._encode_tfidf_fallback(texts)

    def _encode_tfidf_fallback(self, texts: list[str]) -> np.ndarray:
        import pickle
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        svd_path = INDEXES_DIR / "tfidf_svd_fallback.pkl"
        if svd_path.exists() and len(texts) != len(self.passages):
            with svd_path.open("rb") as f:
                vec, svd = pickle.load(f)
            mat = svd.transform(vec.transform(texts))
            return normalize(mat).astype(np.float32)

        vec = TfidfVectorizer(max_features=12000, stop_words="english")
        tfidf = vec.fit_transform([p["text"] for p in self.passages])
        svd = TruncatedSVD(n_components=min(256, tfidf.shape[1] - 1), random_state=42)
        svd.fit(tfidf)
        with svd_path.open("wb") as f:
            pickle.dump((vec, svd), f)
        mat = svd.transform(vec.transform(texts))
        return normalize(mat).astype(np.float32)

    def _build_and_save(self) -> None:
        texts = [p["text"] for p in self.passages]
        self.embeddings = self.encode_texts(texts, batch_size=64)
        dim = self.embeddings.shape[1]
        np.save(DENSE_EMB_PATH, self.embeddings)
        if faiss is not None:
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.embeddings)
            faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        else:
            self.index = None
        DENSE_STATUS_PATH.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "dim": int(dim),
                    "passages_len": len(self.passages),
                    "degraded": self.degraded,
                    "fallback_reason": self.fallback_reason,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def get_coverage(self) -> dict[str, Any]:
        unique_docs = {p["document_id"] for p in self.passages}
        return {
            "method": f"Dense ({self.model_name} + FAISS)",
            "records_indexed": len(unique_docs),
            "corpus_words": self.meta.get("corpus_words_covered", 1000000),
            "passages_indexed": len(self.passages),
            "degraded": self.degraded,
            "fallback_reason": self.fallback_reason,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
        query_embedding: Optional[np.ndarray] = None,
    ) -> list[dict[str, Any]]:
        q_emb = query_embedding if query_embedding is not None else self.encode_texts([query], batch_size=1)[0]
        q_vec = q_emb.reshape(1, -1).astype(np.float32)

        if court is None and decision_date_to is None and document_type is None:
            if self.index is not None:
                scores, indices = self.index.search(q_vec, min(top_k, len(self.passages)))
                top_pairs = [(int(idx), float(sc)) for idx, sc in zip(indices[0], scores[0]) if idx >= 0]
            else:
                sims = self.embeddings @ q_vec[0]
                k = min(top_k, len(self.passages))
                top_idx = np.argpartition(-sims, k - 1)[:k]
                top_idx = top_idx[np.argsort(-sims[top_idx])]
                top_pairs = [(int(idx), float(sims[idx])) for idx in top_idx]
            results = []
            for rank_i, (idx, sc) in enumerate(top_pairs, start=1):
                item = dict(self.passages[idx])
                item["score"] = round(float(sc), 6)
                item["retrieval_method"] = "dense"
                item["rank"] = rank_i
                results.append(item)
            return results

        # Exact filtered dot product over matching passages (fast on ~6k passages)
        valid_indices = [
            i
            for i, p in enumerate(self.passages)
            if matches_filters(p, court=court, decision_date_to=decision_date_to, document_type=document_type)
        ]
        if not valid_indices:
            return []
        sub_emb = self.embeddings[valid_indices]
        sims = (sub_emb @ q_vec[0]).tolist()
        paired = sorted(zip(valid_indices, sims), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for rank_i, (idx, sc) in enumerate(paired, start=1):
            item = dict(self.passages[idx])
            item["score"] = round(float(sc), 6)
            item["retrieval_method"] = "dense"
            item["rank"] = rank_i
            results.append(item)
        return results
