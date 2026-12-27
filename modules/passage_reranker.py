"""Task 3 Trainable Passage Reranker (PyTorch MLP/Ranking Scorer over query-passage features)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from config.settings import EMBEDDING_MODEL_NAME, MODELS_DIR


def lexical_overlap_features(query: str, passage: str) -> tuple[float, float]:
    """Compute (jaccard_similarity, query_term_coverage) between query and passage."""
    q_toks = set(re.findall(r"[a-z0-9]+", query.lower()))
    p_toks = set(re.findall(r"[a-z0-9]+", passage.lower()))
    if not q_toks or not p_toks:
        return 0.0, 0.0
    inter = len(q_toks & p_toks)
    union = len(q_toks | p_toks)
    return inter / max(1, union), inter / max(1, len(q_toks))


class RerankerScorerNet(nn.Module):
    """
    Lightweight CPU-compatible passage relevance scorer.
    Input: [u, v, |u - v|, u * v, cosine_sim, jaccard, query_coverage]
    Output: scalar relevance score (logit).
    """

    def __init__(self, emb_dim: int = 384, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        in_dim = emb_dim * 4 + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def build_pair_features(
    q_emb: np.ndarray,
    p_emb: np.ndarray,
    query_text: str,
    passage_text: str,
) -> np.ndarray:
    """Construct feature vector [u, v, |u - v|, u * v, cos, jaccard, coverage]."""
    u = q_emb.astype(np.float32)
    v = p_emb.astype(np.float32)
    cos = float(np.dot(u, v) / (max(1e-8, np.linalg.norm(u) * np.linalg.norm(v))))
    jacc, cov = lexical_overlap_features(query_text, passage_text)
    scalars = np.array([cos, jacc, cov], dtype=np.float32)
    return np.concatenate([u, v, np.abs(u - v), u * v, scalars], axis=0)


class PassageReranker:
    """Loads a frozen trained RerankerScorerNet checkpoint and scores (query, candidate_passages)."""

    def __init__(self, checkpoint_path: Path | str, encoder_model: Any = None):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Reranker checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        self.config = ckpt["config"]
        self.emb_dim = int(ckpt["emb_dim"])
        self.model = RerankerScorerNet(
            emb_dim=self.emb_dim,
            hidden_dim=int(self.config.get("hidden_dim", 128)),
            dropout=float(self.config.get("dropout", 0.2)),
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self._encoder = encoder_model

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            mname = self.config.get("embedding_model", EMBEDDING_MODEL_NAME)
            try:
                self._encoder = SentenceTransformer(mname, device="cpu", local_files_only=True)
            except Exception:
                self._encoder = SentenceTransformer(mname, device="cpu")
        return self._encoder

    def score_and_rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        query_embedding: Optional[np.ndarray] = None,
        passage_embeddings: Optional[np.ndarray] = None,
        top_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Score every candidate passage against `query` and sort highest predicted score first."""
        if not candidates:
            return []

        if query_embedding is None or passage_embeddings is None:
            enc = self._get_encoder()
            if query_embedding is None:
                query_embedding = enc.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
            if passage_embeddings is None:
                passage_embeddings = enc.encode(
                    [c["text"] for c in candidates], normalize_embeddings=True, convert_to_numpy=True
                )

        feats = np.stack(
            [
                build_pair_features(query_embedding, passage_embeddings[i], query, cand["text"])
                for i, cand in enumerate(candidates)
            ],
            axis=0,
        )
        with torch.no_grad():
            scores = self.model(torch.from_numpy(feats)).numpy().tolist()

        reranked = []
        for cand, sc in zip(candidates, scores):
            item = dict(cand)
            item["hybrid_score"] = cand.get("score")
            item["hybrid_rank"] = cand.get("rank")
            item["reranker_score"] = round(float(sc), 6)
            item["score"] = round(float(sc), 6)
            reranked.append(item)

        reranked.sort(key=lambda x: x["reranker_score"], reverse=True)
        for idx, item in enumerate(reranked, start=1):
            item["rank"] = idx
        if top_k is not None:
            return reranked[:top_k]
        return reranked
