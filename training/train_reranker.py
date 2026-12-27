"""Task 3 Train & Ablate Two Passage Reranker Configurations on CPU."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    DATASETS_DIR,
    EMBEDDING_MODEL_NAME,
    LOGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
)
from modules.passage_reranker import RerankerScorerNet, build_pair_features
from training.create_relevance_pairs import RELEVANCE_PAIRS_PATH, build_relevance_dataset


RERANKER_A_CKPT = MODELS_DIR / "reranker_config_a.pt"
RERANKER_B_CKPT = MODELS_DIR / "reranker_config_b.pt"


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_pairs() -> list[dict[str, Any]]:
    if not RELEVANCE_PAIRS_PATH.exists():
        build_relevance_dataset()
    return [json.loads(l) for l in RELEVANCE_PAIRS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _encode_pairs(rows: list[dict[str, Any]], encoder) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_texts = list({r["question"] for r in rows} | {r["exact_passage"] for r in rows})
    embs = encoder.encode(unique_texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    t2e = {t: e for t, e in zip(unique_texts, embs)}
    feats = np.stack(
        [build_pair_features(t2e[r["question"]], t2e[r["exact_passage"]], r["question"], r["exact_passage"]) for r in rows],
        axis=0,
    )
    labels = np.array([float(r["label"]) for r in rows], dtype=np.float32)
    is_hn = np.array([1.0 if r.get("is_hard_negative") else 0.0 for r in rows], dtype=np.float32)
    return feats, labels, is_hn


def _compute_val_mrr5(rows: list[dict[str, Any]], scores: list[float]) -> float:
    by_q: dict[str, list[tuple[float, int]]] = {}
    for r, sc in zip(rows, scores):
        by_q.setdefault(r["question_id"], []).append((sc, int(r["label"])))
    mrrs = []
    for qid, items in by_q.items():
        items.sort(key=lambda x: x[0], reverse=True)
        top5 = items[:5]
        rr = 0.0
        for rank, (_, lbl) in enumerate(top5, start=1):
            if lbl == 1:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
    return round(sum(mrrs) / max(1, len(mrrs)), 4)


def _train_one_config(
    train_rows: list[dict[str, Any]],
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    train_hn: np.ndarray,
    config: dict[str, Any],
    emb_dim: int = 384,
) -> tuple[RerankerScorerNet, list[dict[str, Any]]]:
    """
    Train RerankerScorerNet with either:
    - Config A (baseline): standard binary cross-entropy loss (BCEWithLogitsLoss)
    - Config B (ablation): pairwise MarginRankingLoss + hard-negative weighted BCE
      (single deliberate training-objective change; architecture, data, lr, epochs fixed).
    """
    _set_seed(config.get("seed", 42))
    model = RerankerScorerNet(
        emb_dim=emb_dim,
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    X = torch.from_numpy(train_feats)
    y = torch.from_numpy(train_labels)
    hn = torch.from_numpy(train_hn)

    # Precompute within-question (pos, neg) index pairs for Config B pairwise objective
    q_to_pos: dict[str, list[int]] = {}
    q_to_neg: dict[str, list[int]] = {}
    for i, r in enumerate(train_rows):
        if r["label"] == 1:
            q_to_pos.setdefault(r["question_id"], []).append(i)
        else:
            q_to_neg.setdefault(r["question_id"], []).append(i)
    pairwise_idx = []
    for qid in q_to_pos:
        for pi in q_to_pos[qid]:
            for ni in q_to_neg.get(qid, []):
                pairwise_idx.append((pi, ni))

    logs = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        opt.zero_grad()
        logits = model(X)

        if config["objective"] == "bce_baseline":
            loss = bce(logits, y).mean()
        elif config["objective"] == "pairwise_margin_plus_hn_bce":
            weights = 1.0 + 0.5 * hn  # emphasize misleading hard negatives
            bce_loss = (bce(logits, y) * weights).mean()
            if pairwise_idx:
                pos_i = torch.tensor([p for p, _ in pairwise_idx], dtype=torch.long)
                neg_i = torch.tensor([n for _, n in pairwise_idx], dtype=torch.long)
                margin_loss = torch.relu(config["margin"] - (logits[pos_i] - logits[neg_i])).mean()
            else:
                margin_loss = torch.tensor(0.0)
            loss = 0.5 * bce_loss + 0.5 * margin_loss
        else:
            raise ValueError(f"Unknown objective: {config['objective']}")

        loss.backward()
        opt.step()
        if epoch in {1, 10, 20, 30, 40, config["epochs"]}:
            logs.append({"epoch": epoch, "train_loss": round(float(loss.item()), 5)})

    model.eval()
    return model, logs


def run_reranker_training_and_ablation() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    try:
        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True)
    except Exception:
        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")

    rows = _load_pairs()
    train_rows = [r for r in rows if r["split_role"] == "train"]
    val_rows = [r for r in rows if r["split_role"] == "val"]

    X_tr, y_tr, hn_tr = _encode_pairs(train_rows, encoder)
    X_val, y_val, hn_val = _encode_pairs(val_rows, encoder)
    emb_dim = int(encoder.get_sentence_embedding_dimension())

    base_hparams = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "hidden_dim": 128,
        "dropout": 0.2,
        "lr": 3e-3,
        "weight_decay": 1e-3,
        "epochs": 45,
        "seed": 42,
    }

    cfg_a = {**base_hparams, "name": "Config A (Baseline BCE)", "objective": "bce_baseline"}
    cfg_b = {**base_hparams, "name": "Config B (Pairwise Margin + Hard-Negative Weighting)", "objective": "pairwise_margin_plus_hn_bce", "margin": 1.0}

    # 1. Ablation validation comparison on held-out case families
    model_a_val, log_a_val = _train_one_config(train_rows, X_tr, y_tr, hn_tr, cfg_a, emb_dim=emb_dim)
    model_b_val, log_b_val = _train_one_config(train_rows, X_tr, y_tr, hn_tr, cfg_b, emb_dim=emb_dim)

    with torch.no_grad():
        val_scores_a = model_a_val(torch.from_numpy(X_val)).numpy().tolist()
        val_scores_b = model_b_val(torch.from_numpy(X_val)).numpy().tolist()

    val_mrr_a = _compute_val_mrr5(val_rows, val_scores_a)
    val_mrr_b = _compute_val_mrr5(val_rows, val_scores_b)

    preferred = "config_b" if val_mrr_b >= val_mrr_a else "config_a"

    # 2. Retrain BOTH configurations on all permitted training pairs (train + val, still strictly excluding public_eval!)
    all_permitted_rows = train_rows + val_rows
    X_all = np.concatenate([X_tr, X_val], axis=0)
    y_all = np.concatenate([y_tr, y_val], axis=0)
    hn_all = np.concatenate([hn_tr, hn_val], axis=0)

    final_a, log_a_final = _train_one_config(all_permitted_rows, X_all, y_all, hn_all, cfg_a, emb_dim=emb_dim)
    final_b, log_b_final = _train_one_config(all_permitted_rows, X_all, y_all, hn_all, cfg_b, emb_dim=emb_dim)

    torch.save(
        {"emb_dim": emb_dim, "config": cfg_a, "model_state_dict": final_a.state_dict()},
        RERANKER_A_CKPT,
    )
    torch.save(
        {"emb_dim": emb_dim, "config": cfg_b, "model_state_dict": final_b.state_dict()},
        RERANKER_B_CKPT,
    )

    training_report = {
        "dataset_summary": {
            "total_checked_pairs": len(rows),
            "train_split_pairs": len(train_rows),
            "val_split_pairs": len(val_rows),
            "val_questions": len({r["question_id"] for r in val_rows}),
            "val_families": sorted(list({r["origin_case_family_id"] for r in val_rows})),
        },
        "ablation_single_variable": "Training objective: Config A uses standard pointwise BCEWithLogitsLoss; Config B adds pairwise MarginRankingLoss (margin=1.0) and 1.5x hard-negative BCE weight. Architecture, features, embeddings, LR, and epochs remain identical.",
        "validation_results": {
            "config_a_val_mrr_at_5": val_mrr_a,
            "config_b_val_mrr_at_5": val_mrr_b,
            "preferred_configuration_selected_on_val": preferred,
        },
        "configurations": {"config_a": cfg_a, "config_b": cfg_b},
        "logs": {
            "validation_run_a": log_a_val,
            "validation_run_b": log_b_val,
            "final_retrain_a": log_a_final,
            "final_retrain_b": log_b_final,
        },
        "checkpoints": {
            "config_a": str(RERANKER_A_CKPT),
            "config_b": str(RERANKER_B_CKPT),
        },
    }
    (LOGS_DIR / "task3_reranker_training_log.json").write_text(
        json.dumps(training_report, indent=2), encoding="utf-8"
    )
    return training_report


if __name__ == "__main__":
    rep = run_reranker_training_and_ablation()
    print(json.dumps(rep["validation_results"], indent=2))
    print("Final logs A:", rep["logs"]["final_retrain_a"])
    print("Final logs B:", rep["logs"]["final_retrain_b"])
