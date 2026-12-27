"""Task 4 Contextual Meeting Semantic Role Classifier Training & Dev Model Selection."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.labels import MEETING_ID_TO_LABEL, MEETING_LABEL_TO_ID, MEETING_ROLES
from config.settings import (
    LOGS_DIR,
    MEETING_BACKBONE_NAME,
    MEETING_DEV_PATH,
    MEETING_TRAIN_PATH,
    MODELS_DIR,
)
from modules.meeting_classifier import (
    MeetingRoleClassifier,
    compute_macro_f1_metrics,
    load_meeting_split_examples,
)

BASELINE_MODEL_DIR = MODELS_DIR / "meeting_classifier_baseline"
FINETUNED_MODEL_DIR = MODELS_DIR / "meeting_classifier_finetuned"


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SpanDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self.texts = [ex["contextual_input"] for ex in examples]
        self.labels = [int(ex["label_id"]) for ex in examples]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def _make_collate_fn(tokenizer, max_length: int):
    def collate_fn(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate_fn


def train_meeting_classifier(
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    max_length: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """
    1. Build and save initial baseline (same architecture + newly initialized 12-label head).
    2. Fine-tune compact pretrained transformer ONLY on the 80 train meetings (3,893 spans).
    3. Tune & select best checkpoint ONLY on the 10 dev meetings (316 spans) via Macro-F1.
    4. Never touch public_eval or client_a_meeting.txt during training/tuning.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _set_seed(seed)
    train_examples = load_meeting_split_examples(MEETING_TRAIN_PATH)
    dev_examples = load_meeting_split_examples(MEETING_DEV_PATH)

    # Assert Client A and public_eval meetings are strictly absent
    assert all("client_a_meeting" not in ex["source_file"] for ex in train_examples + dev_examples)

    try:
        tokenizer = AutoTokenizer.from_pretrained(MEETING_BACKBONE_NAME, local_files_only=True)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            MEETING_BACKBONE_NAME,
            num_labels=len(MEETING_ROLES),
            id2label=MEETING_ID_TO_LABEL,
            label2id=MEETING_LABEL_TO_ID,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MEETING_BACKBONE_NAME)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            MEETING_BACKBONE_NAME,
            num_labels=len(MEETING_ROLES),
            id2label=MEETING_ID_TO_LABEL,
            label2id=MEETING_LABEL_TO_ID,
        )

    # Save exact initial baseline before any gradient update
    BASELINE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(str(BASELINE_MODEL_DIR))
    tokenizer.save_pretrained(str(BASELINE_MODEL_DIR))
    (BASELINE_MODEL_DIR / "training_meta.json").write_text(
        json.dumps(
            {
                "backbone": MEETING_BACKBONE_NAME,
                "stage": "initial_baseline_untrained_12_label_head",
                "explanation": (
                    "Uses the pretrained Transformer encoder with a randomly initialized linear "
                    "12-class classification head (weights ~ N(0, 0.02), bias = 0). No task labels "
                    "have been seen; predictions reflect random head projections over pretrained representations."
                ),
                "labels": MEETING_ROLES,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Evaluate initial baseline on dev
    baseline_wrapper = MeetingRoleClassifier(BASELINE_MODEL_DIR)
    dev_base_preds = baseline_wrapper.predict_examples(dev_examples, batch_size=64, max_length=max_length)
    dev_base_metrics = compute_macro_f1_metrics(
        [ex["label_id"] for ex in dev_examples],
        [p["predicted_label_id"] for p in dev_base_preds],
    )

    # Fine-tune on train split using class-balanced cross-entropy loss so minority roles get signal
    counts = np.bincount([ex["label_id"] for ex in train_examples], minlength=len(MEETING_ROLES)).astype(np.float32)
    class_weights = np.sqrt(counts.sum() / np.maximum(1.0, counts))
    class_weights = class_weights / class_weights.mean()
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    # Freeze embeddings and lower 4 Transformer layers for fast CPU adaptation of top 2 blocks + pooler + head
    for name, param in base_model.named_parameters():
        if not (
            name.startswith("bert.encoder.layer.4.")
            or name.startswith("bert.encoder.layer.5.")
            or name.startswith("bert.pooler.")
            or name.startswith("classifier.")
        ):
            param.requires_grad = False
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)

    # Pre-tokenize once without padding; dynamically pad length-bucketed batches per epoch
    train_encodings = tokenizer(
        [ex["contextual_input"] for ex in train_examples],
        truncation=True,
        max_length=max_length,
        padding=False,
    )["input_ids"]
    train_labels = [int(ex["label_id"]) for ex in train_examples]

    def _iter_length_bucketed_batches():
        # Sort by token length with small jitter so sequences in a batch share similar lengths (min padding)
        order = sorted(range(len(train_encodings)), key=lambda idx: len(train_encodings[idx]) + random.randint(0, 12))
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        random.shuffle(batches)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        for idxs in batches:
            max_len = max(len(train_encodings[i]) for i in idxs)
            input_ids = [train_encodings[i] + [pad_id] * (max_len - len(train_encodings[i])) for i in idxs]
            attn = [[1] * len(train_encodings[i]) + [0] * (max_len - len(train_encodings[i])) for i in idxs]
            yield {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
                "labels": torch.tensor([train_labels[i] for i in idxs], dtype=torch.long),
            }

    model = base_model
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    FINETUNED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_dev_f1 = -1.0
    best_epoch = 0
    epoch_logs: list[dict[str, Any]] = []
    n_batches = (len(train_encodings) + batch_size - 1) // batch_size

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        for step_idx, batch in enumerate(_iter_length_bucketed_batches(), start=1):
            optimizer.zero_grad()
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * batch["labels"].size(0)
            if step_idx % 10 == 0 or step_idx == n_batches:
                print(
                    f"  Epoch {epoch} step {step_idx}/{n_batches} "
                    f"({time.perf_counter() - ep_t0:.1f}s) loss={loss.item():.4f}",
                    flush=True,
                )

        avg_loss = round(total_loss / len(train_encodings), 4)

        # Evaluate on dev
        model.eval()
        dev_pred_ids: list[int] = []
        for i in range(0, len(dev_examples), 64):
            b = dev_examples[i : i + 64]
            enc = tokenizer(
                [x["contextual_input"] for x in b],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**enc).logits
                dev_pred_ids.extend(torch.argmax(logits, dim=-1).tolist())

        dev_metrics = compute_macro_f1_metrics([ex["label_id"] for ex in dev_examples], dev_pred_ids)
        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_accuracy": dev_metrics["accuracy"],
                "epoch_seconds": round(time.perf_counter() - ep_t0, 2),
            }
        )
        print(
            f"Epoch {epoch}/{epochs} ({epoch_logs[-1]['epoch_seconds']}s): "
            f"train_loss={avg_loss:.4f}, dev_macro_f1={dev_metrics['macro_f1']:.4f}, dev_acc={dev_metrics['accuracy']:.4f}",
            flush=True,
        )

        if dev_metrics["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["macro_f1"]
            best_epoch = epoch
            model.save_pretrained(str(FINETUNED_MODEL_DIR))
            tokenizer.save_pretrained(str(FINETUNED_MODEL_DIR))

    elapsed_s = round(time.perf_counter() - t0, 2)
    meta = {
        "backbone": MEETING_BACKBONE_NAME,
        "stage": "fine_tuned_contextual_classifier",
        "trainable_layers": "bert.encoder.layer.4, bert.encoder.layer.5, bert.pooler, classifier",
        "trainable_params": trainable_params,
        "train_meetings": 80,
        "train_spans": len(train_examples),
        "dev_meetings": 10,
        "dev_spans": len(dev_examples),
        "epochs_run": epochs,
        "selected_epoch_on_dev": best_epoch,
        "best_dev_macro_f1": best_dev_f1,
        "baseline_dev_macro_f1": dev_base_metrics["macro_f1"],
        "batch_size": batch_size,
        "lr": lr,
        "max_length": max_length,
        "seed": seed,
        "training_seconds": elapsed_s,
        "epoch_logs": epoch_logs,
        "labels": MEETING_ROLES,
    }
    (FINETUNED_MODEL_DIR / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (LOGS_DIR / "task4_meeting_training_log.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    out = train_meeting_classifier()
    print(json.dumps(out, indent=2))
