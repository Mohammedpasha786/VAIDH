"""Task 4 Contextual Meeting Semantic Role Classifier (12 fixed roles, transcript context loading)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from config.labels import MEETING_ID_TO_LABEL, MEETING_LABEL_TO_ID, MEETING_ROLES
from config.settings import BASE_DIR, MEETING_BACKBONE_NAME, MODELS_DIR


TURN_LINE_RE = re.compile(r"^(\[M\d+\]\s+[^:]+:\s*)(.*)$")


def load_transcript_turns(transcript_text: str) -> list[dict[str, Any]]:
    """Parse numbered speaker turns (`[M01] Speaker: ...`) with exact character offsets."""
    turns = []
    pos = 0
    for line in transcript_text.splitlines(keepends=True):
        line_len = len(line)
        stripped = line.rstrip("\r\n")
        m = TURN_LINE_RE.match(stripped)
        if m:
            turn_id_match = re.match(r"\[(M\d+)\]\s+([^:]+):", m.group(1))
            tid = turn_id_match.group(1) if turn_id_match else ""
            spk = turn_id_match.group(2).strip() if turn_id_match else ""
            turns.append(
                {
                    "turn_id": tid,
                    "speaker": spk,
                    "body": m.group(2).strip(),
                    "start": pos,
                    "end": pos + len(stripped),
                }
            )
        pos += line_len
    return turns


def build_contextual_span_input(
    transcript_text: str,
    span: dict[str, Any],
    turns_cache: Optional[list[dict[str, Any]]] = None,
) -> str:
    """
    Build identical contextual text input for both baseline and fine-tuned models.
    Loads surrounding speaker turns from the full transcript loaded via `source_file`.
    Never uses gold labels, origin, split, or reference fields.
    """
    turns = turns_cache if turns_cache is not None else load_transcript_turns(transcript_text)
    target_turn_id = span.get("turn_id", "")
    speaker = span.get("speaker", "")
    span_text = span["text"]

    # Locate current turn index
    turn_idx = next((i for i, t in enumerate(turns) if t["turn_id"] == target_turn_id), None)
    if turn_idx is None:
        s_off = span.get("offset_start", 0)
        turn_idx = next((i for i, t in enumerate(turns) if t["start"] <= s_off <= t["end"]), None)

    prev_ctx = ""
    next_ctx = ""
    curr_turn_ctx = ""
    if turn_idx is not None:
        curr_body = turns[turn_idx]["body"]
        if curr_body != span_text:
            curr_turn_ctx = curr_body[:220]
        if turn_idx > 0:
            pt = turns[turn_idx - 1]
            prev_ctx = f"{pt['speaker']}: {pt['body'][:160]}"
        if turn_idx + 1 < len(turns):
            nt = turns[turn_idx + 1]
            next_ctx = f"{nt['speaker']}: {nt['body'][:160]}"

    parts = [f"Speaker: {speaker} | Span: {span_text}"]
    if curr_turn_ctx:
        parts.append(f"Turn: {curr_turn_ctx}")
    if prev_ctx:
        parts.append(f"Prev: {prev_ctx}")
    if next_ctx:
        parts.append(f"Next: {next_ctx}")
    return " [SEP] ".join(parts)


def load_meeting_split_examples(jsonl_path: Path) -> list[dict[str, Any]]:
    """
    Load meeting rows from JSONL, read full transcript from `source_file` relative to pack root,
    verify `transcript[offset_start:offset_end] == span['text']`, and build contextual inputs.
    """
    examples: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            src_path = BASE_DIR / row["source_file"]
            transcript = src_path.read_text(encoding="utf-8")
            turns = load_transcript_turns(transcript)
            for sp in row["spans"]:
                s, e = int(sp["offset_start"]), int(sp["offset_end"])
                assert transcript[s:e] == sp["text"], f"Span mismatch in {row['meeting_id']}:{sp['span_id']}"
                ctx_text = build_contextual_span_input(transcript, sp, turns_cache=turns)
                examples.append(
                    {
                        "meeting_id": row["meeting_id"],
                        "source_file": row["source_file"],
                        "meeting_date": row.get("meeting_date"),
                        "span_id": sp["span_id"],
                        "turn_id": sp["turn_id"],
                        "speaker": sp["speaker"],
                        "offset_start": s,
                        "offset_end": e,
                        "text": sp["text"],
                        "contextual_input": ctx_text,
                        "label": sp["label"],
                        "label_id": MEETING_LABEL_TO_ID[sp["label"]],
                    }
                )
    return examples


class MeetingRoleClassifier:
    """Wrapper around a saved HuggingFace sequence classification checkpoint (baseline or fine-tuned)."""

    def __init__(self, model_dir: Path | str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Meeting classifier directory not found: {self.model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model.eval()
        meta_path = self.model_dir / "training_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def predict_examples(self, examples: list[dict[str, Any]], batch_size: int = 32, max_length: int = 192) -> list[dict[str, Any]]:
        preds: list[dict[str, Any]] = []
        for i in range(0, len(examples), batch_size):
            batch = examples[i : i + batch_size]
            texts = [ex["contextual_input"] for ex in batch]
            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
                pred_ids = torch.argmax(probs, dim=-1).tolist()
                confs = probs.max(dim=-1).values.tolist()

            for ex, pid, conf in zip(batch, pred_ids, confs):
                preds.append(
                    {
                        **ex,
                        "predicted_label_id": int(pid),
                        "predicted_label": MEETING_ID_TO_LABEL[int(pid)],
                        "confidence": round(float(conf), 4),
                    }
                )
        return preds


def compute_macro_f1_metrics(
    gold_ids: list[int],
    pred_ids: list[int],
) -> dict[str, Any]:
    """
    Compute per-class precision, recall, F1, reference span counts across all 12 classes
    in fixed order (`MEETING_ROLES`), setting undefined F1/precision/recall to 0.0,
    and averaging equally for Macro-F1.
    """
    per_class = []
    f1_sum = 0.0
    for cid, cname in enumerate(MEETING_ROLES):
        tp = sum(1 for g, p in zip(gold_ids, pred_ids) if g == cid and p == cid)
        fp = sum(1 for g, p in zip(gold_ids, pred_ids) if g != cid and p == cid)
        fn = sum(1 for g, p in zip(gold_ids, pred_ids) if g == cid and p != cid)
        support = sum(1 for g in gold_ids if g == cid)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_sum += f1
        per_class.append(
            {
                "label_id": cid,
                "label": cname,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "reference_count": support,
            }
        )

    macro_f1 = round(f1_sum / len(MEETING_ROLES), 4)
    acc = round(sum(1 for g, p in zip(gold_ids, pred_ids) if g == p) / max(1, len(gold_ids)), 4)
    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "total_spans": len(gold_ids),
        "per_class": per_class,
    }
