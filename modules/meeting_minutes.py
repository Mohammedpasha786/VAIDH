"""Task 4 Structured Meeting Minutes Generation from Predicted Semantic Roles."""
from __future__ import annotations

import re
from typing import Any

from modules.source_linking import SourceReference


_DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)

_PARTICIPANT_NAMES = ["Nisha", "Arjun", "Meera", "Dev", "Tara", "Isha", "Neel", "Vivek", "Sara", "Omar", "Ravi", "Pia"]


def generate_meeting_minutes(
    predicted_spans: list[dict[str, Any]],
    matter_id: str = "matter-a",
) -> dict[str, Any]:
    """
    Generate structured meeting minutes strictly from predicted semantic roles and surrounding
    transcript context:
    - Preserves missing assignees & missing deadlines as 'Not stated'
    - Detects cancelled/unapproved proposals & later revisions without turning tentative
      suggestions into active actions
    - Links every item to its exact supporting transcript span (file, turn_id, offsets).
    """
    minutes: dict[str, list[dict[str, Any]]] = {
        "facts": [],
        "legal_references": [],
        "interpretations": [],
        "decisions": [],
        "document_statuses": [],
        "pending_actions": [],
        "cancelled_or_rejected_proposals": [],
        "tentative_suggestions": [],
        "risks": [],
        "open_questions": [],
        "important_dates_and_deadlines": [],
    }

    def _make_ref(sp: dict[str, Any]) -> dict[str, Any]:
        return SourceReference(
            source_kind="meeting_span",
            document_id=sp["meeting_id"],
            title=f"{sp['meeting_id']} {sp['turn_id']}",
            file_path=sp["source_file"],
            version_id="v1",
            offset_start=sp["offset_start"],
            offset_end=sp["offset_end"],
            exact_text=sp["text"],
            span_id=sp["span_id"],
            turn_id=sp["turn_id"],
            speaker=sp["speaker"],
            matter_scope=matter_id,
        ).to_dict()

    # Track turn-level text to detect explicit unassigned/no-deadline or rejection context
    turn_texts: dict[str, str] = {}
    for sp in predicted_spans:
        tid = sp["turn_id"]
        turn_texts[tid] = (turn_texts.get(tid, "") + " " + sp["text"]).strip()

    # Track if a later DECISION rejects an earlier proposal (e.g., demand letter)
    all_decision_texts = [
        sp["text"].lower()
        for sp in predicted_spans
        if sp["predicted_label"] == "DECISION"
    ]
    demand_letter_rejected = any(
        "not agreed" in dt or "not approving" in dt or "no one is authorised" in dt or "cancel" in dt
        for dt in all_decision_texts
    )

    for idx, sp in enumerate(predicted_spans):
        role = sp["predicted_label"]
        txt = sp["text"]
        t_low = txt.lower()
        turn_full = turn_texts.get(sp["turn_id"], txt).lower()
        ref = _make_ref(sp)

        base_entry = {
            "span_id": sp["span_id"],
            "turn_id": sp["turn_id"],
            "speaker": sp["speaker"],
            "text": txt,
            "predicted_role": role,
            "confidence": sp.get("confidence", 1.0),
            "source_ref": ref,
        }

        if role == "FACT":
            minutes["facts"].append(base_entry)
        elif role == "LEGAL_REFERENCE":
            minutes["legal_references"].append(base_entry)
        elif role == "LEGAL_INTERPRETATION":
            minutes["interpretations"].append(base_entry)
        elif role == "DOCUMENT_STATUS":
            minutes["document_statuses"].append(base_entry)
        elif role == "RISK":
            minutes["risks"].append(base_entry)
        elif role == "OPEN_QUESTION":
            minutes["open_questions"].append(base_entry)
        elif role == "SCHEDULED_EVENT":
            minutes["important_dates_and_deadlines"].append({**base_entry, "kind": "SCHEDULED_EVENT"})
        elif role == "DEADLINE":
            dt_m = _DATE_RE.search(txt)
            minutes["important_dates_and_deadlines"].append(
                {**base_entry, "kind": "DEADLINE", "date_extracted": dt_m.group(1) if dt_m else txt}
            )
        elif role == "DECISION":
            status = "ACTIVE_DECISION"
            if any(w in t_low for w in ["not agreed", "not approving", "no one is authorised", "cancel"]):
                status = "REJECTED_OR_CANCELLED_PROPOSAL"
            elif any(w in t_low for w in ["corrected", "revised", "retain the original"]):
                status = "REVISION_HANDLING_DECISION"
            minutes["decisions"].append({**base_entry, "decision_status": status})
        elif role == "RECOMMENDATION":
            # Do NOT turn tentative suggestions into active actions
            is_rejected = ("demand letter" in t_low and demand_letter_rejected)
            note = "Not approved / deferred by later decision" if is_rejected else "Tentative recommendation (not committed)"
            target_bucket = "cancelled_or_rejected_proposals" if is_rejected else "tentative_suggestions"
            minutes[target_bucket].append({**base_entry, "status_note": note})
        elif role == "ACTION_ITEM":
            # Determine assignee ONLY when explicitly stated; never assume chair owns it
            assignee = "Not stated"
            if "not assigned" in turn_full or "unassigned" in turn_full or "someone" in t_low:
                assignee = "Not stated"
            elif re.match(r"^(I\s+will|I'll|I\s+accept|I\s+can)", txt.strip(), re.IGNORECASE):
                assignee = sp["speaker"]
            elif re.match(r"^We\s+will\b", txt.strip(), re.IGNORECASE):
                assignee = "Team (shared; specific owner not stated)"
            else:
                for p_name in _PARTICIPANT_NAMES:
                    if re.search(rf"\b{p_name}\b", txt):
                        assignee = p_name
                        break

            # Determine deadline ONLY when explicitly stated (in same turn / adjacent DEADLINE span)
            deadline = "Not stated"
            if "no deadline" in turn_full or "not set a deadline" in turn_full or "unassigned" in turn_full:
                deadline = "Not stated"
            else:
                # Look at immediate next span in the same turn
                if idx + 1 < len(predicted_spans):
                    nxt = predicted_spans[idx + 1]
                    if nxt["turn_id"] == sp["turn_id"] and nxt["predicted_label"] == "DEADLINE":
                        dm = _DATE_RE.search(nxt["text"])
                        deadline = dm.group(1) if dm else nxt["text"]
                if deadline == "Not stated":
                    dm = _DATE_RE.search(txt)
                    if dm:
                        deadline = dm.group(1)

            minutes["pending_actions"].append(
                {
                    **base_entry,
                    "assignee": assignee,
                    "deadline": deadline,
                }
            )

    return {
        "meeting_id": predicted_spans[0]["meeting_id"] if predicted_spans else None,
        "source_file": predicted_spans[0]["source_file"] if predicted_spans else None,
        "matter_id": matter_id,
        "total_spans_processed": len(predicted_spans),
        "minutes": minutes,
    }
