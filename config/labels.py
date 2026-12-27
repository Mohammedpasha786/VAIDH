"""Fixed label schemas for Task 1 NER, Task 4 Claim Verification, and Task 4 Meeting Roles."""

# Exact 12 meeting semantic roles from data/meetings/label_schema.json (IDs 0..11)
MEETING_ROLES = [
    "OTHER",
    "FACT",
    "LEGAL_REFERENCE",
    "LEGAL_INTERPRETATION",
    "DOCUMENT_STATUS",
    "ACTION_ITEM",
    "DECISION",
    "RECOMMENDATION",
    "OPEN_QUESTION",
    "RISK",
    "SCHEDULED_EVENT",
    "DEADLINE",
]

MEETING_LABEL_TO_ID = {label: idx for idx, label in enumerate(MEETING_ROLES)}
MEETING_ID_TO_LABEL = {idx: label for idx, label in enumerate(MEETING_ROLES)}

NER_ENTITY_TYPES = [
    "PERSON",
    "ORGANIZATION",
    "DATE",
    "MONEY",
    "LEGAL_REFERENCE",
]

CLAIM_STATUSES = [
    "supported",
    "unsupported",
    "needs_review",
]

GRAPH_RELATION_TYPES = [
    "JUDGMENT_MENTIONS_LAW",
    "CASE_CITES_CASE",
    "CASE_REFERENCES_SECTION",
    "SECTION_BELONGS_TO_ACT",
]
