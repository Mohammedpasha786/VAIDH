"""Centralized relative path and model configuration for VAIDH."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories (read-only supplied datasets)
DATA_DIR = BASE_DIR / "data"
CLEAN_CORPUS_DIR = DATA_DIR / "clean_corpus"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"
MATTERS_DIR = DATA_DIR / "matters"
MEETINGS_DIR = DATA_DIR / "meetings"
EVALUATION_DIR = DATA_DIR / "evaluation"
REFERENCES_DIR = DATA_DIR / "references"

# Key supplied data files
REQUIRED_INPUTS_PATH = DATA_DIR / "required_inputs.json"
DOCUMENT_MANIFEST_PATH = DATA_DIR / "document_manifest.json"
SCENARIO_CHECKS_PATH = DATA_DIR / "scenario_checks.json"
DATASET_STATISTICS_PATH = BASE_DIR / "dataset_statistics.json"
FILE_MANIFEST_PATH = BASE_DIR / "file_manifest.json"

CORPUS_DOCUMENTS_PATH = CLEAN_CORPUS_DIR / "documents.jsonl"
CORPUS_SPLITS_PATH = CLEAN_CORPUS_DIR / "splits.jsonl"

RETRIEVAL_QUERIES_PATH = EVALUATION_DIR / "retrieval_queries.jsonl"
RETRIEVAL_REFS_PATH = EVALUATION_DIR / "retrieval_reference_passages.jsonl"

OCR_GT_PATH = REFERENCES_DIR / "ocr_ground_truth.jsonl"
CLAIM_CHECKS_PATH = REFERENCES_DIR / "claim_checks.jsonl"
REVIEW_EXAMPLE_PATH = REFERENCES_DIR / "review_example.json"

MEETING_MANIFEST_PATH = MEETINGS_DIR / "meeting_manifest.jsonl"
MEETING_TRAIN_PATH = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH = MEETINGS_DIR / "dev.jsonl"
MEETING_PUBLIC_EVAL_PATH = MEETINGS_DIR / "public_eval.jsonl"
MEETING_LABEL_SCHEMA_PATH = MEETINGS_DIR / "label_schema.json"
CLIENT_A_MEETING_PATH = MEETINGS_DIR / "client_a_meeting.txt"

# Generated artifact directories (kept strictly separate from data/)
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
INDEXES_DIR = ARTIFACTS_DIR / "indexes"
DATASETS_DIR = ARTIFACTS_DIR / "datasets"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
LOGS_DIR = ARTIFACTS_DIR / "logs"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
CACHE_DIR = ARTIFACTS_DIR / "cache"
DB_DIR = ARTIFACTS_DIR / "db"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure artifact directories exist when imported
for _d in [
    ARTIFACTS_DIR,
    MODELS_DIR,
    INDEXES_DIR,
    DATASETS_DIR,
    PREDICTIONS_DIR,
    LOGS_DIR,
    METRICS_DIR,
    CACHE_DIR,
    DB_DIR,
    REPORTS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

# SQLite registry for document versioning & audit logs
VERSIONING_DB_PATH = DB_DIR / "vaidh_registry.sqlite"

# Model names (CPU-friendly pretrained models)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MEETING_BACKBONE_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Corpus chunking parameters
PASSAGE_TARGET_WORDS = 180
PASSAGE_OVERLAP_WORDS = 40
PASSAGE_MIN_WORDS = 35

# Retrieval & Reranking parameters
RRF_K = 60
HYBRID_CANDIDATE_POOL_SIZE = 20
EVAL_TOP_K = 5
PASSAGE_OVERLAP_MIN_RATIO = 0.25  # Minimum reference span character overlap ratio

# Fixed petition-derived search question for Q10 (kept identical across all methods)
DEFAULT_PETITION_QUERY_FALLBACK = (
    "Can a contractor claim unpaid money or seek arbitration after signing a "
    "disputed no-dues certificate or full-and-final settlement voucher?"
)

# Valid client matter scopes
CLIENT_MATTERS = {
    "matter-a": "Client A (Aster Components vs Horizon Assemblies)",
    "matter-b": "Client B (Malabar Trading vs Coastal Devices)",
}
PUBLIC_SCOPE = "public_corpus"
