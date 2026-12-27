# VAIDH – AI-Powered Legal Intelligence, Document Understanding & Evidence Analysis Platform

Exploration Lab, IIT Kanpur — Applied AI Developer Assignment (Complete Local CPU Implementation)

## 1. Project Overview
**VAIDH** is a locally executable, CPU-compatible legal intelligence and evidence analysis platform built from scratch for legal workflows across five integrated tasks:
1. **Task 1 — Document Intelligence & OCR**: Smart PDF native-text vs OCR extraction (PyMuPDF + pdfplumber + EasyOCR/RapidOCR/Tesseract fallbacks), Hindi corrupted-font quality gate, offset-grounded NER (`PERSON`, `ORGANIZATION`, `DATE`, `MONEY`, `LEGAL_REFERENCE`), SHA-256 duplicate detection, non-destructive SQLite document versioning, 244-record corpus passage chunking, and CER/NER evaluation.
2. **Task 2 — Legal Search, Q&A & Knowledge Graph**: Full-corpus Sparse (`BM25Okapi`), Dense (`all-MiniLM-L6-v2` + FAISS / exact inner-product fallback), and Hybrid (`RRF k=60`) search across all **244 records / 1,000,000 words / 7,207 passages**, petition-derived issue & query generation, 3–5 sentence evidence-grounded answers with opposing considerations and explicit `"Insufficient evidence in the supplied legal corpus."` fallback, plus a 12-record NetworkX GraphRAG pipeline evaluated with Graph OFF vs ON (`Q01`, `Q04`, `Q09`).
3. **Task 3 — Trainable Passage Reranker & Ablation**: 72 checked relevance pairs (`artifacts/datasets/relevance_pairs.jsonl`, zero public evaluation leakage) split by entire case families into 52 train / 20 val pairs; single-variable objective ablation comparing Config A (`BCEWithLogitsLoss`) vs Config B (`Pairwise MarginRankingLoss + 1.5x hard-negative BCE weight`) selected via validation MRR@5 and evaluated on shared candidate pools (`<=20`) across `Q01`–`Q10`.
4. **Task 4 — Client Comparison, Claim Verification & Contextual Meeting Classifier**: Dynamic payment extraction comparing `petition.pdf`, `response_v1.pdf`, and `response_v2.pdf` (preserving `"MISSING"`), claim verification over `claim_checks.jsonl` (`C01`–`C09`, including counterfactual `C03` vs `C04`), and baseline vs fine-tuned 12-role contextual meeting classification (`train.jsonl` 80 / `dev.jsonl` 10 / `public_eval.jsonl` 10) driving Client A structured minutes with `"Not stated"` guards and cancellation handling.
5. **Task 5 — Dependability & Client Isolation**: Strict data/meeting/cache separation between Client A (`matter-a`) and Client B (`matter-b`), default `response_v2.pdf` with preserved clickable historical `v1` links, before/after latency & RAM optimization benchmark, graceful failure simulations, and all 5 `scenario_checks.json` automated verifications.

## 2. System Architecture
```text
PDFs / Transcripts / Clean Corpus (244 recs)
   │
   ├──► modules/ocr_engine.py + entity_extractor.py + document_versioning.py (SQLite)
   ├──► modules/corpus_processor.py ──► SparseRetriever (BM25) + DenseRetriever (MiniLM+FAISS) ──► HybridRetriever (RRF)
   ├──► modules/knowledge_graph.py (NetworkX LegalGraphRAG, public records only)
   ├──► modules/passage_reranker.py (Trained MLP Scorers A & B)
   ├──► modules/evidence_comparison.py + claim_verification.py
   ├──► modules/meeting_classifier.py (12-role Transformer) + meeting_minutes.py
   └──► modules/client_isolation.py + performance_monitor.py + source_linking.py
                                      │
                                      ▼
                        app.py (11-Page Streamlit UI)
```

## 3. Folder Structure
```text
Applied_AI_Student_Pack/
├── app.py                              # 11-page Streamlit application
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Scoped pytest configuration
├── README.md                           # This guide
├── demo_script.md                      # 3–4 minute live walkthrough script
├── handwritten_answers_reference.md    # Factual draft notes for page-12 handwritten answers
├── config/
│   ├── settings.py                     # Relative paths, model names, client scopes
│   └── labels.py                       # 12 meeting roles, NER, claim, graph schemas
├── modules/                            # Core Task 1–5 engine modules
├── training/                           # Relevance pair builder, rerankers, meeting classifier
├── evaluation/                         # OCR/NER, Retrieval, GraphRAG, Claims, Task 5 scripts
├── scripts/
│   ├── validate_data.py                # Manifest SHA-256 & dataset invariant checker
│   ├── prepare_data.py                 # Validates, processes PDFs, builds indexes & graph
│   ├── train_all.py                    # Trains Task 3 rerankers & Task 4 classifier
│   ├── evaluate_all.py                 # Runs all Task 1–5 evaluations
│   ├── generate_report.py              # Builds <=2-page reports/technical_report.pdf
│   ├── package_submission.py           # Creates VAIDH_Submission.zip
│   └── run_app.py                      # Starts Streamlit
├── artifacts/
│   ├── db/                             # vaidh_registry.sqlite
│   ├── models/                         # reranker_config_{a,b}.pt, meeting_classifier_{baseline,finetuned}/
│   ├── indexes/                        # bm25_index.pkl, dense_embeddings.npy, faiss_index.bin
│   ├── datasets/                       # processed_documents.json, corpus_passages.jsonl, relevance_pairs.jsonl, graph JSON
│   ├── predictions/                    # Per-question & span predictions + client_a_minutes.json
│   ├── logs/                           # Training logs (task3, task4)
│   └── metrics/                        # Evaluation JSON reports (task1..task5, validation)
├── reports/
│   └── technical_report.pdf            # 1-page concise technical report
└── tests/
    └── test_vaidh_end_to_end.py        # 12 end-to-end automated tests
```

## 4. Software Requirements
- Python **3.11+** (tested cleanly on Python **3.14.5**, Windows 11, CPU-only)
- PyTorch (CPU build), Hugging Face `transformers`, `sentence-transformers`, `scikit-learn`, `rank-bm25`, `faiss-cpu` (with transparent NumPy exact dot-product fallback), `networkx`, `pymupdf`, `pdfplumber`, `easyocr`, `rapidocr-onnxruntime` (fallback), `pandas`, `numpy`, `plotly`, `streamlit`, `psutil`, `reportlab`, `pytest`.

## 5. Installation
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 6. Dataset Placement
Place the extracted Exploration Lab `data/` directory at the project root alongside `app.py`:
- `data/clean_corpus/documents.jsonl` and `splits.jsonl`
- `data/raw_pdfs/` (public English/Hindi statutes, Hindi duplicate, synthetic OCR PDFs)
- `data/matters/matter-a/` and `data/matters/matter-b/`
- `data/meetings/` (`train.jsonl`, `dev.jsonl`, `public_eval.jsonl`, transcripts, `client_a_meeting.txt`)
- `data/evaluation/`, `data/references/`, `data/required_inputs.json`, `data/scenario_checks.json`, `dataset_statistics.json`, `file_manifest.json`

Verify data integrity before running pipelines:
```bash
python scripts/validate_data.py
```

## 7. Data Preparation
Process specified PDF pages (`required_inputs.json`), chunk the 244-record corpus (`7,207` passages), build indexes and the GraphRAG graph, and generate the 72 checked Task 3 pairs:
```bash
python scripts/prepare_data.py
```

## 8. Corpus Indexing
`modules/corpus_processor.py` chunks `data/clean_corpus/documents.jsonl` (~1,150-char paragraph-aligned overlapping chunks, preserving exact `offset_start`/`offset_end`, `document_id`, `passage_id`, and `statutory_pdf_page`). `prepare_data.py` builds `artifacts/indexes/bm25_index.pkl`, `dense_embeddings.npy`, and `faiss_index.bin` covering **244 records / 1,000,000 words / 7,207 passages**.

## 9. Reranker Training
```bash
python training/create_relevance_pairs.py
python training/train_reranker.py
```
Outputs `artifacts/datasets/relevance_pairs.jsonl` (72 pairs), `artifacts/models/reranker_config_a.pt`, `artifacts/models/reranker_config_b.pt`, and `artifacts/logs/task3_reranker_training_log.json`.

## 10. Reranker Ablation Reproduction
Single-variable ablation (fixed `all-MiniLM-L6-v2` pair features + 128-dim MLP, seed `42`, `lr=0.003`, `45` epochs):
- **Configuration A**: Standard `BCEWithLogitsLoss`.
- **Configuration B**: Adds pairwise `MarginRankingLoss(margin=1.0)` + `1.5x` hard-negative BCE weight.
Reproduce ablation & frozen evaluation on shared `<=20` Hybrid candidate pools:
```bash
python training/train_reranker.py
python training/evaluate_reranker.py
```

## 11. Meeting Classifier Training
Trains `sentence-transformers/all-MiniLM-L6-v2` (22.7M params total; top 2 encoder blocks + pooler + 12-label head updated with length-bucketed CPU batches and class-balanced cross-entropy) strictly on `train.jsonl` (80 meetings, 3,893 spans), selecting the best epoch on `dev.jsonl` (10 meetings, 316 spans), while saving an untuned baseline checkpoint with the exact same architecture/context rule:
```bash
python training/train_meeting_classifier.py
python training/evaluate_meeting_classifier.py
```
(Or train both Task 3 + Task 4 models in sequence via `python scripts/train_all.py`.)

## 12. Evaluation Commands
Run all Task 1–5 evaluations and regenerate the technical report:
```bash
python scripts/evaluate_all.py
python scripts/generate_report.py
```
Individual evaluations:
- `python evaluation/evaluate_ocr.py` (Task 1 OCR CER & NER F1)
- `python evaluation/evaluate_retrieval.py` (Task 2 Sparse/Dense/Hybrid Q01–Q10)
- `python evaluation/evaluate_graph.py` (Task 2 Graph OFF vs ON on Q01, Q04, Q09)
- `python training/evaluate_reranker.py` (Task 3 Reranker A vs B vs Hybrid)
- `python evaluation/evaluate_claims.py` (Task 4 Claim checks C01–C09 + C03/C04 counterfactual)
- `python training/evaluate_meeting_classifier.py` (Task 4 Baseline vs Fine-tuned + Client A minutes)
- `python evaluation/evaluate_performance.py` (Task 5 Optimization benchmark + 5 `scenario_checks.json` scenarios)

## 13. Application Startup
```bash
streamlit run app.py
# Or: python scripts/run_app.py
```
To reset the demo state (e.g., clear uploaded files or runtime cache without deleting trained checkpoints), remove `artifacts/cache/` and `artifacts/uploads/`.

## 14. Testing Commands
```bash
python -m pytest -c pytest.ini tests/test_vaidh_end_to_end.py -v
```

## 15. Model Downloads and Preparation Time
On first execution, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and EasyOCR `en` + `hi` weights (~150 MB) download once into Hugging Face / EasyOCR local caches and run completely offline thereafter (`local_files_only=True`). Approximate CPU timings on a modern Intel laptop:
- Data validation + PDF/OCR processing + corpus indexing: ~2–3 minutes.
- Reranker A/B training & evaluation: ~15 seconds.
- Meeting classifier fine-tuning (3 epochs over 3,893 spans on CPU): ~31 minutes.

## 16. Hardware Requirements
- CPU: x86_64/ARM64 CPU (tested on Windows 11 Intel Core CPU, zero GPU required).
- RAM: 8 GB minimum (measured evaluation/benchmark peak process RSS: `162.92–333.17 MiB`).
- Disk: ~1.5 GB free space for caches, indexes, and model checkpoints.

## 17. Known Limitations
- **Hindi OCR digits**: EasyOCR (`hi+en`) preserves `"नहीं"` cleanly (`exact_cer=0.0974`), but transcribed Devanagari numerals (`४,८०,०००`, `८०,०००`) instead of ASCII (`4,80,000`, `80,000`) on `controlled_ocr_hi_scan.pdf`.
- **Reranker dataset size**: 72 manually checked pairs (52 train / 20 val) improved `Doc MRR@5` slightly (`0.8750` vs Hybrid `0.8667`) and improved Config B over Config A (`0.4450` vs `0.3700` Passage MRR@5), but trailed raw Hybrid (`0.7333`) due to overfitting on limited pairs.
- **GraphRAG scope**: Built strictly over 12 public records; on `Q01`, `Q04`, `Q09`, Graph OFF vs ON scored identically (`Passage MRR@5=0.6667`) because query date/type filters and top-1 Hybrid hits already bounded the candidate set.
- **Claim verification**: Rule-based attribution/amount/date checks achieve `9/9` on `claim_checks.jsonl` (`FAR=0.0`) cleanly, though unseen paraphrased claims without numeric/attribution markers would conservatively fall back to `needs_review` without an NLI cross-encoder.

## 18. AI Tools and Pretrained Libraries Used
- **Pretrained Models**: `sentence-transformers/all-MiniLM-L6-v2` (dense retrieval, reranker pair encoder, and meeting classifier backbone), EasyOCR (`en`, `hi`), RapidOCR ONNX fallback.
- **Libraries**: PyTorch, Hugging Face `transformers`, `sentence-transformers`, `rank-bm25`, `faiss-cpu`, `networkx`, `pymupdf`, `pdfplumber`, `scikit-learn`, `streamlit`, `plotly`, `pandas`, `numpy`, `reportlab`, `psutil`, `pytest`.
- **AI Assistance**: Used for scaffolding pipeline scripts, generating candidate training questions from supplied `train` split records (each verified manually against exact source passages), and authoring unit tests/documentation.

## 19. Unfinished Components
- Interactive Streamlit recording (`demo_script.md` provided; video recording must be captured by the applicant).
- Handwritten answer PDF (`handwritten_answers_reference.md` prepared strictly from measured runs; must be handwritten and scanned by the applicant).
- Form submission on external Google Drive / portal links.
