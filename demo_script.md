# VAIDH – 3–4 Minute Interactive Demonstration Script

**Total Runtime:** ~3 minutes 45 seconds  
**Application Launch:** `streamlit run app.py` (or `python scripts/run_app.py`)  
**Application Title:** `VAIDH | AI Legal Intelligence Platform`

---

### 0:00 – 0:25 | Overview & Dashboard
- Open **Dashboard**. Highlight live metrics: **244 public legal records / 1,000,000 words (~7,207 indexed passages)**, **9 processed PDF pages** (4 public + 5 private client PDFs), **100 meetings (80/10/10 split)**, trained checkpoints, active client badge (**Client A (`matter-a`)**), and direct download buttons for metrics JSON and `VAIDH_Technical_Report.pdf`.

### 0:25 – 0:55 | 1. Document Processing, Hindi Fallback & Duplicate Verification
- Navigate to **Document Intelligence & OCR**.
- Open `statute-contract-source-en` (PDF page 31 — native PyMuPDF text preserving `Section 73` & `Section 74`).
- Open `statute-contract-source-hi` (PDF page 2) and point to the automated quality check (`corrupted_hindi_font_layer`, 105 broken Devanagari glyph sequences) which automatically triggered **EasyOCR (`hi+en`)**.
- Open `controlled-ocr-en` and `controlled-ocr-hi` showing preserved negations (`NOT`, `नहीं`) and NER offsets (`PERSON`, `ORGANIZATION`, `DATE`, `MONEY`, `LEGAL_REFERENCE`).
- Open the **Duplicate & Version Registry** tab to show `statute_contract_source_hi_duplicate.pdf` flagged via identical SHA-256 (`99f550c80981edcd...`) without duplicating storage.

### 0:55 – 1:25 | 2. Petition-Based Legal Research & Grounded Q&A
- Navigate to **Legal Research & AI Search**.
- Expand **Petition-Based Automatic Legal Issue & Question Generator** (reading `data/matters/matter-a/petition.pdf`), click **Load Petition Question into Search Bar**, and run **Hybrid (RRF)** search over all 244 records.
- Point out the 3–5 sentence evidence-grounded answer combining supporting and opposing/limiting authority, plus a clickable **Open Source Passage** button opening the highlighted passage in the persistent **Source Citation Inspector**.
- Optionally test an unsupported out-of-corpus query to demonstrate the explicit `"Insufficient evidence in the supplied legal corpus."` response.

### 1:25 – 1:50 | 3. Graph Evidence & Hybrid + Reranker Comparison
- Navigate to **Knowledge Graph & GraphRAG**. Show the 12-record public NetworkX graph (excluding all client files) and click **Trace GraphRAG Paths** to inspect evidence-backed `Judgment -> Section -> Statutory Extract` paths and the honest Graph OFF vs ON comparison (`Q01`, `Q04`, `Q09`).
- Navigate to **AI Passage Reranking**. Show the 72 checked relevance pairs (`relevance_pairs.jsonl`), single-variable ablation (BCE vs Pairwise Margin + Hard-Negative Weight), and run **Compare Hybrid vs Reranker A vs Reranker B Live** on the shared top-20 candidate pool.

### 1:50 – 2:30 | 4. Client Comparison, Claim Verification & Corrected-Source Traceability
- Navigate to **Client Evidence Comparison**. Show side-by-side extracted assertions from `petition.pdf` (`Partially paid`, `INR 80,000`, `MISSING` date), `response_v1.pdf` (`28 March 2026`), and default `response_v2.pdf` (`30 March 2026`).
- Click **Open payment_date citation** under `Original Reply (v1 - Historical)`: demonstrate that the old link still opens `data/matters/matter-a/response_v1.pdf` with the `28 March 2026` page render AND displays the superseded notice pointing to `v2`.
- Navigate to **Claim Verification** and inspect **Counterfactual Citation Test (`C03` vs `C04`)**: identical claim `"The reply says that INR 480,000 was paid on 28 March 2026."` evaluates to **SUPPORTED** against `response_v1.pdf` and **UNSUPPORTED** against `response_v2.pdf`, with **0.00 False Acceptance Rate** across `C01`–`C09`.

### 2:30 – 3:05 | 5. Client A Meeting Predictions & Minutes
- Navigate to **Meeting Intelligence & Minutes**. Show baseline vs fine-tuned 12-role Macro-F1 on `public_eval`, then inspect Client A's generated minutes (`client_a_meeting.txt`).
- Highlight revised/rejected proposals (`Cancelled / Rejected Proposals`: demand letter rejection) and missing assignments/deadlines rendered explicitly as `"Not stated"`, with clickable **Source** buttons linking every bullet to exact character spans in `client_a_meeting.txt`.

### 3:05 – 3:45 | 6. Client Separation, Optimization & Failure Handling
- Navigate to **Client Workspace** for Client A, run an invoice query (`INV-2026-017`, includes `A-CEDAR-741`).
- Switch **Active Client Workspace** in the sidebar to **Client B (`matter-b`)**: show `response.pdf` + `private_note.pdf` results (`B-LOTUS-963`), strict absence of `A-CEDAR-741`, and click **Attempt Cross-Client Read** to show the `ClientIsolationError` block.
- Navigate to **System Diagnostics** to show all 5/5 passed `scenario_checks.json` tests and click **Simulate Unreadable / Corrupt PDF** and **Simulate Unavailable Dense Model** to demonstrate structured diagnostics and graceful degradation without crashing.
