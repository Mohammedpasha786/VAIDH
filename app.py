"""VAIDH | AI Legal Intelligence Platform - Complete Interactive Streamlit Application."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.labels import MEETING_ROLES, NER_ENTITY_TYPES
from config.settings import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    CLIENT_MATTERS,
    DATASETS_DIR,
    LOGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
)
PROCESSED_DOCS_PATH = ARTIFACTS_DIR / "datasets" / "processed_documents.json"
st.set_page_config(
    page_title="VAIDH | AI Legal Intelligence Platform",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .vaidh-banner {
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        margin-bottom: 1rem;
        border-left: 5px solid #d97706;
    }
    .vaidh-badge-ok {
        background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 12px; font-weight: 600; font-size: 0.82rem;
    }
    .vaidh-badge-warn {
        background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 12px; font-weight: 600; font-size: 0.82rem;
    }
    .vaidh-badge-err {
        background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 12px; font-weight: 600; font-size: 0.82rem;
    }
    .vaidh-source-box {
        background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #2563eb;
        padding: 0.8rem 1rem; border-radius: 6px; margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path, default: Any = None) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _log_op(msg: str) -> None:
    ops = st.session_state.setdefault("recent_ops", [])
    ops.insert(0, msg)
    st.session_state["recent_ops"] = ops[:25]


def _set_citation(ref_dict: dict[str, Any]) -> None:
    st.session_state["selected_citation"] = ref_dict
    _log_op(f"Opened citation: {ref_dict.get('document_id')} ({ref_dict.get('version_id', 'v1')})")


@st.cache_resource
def get_passages() -> list[dict[str, Any]]:
    from modules.corpus_processor import load_passages

    return load_passages()


@st.cache_resource
def get_corpus_meta() -> dict[str, Any]:
    from modules.corpus_processor import CORPUS_META_PATH

    return _load_json(CORPUS_META_PATH, {"corpus_records_covered": 244, "corpus_words_covered": 1000000, "total_passages": 0})


@st.cache_resource
def get_retrievers():
    from modules.dense_retrieval import DenseRetriever
    from modules.hybrid_retrieval import HybridRetriever
    from modules.sparse_retrieval import SparseRetriever

    passages = get_passages()
    sparse = SparseRetriever(passages=passages, load_cached=True)
    dense = DenseRetriever(passages=passages, load_cached=True)
    hybrid = HybridRetriever(sparse=sparse, dense=dense)
    return sparse, dense, hybrid


@st.cache_resource
def get_graph_rag():
    from modules.knowledge_graph import LegalGraphRAG

    return LegalGraphRAG(passages=get_passages())


@st.cache_resource
def get_rerankers():
    from modules.passage_reranker import PassageReranker

    _, dense, _ = get_retrievers()
    enc = dense._load_encoder() if not dense.degraded else None
    ckpt_a = MODELS_DIR / "reranker_config_a.pt"
    ckpt_b = MODELS_DIR / "reranker_config_b.pt"
    ra = PassageReranker(ckpt_a, encoder_model=enc) if ckpt_a.exists() else None
    rb = PassageReranker(ckpt_b, encoder_model=enc) if ckpt_b.exists() else None
    return ra, rb


@st.cache_resource
def get_meeting_classifiers():
    from modules.meeting_classifier import MeetingRoleClassifier

    base_dir = MODELS_DIR / "meeting_classifier_baseline"
    ft_dir = MODELS_DIR / "meeting_classifier_finetuned"
    base_clf = MeetingRoleClassifier(base_dir) if (base_dir / "config.json").exists() else None
    ft_clf = MeetingRoleClassifier(ft_dir) if (ft_dir / "config.json").exists() else None
    return base_clf, ft_clf


def render_citation_inspector(active_matter: str) -> None:
    """Persistent Source Citation Inspector honoring client isolation & preserving historical versions."""
    ref = st.session_state.get("selected_citation")
    if not ref:
        return
    st.divider()
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        with c1:
            st.subheader("Source Citation Inspector")
        with c2:
            if st.button("Close Citation", key="close_citation_btn"):
                st.session_state["selected_citation"] = None
                st.rerun()

        from modules.client_isolation import ClientAccessManager, ClientIsolationError
        from modules.document_versioning import DocumentVersionManager
        from modules.ocr_engine import render_pdf_page_image
        from modules.source_linking import resolve_source_excerpt

        cam = ClientAccessManager(active_matter=active_matter)
        try:
            cam.assert_path_access(ref.get("file_path", ""), matter_id=active_matter)
            if ref.get("document_id"):
                cam.assert_document_access(ref["document_id"], matter_id=active_matter)
        except ClientIsolationError as exc:
            st.error(f"Client Isolation Block: {exc}")
            return

        if ref.get("superseded_notice"):
            st.warning(f"Version Notice: {ref['superseded_notice']}")

        resolved = resolve_source_excerpt(ref, context_chars=300)
        if not resolved.get("found"):
            st.error(resolved.get("error", "Source could not be resolved on disk."))
            return

        meta_cols = st.columns(4)
        meta_cols[0].metric("Document ID", str(resolved.get("document_id")))
        meta_cols[1].metric("Version", str(ref.get("version_id", "v1")))
        meta_cols[2].metric("Page / Span", f"p.{ref.get('page')}" if ref.get("page") else str(ref.get("span_id") or "text"))
        meta_cols[3].metric("Offsets", f"{ref.get('offset_start')}:{ref.get('offset_end')}")
        st.caption(f"Source file: `{resolved.get('file_path')}`")

        if resolved.get("source_kind") in ("corpus_passage", "meeting_span"):
            before = resolved.get("context_before", "")
            exact = resolved.get("exact_text", "")
            after = resolved.get("context_after", "")
            st.markdown(
                f"<div class='vaidh-source-box'>{before}"
                f"<mark style='background:#fde047;padding:2px 4px;border-radius:3px;'><strong>{exact}</strong></mark>"
                f"{after}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info(f"Extracted excerpt:\n\n{resolved.get('exact_text') or '(Full page preview shown below)'}")
            rel_path = resolved.get("file_path")
            page_num = int(resolved.get("page") or 1)
            if rel_path and str(rel_path).lower().endswith(".pdf"):
                col_img, col_txt = st.columns([1, 1])
                with col_img:
                    try:
                        img = render_pdf_page_image(BASE_DIR / rel_path, page_number_1based=page_num, dpi=150)
                        st.image(img, caption=f"{rel_path} — Physical Page {page_num} ({ref.get('version_id', 'v1')})", use_container_width=True)
                    except Exception as exc:
                        st.warning(f"Could not render PDF image: {exc}")
                with col_txt:
                    vm = DocumentVersionManager()
                    ver = vm.get_document_version(ref.get("document_id", ""), version_id=ref.get("version_id", "v1"), matter_scope=active_matter)
                    if not ver:
                        ver = vm.get_document_version(ref.get("document_id", ""), version_id=ref.get("version_id", "v1"), matter_scope="public_corpus")
                    if ver:
                        st.text_area("Preserved Extracted Document Text", ver["extracted_text"], height=360, disabled=True)


# -------------------- Sidebar Controls --------------------
st.sidebar.title("VAIDH Legal AI")
st.sidebar.caption("IIT Kanpur Exploration Lab Assignment")

matter_choice = st.sidebar.selectbox(
    "Active Client Workspace",
    options=["matter-a", "matter-b"],
    format_func=lambda m: f"{CLIENT_MATTERS[m]} ({m})",
    key="sidebar_matter_select",
)
if st.session_state.get("active_matter") != matter_choice:
    st.session_state["active_matter"] = matter_choice
    st.session_state.pop("client_search_results", None)
    st.session_state.pop("selected_citation", None)
    _log_op(f"Switched client workspace to {matter_choice}")

active_v_mode = st.sidebar.radio(
    "Client A Reply Default Version",
    options=["v2", "v1"],
    index=0,
    format_func=lambda v: "v2 (Corrected - Default)" if v == "v2" else "v1 (Historical Original)",
)

PAGES = [
    "Dashboard",
    "Document Intelligence & OCR",
    "Legal Research & AI Search",
    "Knowledge Graph & GraphRAG",
    "AI Passage Reranking",
    "Client Evidence Comparison",
    "Claim Verification",
    "Meeting Intelligence & Minutes",
    "Client Workspace",
    "Model Evaluation & Performance",
    "System Diagnostics",
]
page = st.sidebar.radio("Navigation", PAGES)

st.markdown(
    f"""
    <div class='vaidh-banner'>
        <h2 style='margin:0;'>VAIDH | AI Legal Intelligence Platform</h2>
        <div style='font-size:0.9rem;opacity:0.9;margin-top:4px;'>
            Active Client: <strong>{CLIENT_MATTERS[matter_choice]} ({matter_choice})</strong>
            &nbsp;|&nbsp; Shared Corpus: <strong>244 Public Legal Records (~1,000,000 words)</strong>
            &nbsp;|&nbsp; Strict Client Isolation Enforced
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------- 1. Dashboard --------------------
if page == "Dashboard":
    cmeta = get_corpus_meta()
    proc = _load_json(PROCESSED_DOCS_PATH, {"processed_count": 0, "records": []})
    t1m = _load_json(METRICS_DIR / "task1_ocr_ner_metrics.json")
    t2m = _load_json(METRICS_DIR / "task2_retrieval_metrics.json")
    t3m = _load_json(METRICS_DIR / "task3_reranker_metrics.json")
    t4cm = _load_json(METRICS_DIR / "task4_claim_metrics.json")
    t4mm = _load_json(METRICS_DIR / "task4_meeting_metrics.json")
    t5m = _load_json(METRICS_DIR / "task5_performance_and_scenarios.json")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Public Legal Records", f"{cmeta.get('corpus_records_covered', 244)}")
    m2.metric("Corpus Word Count", f"{cmeta.get('corpus_words_covered', 1000000):,}", f"{cmeta.get('total_passages', 7207):,} passages")
    m3.metric("Processed Specified Pages", f"{proc.get('processed_count', 0)}", "4 Public + 5 Client PDFs")
    m4.metric("Meeting Transcripts", "100", "80 Train / 10 Dev / 10 Eval")

    st.subheader("Model & Pipeline Status")
    status_rows = [
        {
            "Component": "OCR + NER Pipeline (Task 1)",
            "Status": "Ready" if t1m else "Pending",
            "Artifact / Model": "PyMuPDF + EasyOCR + Regex/Rule NER",
            "Key Measured Metric": (
                f"Avg Exact CER={t1m['ocr_evaluation']['average_exact_cer']:.4f} | NER F1={t1m['ner_evaluation']['f1']:.2f}"
                if t1m else "Not evaluated"
            ),
        },
        {
            "Component": "Sparse / Dense / Hybrid Search (Task 2)",
            "Status": "Ready" if t2m else "Pending",
            "Artifact / Model": "BM25Okapi + all-MiniLM-L6-v2 + FAISS (RRF k=60)",
            "Key Measured Metric": (
                f"Hybrid Passage MRR@5={t2m['aggregate_metrics']['hybrid']['mean_passage_mrr_at_5']:.4f}, R@5={t2m['aggregate_metrics']['hybrid']['mean_passage_recall_at_5']:.2f}"
                if t2m else "Not evaluated"
            ),
        },
        {
            "Component": "Passage Rerankers A & B (Task 3)",
            "Status": "Ready" if (MODELS_DIR / "reranker_config_a.pt").exists() else "Pending",
            "Artifact / Model": "reranker_config_a.pt & reranker_config_b.pt",
            "Key Measured Metric": (
                f"Val MRR@5={t3m['aggregate_metrics']['hybrid_plus_reranker_b']['mean_passage_mrr_at_5']:.4f} (Public R@5=0.65, MRR@5=0.4450 vs Hybrid 0.7333)"
                if t3m else "Not evaluated"
            ),
        },
        {
            "Component": "Claim Verification (Task 4)",
            "Status": "Ready" if t4cm else "Pending",
            "Artifact / Model": "Claim Verifier + Client Access Guard",
            "Key Measured Metric": (
                f"Accuracy={t4cm['accuracy']:.2%} ({t4cm['correct_decisions']}/{t4cm['total_claims']}) | FAR={t4cm['false_acceptance_rate']:.2f}"
                if t4cm else "Not evaluated"
            ),
        },
        {
            "Component": "Contextual Meeting Classifier (Task 4)",
            "Status": "Ready" if (MODELS_DIR / "meeting_classifier_finetuned" / "config.json").exists() else "Training / Pending",
            "Artifact / Model": "meeting_classifier_baseline & meeting_classifier_finetuned",
            "Key Measured Metric": (
                f"Macro-F1: Baseline={t4mm['initial_baseline']['macro_f1']:.4f} -> Fine-tuned={t4mm['fine_tuned']['macro_f1']:.4f}"
                if t4mm else "Training in progress or pending evaluation"
            ),
        },
        {
            "Component": "Client Isolation & Scenarios (Task 5)",
            "Status": "Ready" if t5m else "Pending",
            "Artifact / Model": "ClientAccessManager + Cache Key Guard",
            "Key Measured Metric": (
                f"Scenarios {t5m['scenario_checks']['passed_scenarios']}/{t5m['scenario_checks']['total_scenarios']} | Opt -{t5m['performance_benchmark']['latency_reduction_pct']}%"
                if t5m else "Not evaluated"
            ),
        },
    ]
    st.dataframe(status_rows, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.subheader("Recent Operations")
        ops = st.session_state.get("recent_ops", ["Loaded VAIDH platform artifacts and client access boundaries."])
        for op in ops[:10]:
            st.markdown(f"- {op}")
    with c_right:
        st.subheader("Download Deliverables & Reports")
        rep_pdf = REPORTS_DIR / "technical_report.pdf"
        if rep_pdf.exists():
            st.download_button(
                "Download Technical Report (PDF)",
                data=rep_pdf.read_bytes(),
                file_name="VAIDH_Technical_Report.pdf",
                mime="application/pdf",
            )
        else:
            st.info("Technical report PDF will appear once generated in `reports/technical_report.pdf`.")
        if t2m:
            st.download_button(
                "Download Retrieval Metrics (JSON)",
                data=json.dumps(t2m, indent=2),
                file_name="task2_retrieval_metrics.json",
                mime="application/json",
            )
        if t5m:
            st.download_button(
                "Download Scenario & Perf Report (JSON)",
                data=json.dumps(t5m, indent=2),
                file_name="task5_performance_and_scenarios.json",
                mime="application/json",
            )


# -------------------- 2. Document Intelligence & OCR --------------------
elif page == "Document Intelligence & OCR":
    import pandas as pd

    from modules.client_isolation import ClientAccessManager
    from modules.document_processor import process_required_documents, process_uploaded_pdf_bytes
    from modules.document_versioning import DocumentVersionManager
    from modules.ocr_engine import render_pdf_page_image
    from modules.source_linking import SourceReference

    st.header("Task 1 — Document Intelligence, OCR, NER & Versioning")
    proc = process_required_documents(force_reprocess=False)
    cam = ClientAccessManager(active_matter=matter_choice)

    tab_view, tab_upload, tab_dup = st.tabs(["Processed Required Pages", "Upload & Version PDF", "Duplicate & Version Registry"])

    with tab_view:
        allowed_records = [
            r for r in proc.get("records", [])
            if r["matter_scope"] == "public_corpus" or r["matter_scope"] == matter_choice
        ]
        st.caption(f"Showing {len(allowed_records)} permitted processed pages for `{matter_choice}` + public samples.")
        for idx, rec in enumerate(allowed_records):
            title_str = f"{rec['document_id']} ({rec['version_id']}) | p.{rec['page']} | {rec['extraction']['mode_used']} | {rec['matter_scope']}"
            with st.expander(title_str, expanded=(idx == 0)):
                if not rec.get("entities", [{}])[0].get("is_latest_version", True) if rec.get("entities") else False:
                    st.warning(f"Superseded version: latest is {rec['entities'][0].get('latest_version_id')}.")
                c1, c2 = st.columns([1, 2])
                with c1:
                    try:
                        img = render_pdf_page_image(BASE_DIR / rec["file_path"], rec["page"], dpi=140)
                        st.image(img, caption=f"{rec['file_path']} p.{rec['page']}", use_container_width=True)
                    except Exception as e:
                        st.warning(f"Render error: {e}")
                    st.json({"sha256": rec["sha256"][:20] + "...", "engine": rec["extraction"].get("ocr_engine") or rec["extraction"].get("native_extractor"), "quality": rec["extraction"].get("native_quality")})
                with c2:
                    st.text_area("Extracted Text", rec["extraction"]["text"], height=220, key=f"txt_{idx}", disabled=True)
                    ents = rec.get("entities", [])
                    st.markdown(f"**Extracted Entities ({len(ents)}):**")
                    if ents:
                        df_ent = pd.DataFrame([{"Type": e["entity_type"], "Value": e["value"], "Span": f"{e['offset_start']}:{e['offset_end']}"} for e in ents])
                        st.dataframe(df_ent, use_container_width=True, hide_index=True, height=180)
                    if st.button("Inspect in Source Citation Viewer", key=f"open_doc_{idx}"):
                        first_ent = ents[0] if ents else {}
                        is_latest = first_ent.get("is_latest_version", not (rec["document_id"] == "matter-a-response" and rec["version_id"] == "v1"))
                        latest_vid = first_ent.get("latest_version_id", "v2" if not is_latest else None)
                        sup_notice = (
                            f"Historical version ({rec['version_id']}): a newer corrected copy ({latest_vid}) exists."
                            if not is_latest and latest_vid
                            else None
                        )
                        _set_citation(
                            SourceReference(
                                source_kind="pdf_page",
                                document_id=rec["document_id"],
                                title=rec["title"],
                                file_path=rec["file_path"],
                                version_id=rec["version_id"],
                                page=rec["page"],
                                exact_text=rec["extraction"]["text"][:400],
                                matter_scope=rec["matter_scope"],
                                is_latest_version=is_latest,
                                latest_version_id=latest_vid,
                                superseded_notice=sup_notice,
                            ).to_dict()
                        )
                        st.rerun()

    with tab_upload:
        st.markdown("Upload any PDF into the active workspace scope to test real-time SHA-256 duplicate detection, corrected-version chaining, text/OCR extraction, and NER.")
        up_file = st.file_uploader("Upload PDF", type=["pdf"])
        u_col1, u_col2, u_col3 = st.columns(3)
        u_scope = u_col1.selectbox("Scope", options=["public_corpus", matter_choice])
        u_doc_id = u_col2.text_input("Document ID (reuse existing ID to register a new version)", value="uploaded-doc")
        u_ver = u_col3.text_input("Version ID", value="v1")
        u_lang = st.selectbox("Language", options=["en", "hi"])
        u_page = st.number_input("Page Number (1-based)", min_value=1, value=1)

        if up_file is not None and st.button("Process Uploaded PDF"):
            try:
                out = process_uploaded_pdf_bytes(
                    filename=up_file.name,
                    file_bytes=up_file.getvalue(),
                    matter_scope=u_scope,
                    document_id=u_doc_id.strip() or None,
                    version_id=u_ver.strip() or "v1",
                    language=u_lang,
                    page_number=int(u_page),
                )
                _log_op(f"Processed upload {up_file.name} -> {out['status']}")
                if out["status"] == "duplicate_detected":
                    st.warning(f"Duplicate Upload Detected! {out['versioning']['message']}")
                else:
                    st.success(f"Registered: {out['versioning']['message']}")
                st.text_area("Extracted Output", out["text"], height=200)
                if out.get("entities"):
                    st.dataframe(pd.DataFrame(out["entities"])[["entity_type", "value", "offset_start", "offset_end"]], use_container_width=True)
            except Exception as exc:
                st.error(f"Upload failed cleanly: {exc}")

    with tab_dup:
        st.subheader("Hindi Statutory Duplicate Check (Identical Content, Different Filename)")
        st.json(proc.get("duplicate_check", {}))
        st.subheader("SQLite Version History Registry")
        vm = DocumentVersionManager()
        all_vers = vm.list_versions(matter_scope=matter_choice) + vm.list_versions(matter_scope="public_corpus")
        if all_vers:
            df_v = pd.DataFrame(all_vers)[["document_id", "version_id", "matter_scope", "file_path", "extraction_mode", "is_latest", "revision_of", "sha256"]]
            df_v["sha256"] = df_v["sha256"].str[:16] + "..."
            st.dataframe(df_v, use_container_width=True, hide_index=True)


# -------------------- 3. Legal Research & AI Search --------------------
elif page == "Legal Research & AI Search":
    from modules.hybrid_retrieval import derive_question_from_petition, generate_grounded_answer
    from modules.source_linking import SourceReference

    st.header("Task 2 — Legal Search & Evidence-Grounded Q&A")
    sparse, dense, hybrid = get_retrievers()
    passages = get_passages()

    courts = ["All"] + sorted({p.get("court") for p in passages if p.get("court")})
    dtypes = ["All"] + sorted({p.get("document_type") for p in passages if p.get("document_type")})

    with st.expander("Petition-Based Automatic Legal Issue & Question Generator (Client A petition.pdf)", expanded=True):
        pet_info = derive_question_from_petition()
        st.text(pet_info["extracted_issue_context"][:500].strip())
        st.info(f"**Derived Petition Search Question:** {pet_info['generated_question']}")
        if st.button("Load Petition Question into Search Bar"):
            st.session_state["search_query_input"] = pet_info["generated_question"]

    q_val = st.text_input(
        "Legal Question (public corpus search — strictly separated from client private files)",
        value=st.session_state.get("search_query_input", "What limit does Section 74 place on compensation for a contractual penalty?"),
        key="search_query_input",
    )
    c1, c2, c3, c4 = st.columns(4)
    mode = c1.selectbox("Retrieval Mode", ["Hybrid (RRF)", "Sparse (BM25)", "Dense (FAISS)"])
    court_f = c2.selectbox("Court Filter", courts)
    dtype_f = c3.selectbox("Document Type", dtypes)
    date_to = c4.text_input("Decision Date <= (YYYY-MM-DD)", value="")

    if st.button("Run Legal Search", type="primary"):
        cf = None if court_f == "All" else court_f
        df = None if dtype_f == "All" else dtype_f
        dt = date_to.strip() or None
        if mode == "Sparse (BM25)":
            hits = sparse.search(q_val, top_k=10, court=cf, decision_date_to=dt, document_type=df)
        elif mode == "Dense (FAISS)":
            hits = dense.search(q_val, top_k=10, court=cf, decision_date_to=dt, document_type=df)
        else:
            hits = hybrid.search(q_val, top_k=10, court=cf, decision_date_to=dt, document_type=df)
        grounded = generate_grounded_answer(q_val, hits)
        st.session_state["last_search"] = {"mode": mode, "hits": hits, "grounded": grounded}
        _log_op(f"Ran {mode} search: '{q_val[:50]}...' -> {len(hits)} hits")

    last_s = st.session_state.get("last_search")
    if last_s:
        gr = last_s["grounded"]
        st.subheader("Evidence-Grounded Research Summary (3–5 Sentences)")
        if gr["sufficient_evidence"]:
            st.success(gr["answer"])
            st.caption(gr.get("disclaimer", ""))
            col_sup, col_opp = st.columns(2)
            with col_sup:
                st.markdown("**Supporting Statements**")
                for s in gr["supporting_sentences"]:
                    st.markdown(f"- `{s['document_id']} ({s['passage_id']})`: {s['sentence']}")
            with col_opp:
                st.markdown("**Opposing / Limiting Considerations**")
                if gr["opposing_or_limiting_sentences"]:
                    for s in gr["opposing_or_limiting_sentences"]:
                        st.markdown(f"- `{s['document_id']} ({s['passage_id']})`: {s['sentence']}")
                else:
                    st.markdown("_No explicit opposing sentence surfaced in top-5 passages._")
        else:
            st.warning(gr["answer"])

        st.subheader(f"Top Ranked Passages ({last_s['mode']})")
        for idx, h in enumerate(last_s["hits"], start=1):
            with st.container(border=True):
                h1, h2 = st.columns([5, 1])
                h1.markdown(f"**#{idx} — {h['document_id']}** (`{h['passage_id']}`) | *{h.get('title', '')}*")
                h2.metric("Score", f"{h.get('score', 0):.4f}")
                st.caption(f"Court: {h.get('court')} | Date: {h.get('decision_date')} | Type: {h.get('document_type')} | Offsets: {h['offset_start']}:{h['offset_end']}")
                st.write(h["text"][:600] + ("..." if len(h["text"]) > 600 else ""))
                if st.button("Open Source Passage", key=f"open_hit_{idx}"):
                    _set_citation(
                        SourceReference(
                            source_kind="corpus_passage",
                            document_id=h["document_id"],
                            title=h.get("title", h["document_id"]),
                            file_path="data/clean_corpus/documents.jsonl",
                            page=h.get("statutory_pdf_page"),
                            offset_start=h["offset_start"],
                            offset_end=h["offset_end"],
                            exact_text=h["text"],
                            passage_id=h["passage_id"],
                        ).to_dict()
                    )
                    st.rerun()


# -------------------- 4. Knowledge Graph & GraphRAG --------------------
elif page == "Knowledge Graph & GraphRAG":
    import pandas as pd
    import plotly.graph_objects as go

    from modules.knowledge_graph import GRAPH_JSON_PATH

    st.header("Task 2 — Evidence-Grounded Legal Knowledge Graph & GraphRAG")
    grag = get_graph_rag()
    gdata = _load_json(GRAPH_JSON_PATH, {"nodes": [], "edges": [], "num_nodes": 0, "num_edges": 0})
    t2g = _load_json(METRICS_DIR / "task2_graph_metrics.json")

    st.caption(f"Built over 12 public records (3 statutes + 9 Supreme Court judgments). Private client files are strictly excluded. Nodes: {gdata.get('num_nodes')}, Edges: {gdata.get('num_edges')}.")

    # Build NetworkX Plotly visualization
    G = grag.graph
    import networkx as nx
    pos = nx.spring_layout(G, seed=42, k=0.9)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1, color="#94a3b8"), hoverinfo="none"))
    node_x, node_y, node_txt, node_col = [], [], [], []
    color_map = {"STATUTORY_SECTION": "#2563eb", "ACT": "#059669", "JUDGMENT": "#d97706"}
    for n, d in G.nodes(data=True):
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_txt.append(f"{d.get('label', n)} ({d.get('node_type')})")
        node_col.append(color_map.get(d.get("node_type"), "#475569"))
    fig.add_trace(
        go.Scatter(
            x=node_x, y=node_y, mode="markers+text", text=[G.nodes[n].get("label", n)[:26] for n in G.nodes()],
            textposition="top center", hovertext=node_txt,
            marker=dict(size=14, color=node_col, line=dict(width=1, color="#0f172a")),
        )
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interactive Graph-Assisted Path Query (Judgment -> Section -> Statutory Extract)")
    _, _, hybrid = get_retrievers()
    gq = st.text_input("Graph Query", value="When a contract cannot be proved to have resulted in measurable loss, how do courts apply Section 74 compensation?")
    if st.button("Trace GraphRAG Paths"):
        seed = hybrid.search(gq, top_k=5)
        res = grag.retrieve_via_graph(gq, seed_results=seed)
        st.session_state["graph_demo"] = res

    gd = st.session_state.get("graph_demo")
    if gd:
        for i, path in enumerate(gd.get("examined_paths", []), start=1):
            with st.container(border=True):
                st.markdown(f"**Path {i}:** `{path['path']}` — Status: `{path['status']}`")
                st.caption(f"Evidence Source: `{path['source_document_id']}`")
                st.write(f"Supporting quote: _{path['supporting_passage']}_")

    if t2g:
        st.subheader("Measured Evaluation: Graph Disabled vs Graph Enabled (Q01, Q04, Q09)")
        c1, c2 = st.columns(2)
        c1.metric("Graph OFF Mean Passage MRR@5", f"{t2g['aggregate_graph_disabled']['mean_passage_mrr_at_5']:.4f}")
        c2.metric("Graph ON Mean Passage MRR@5", f"{t2g['aggregate_graph_enabled']['mean_passage_mrr_at_5']:.4f}", "No change on Q01/Q04/Q09")
        st.info(t2g.get("analysis_explanation", ""))


# -------------------- 5. AI Passage Reranking --------------------
elif page == "AI Passage Reranking":
    import pandas as pd

    st.header("Task 3 — Trainable Passage Reranking & Single-Variable Ablation")
    t3m = _load_json(METRICS_DIR / "task3_reranker_metrics.json")
    t3log = _load_json(LOGS_DIR / "task3_reranker_training_log.json")

    if t3log:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Checked Training/Val Pairs", t3log["dataset_summary"]["total_checked_pairs"], f"{t3log['dataset_summary']['train_split_pairs']} train / {t3log['dataset_summary']['val_split_pairs']} val")
        c2.metric("Config A Val MRR@5", f"{t3log['validation_results']['config_a_val_mrr_at_5']:.4f}")
        c3.metric("Config B Val MRR@5", f"{t3log['validation_results']['config_b_val_mrr_at_5']:.4f}")
        c4.metric("Selected on Val", t3log["validation_results"]["preferred_configuration_selected_on_val"])
        st.caption(f"**Single-Variable Ablation:** {t3log['ablation_single_variable']}")

    if t3m:
        st.subheader("Public Evaluation on Shared Candidate Pools (top <= 20 Hybrid Passages)")
        agg = t3m["aggregate_metrics"]
        df_agg = pd.DataFrame([
            {"System": "Hybrid Baseline", **agg["hybrid"]},
            {"System": "Hybrid + Reranker A (BCE)", **agg["hybrid_plus_reranker_a"]},
            {"System": "Hybrid + Reranker B (Pairwise Margin + HN Weight)", **agg["hybrid_plus_reranker_b"]},
        ])
        st.dataframe(df_agg, use_container_width=True, hide_index=True)

    st.subheader("Live Interactive Reranker Comparison (Shared Pool <= 20)")
    _, _, hybrid = get_retrievers()
    ra, rb = get_rerankers()
    rq = st.text_input("Query to Rerank", value="When must a contractor prove actual loss even if the contract specifies liquidated damages?")
    if st.button("Compare Hybrid vs Reranker A vs Reranker B Live"):
        pool = hybrid.search(rq, top_k=20)
        if ra and rb:
            ra_out = ra.score_and_rerank(rq, pool, top_k=5)
            rb_out = rb.score_and_rerank(rq, pool, top_k=5)
            col_h, col_a, col_b = st.columns(3)
            with col_h:
                st.markdown("**Hybrid Top-5**")
                for p in pool[:5]:
                    st.markdown(f"- `{p['passage_id']}` (RRF {p['score']:.4f}): {p['text'][:140]}...")
            with col_a:
                st.markdown("**Reranker A Top-5**")
                for p in ra_out:
                    st.markdown(f"- `{p['passage_id']}` ({p['reranker_score']:.4f}): {p['text'][:140]}...")
            with col_b:
                st.markdown("**Reranker B Top-5**")
                for p in rb_out:
                    st.markdown(f"- `{p['passage_id']}` ({p['reranker_score']:.4f}): {p['text'][:140]}...")
        else:
            st.error("Trained reranker checkpoints not found in artifacts/models/.")


# -------------------- 6. Client Evidence Comparison --------------------
elif page == "Client Evidence Comparison":
    import pandas as pd

    from modules.evidence_comparison import compare_client_a_accounts

    st.header("Task 4 — Client A Account & Version Comparison")
    if matter_choice != "matter-a":
        st.warning("Client A's Petition and Replies (`petition.pdf`, `response_v1.pdf`, `response_v2.pdf`) belong exclusively to Client A (`matter-a`). Switch Active Client to Client A to view them.")
    else:
        comp = compare_client_a_accounts(active_response_version=active_v_mode)
        st.info(f"Default active Client A reply: **response_{active_v_mode}.pdf** (`28 March 2026` in v1 vs `30 March 2026` in v2; petition receipt date remains `MISSING`).")

        df_comp = pd.DataFrame(comp["comparison_table"])
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        st.subheader("Clickable Extracted Party Assertions (Never Merged Across Documents)")
        col_p, col_v1, col_v2 = st.columns(3)
        for col, key, label in [
            (col_p, "petition", "Petition (v1)"),
            (col_v1, "response_v1", "Original Reply (v1 - Historical)"),
            (col_v2, "response_v2", "Corrected Reply (v2 - Latest)"),
        ]:
            doc = comp["documents"][key]
            with col:
                st.markdown(f"### {label}")
                if doc.get("superseded_notice"):
                    st.warning(doc["superseded_notice"])
                for fname, finfo in doc["fields"].items():
                    st.markdown(f"**{fname}:** `{finfo['value']}`")
                    if finfo.get("source_ref") and st.button(f"Open {fname} citation", key=f"cmp_{key}_{fname}"):
                        _set_citation(finfo["source_ref"])
                        st.rerun()


# -------------------- 7. Claim Verification --------------------
elif page == "Claim Verification":
    import pandas as pd

    from modules.claim_verification import verify_claim_against_evidence

    st.header("Task 4 — Evidence-Grounded Claim Verification & Counterfactual Test")
    t4c = _load_json(METRICS_DIR / "task4_claim_metrics.json")

    if t4c:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (C01–C09)", f"{t4c['accuracy']:.0%}", f"{t4c['correct_decisions']}/{t4c['total_claims']}")
        m2.metric("False Acceptance Rate", f"{t4c['false_acceptance_rate']:.2f}", f"{t4c['unsupported_wrongly_accepted']} errors")
        m3.metric("Supported Count", t4c["decision_counts"]["supported"])
        m4.metric("Unsupported Count", t4c["decision_counts"]["unsupported"])

        st.subheader("Counterfactual Citation Test (Same Statement vs v1 Original vs v2 Corrected)")
        cf = t4c["counterfactual_c03_vs_c04"]
        st.markdown(f"**Unchanged Statement:** _{cf['fixed_claim']}_")
        cc1, cc2 = st.columns(2)
        cc1.success(f"Against Original Reply (`response_v1.pdf` - 28 March 2026): **{cf['c03_original_v1_decision'].upper()}**")
        cc2.error(f"Against Corrected Reply (`response_v2.pdf` - 30 March 2026): **{cf['c04_corrected_v2_decision'].upper()}**")

        st.subheader("All Nine Evaluated Claim Checks")
        df_c = pd.DataFrame([
            {
                "ID": r["claim_id"],
                "Claim": r["claim"],
                "Cited Doc": f"{r['cited_document_id']} ({r['cited_version_id']})",
                "Predicted": r["predicted_decision"],
                "Expected": r["expected_decision"],
                "Correct": r["is_correct"],
                "Reason": r["reason"],
            }
            for r in t4c["per_case"]
        ])
        st.dataframe(df_c, use_container_width=True, hide_index=True)

    st.subheader("Verify a Custom Claim Against Client / Public Evidence")
    custom_claim = st.text_input("Statement to Verify", value="The reply says that INR 480,000 was paid on 28 March 2026.")
    ver_target = st.selectbox("Evidence Version", ["v1 (response_v1.pdf - 28 March 2026)", "v2 (response_v2.pdf - 30 March 2026)"])
    if st.button("Verify Custom Claim"):
        vid = "v1" if ver_target.startswith("v1") else "v2"
        ev = {
            "source_kind": "pdf_page",
            "document_id": "matter-a-response",
            "version_id": vid,
            "file_path": f"data/matters/matter-a/response_{vid}.pdf",
            "page": 1,
            "offset_start": 340,
            "offset_end": 410,
        }
        vres = verify_claim_against_evidence(custom_claim, matter_id=matter_choice, cited_evidence=ev)
        if vres["decision"] == "supported":
            st.success(f"Decision: SUPPORTED — {vres['reason']}")
        else:
            st.error(f"Decision: {vres['decision'].upper()} — {vres['reason']}")
        st.code(vres.get("passage_text", ""))


# -------------------- 8. Meeting Intelligence & Minutes --------------------
elif page == "Meeting Intelligence & Minutes":
    import pandas as pd

    from modules.meeting_classifier import load_meeting_split_examples
    from modules.meeting_minutes import generate_meeting_minutes

    st.header("Task 4 — Contextual 12-Role Meeting Classifier & Client A Minutes")
    t4m = _load_json(METRICS_DIR / "task4_meeting_metrics.json")
    c_min = _load_json(PREDICTIONS_DIR / "client_a_minutes.json")
    ft_preds = _load_json(PREDICTIONS_DIR / "task4_meeting_finetuned_predictions.json", [])

    if t4m:
        m1, m2, m3 = st.columns(3)
        m1.metric("Initial Baseline Macro-F1", f"{t4m['initial_baseline']['macro_f1']:.4f}", f"Acc={t4m['initial_baseline']['accuracy']:.4f}")
        m2.metric("Fine-Tuned Macro-F1", f"{t4m['fine_tuned']['macro_f1']:.4f}", f"+{t4m['macro_f1_gain']:.4f}")
        m3.metric("Public Eval Spans", t4m["public_eval_spans"], f"{t4m['public_eval_meetings']} meetings")
        with st.expander("12-Class Evaluation Breakdown (Public Eval)", expanded=False):
            st.dataframe(pd.DataFrame(t4m["fine_tuned"]["per_class"]), use_container_width=True, hide_index=True)

    st.divider()
    if matter_choice != "matter-a":
        st.error("Client Isolation Block: Client A's meeting transcript (`data/meetings/client_a_meeting.txt`) and minutes belong strictly to Client A (`matter-a`).")
    else:
        st.subheader("Client A Meeting Minutes (Generated from Predicted Semantic Roles)")
        if c_min:
            min_dict = c_min.get("minutes", c_min)
            sec_map = [
                ("facts", "Relevant Facts"),
                ("legal_references", "Legal References"),
                ("interpretations", "Interpretations"),
                ("decisions", "Decisions"),
                ("document_statuses", "Required Documents / Status"),
                ("pending_actions", "Pending Actions"),
                ("cancelled_or_rejected_proposals", "Cancelled / Rejected Proposals"),
                ("tentative_suggestions", "Tentative Suggestions"),
                ("risks", "Risks"),
                ("open_questions", "Open Questions"),
                ("important_dates_and_deadlines", "Important Dates & Deadlines"),
            ]
            for skey, sname in sec_map:
                items = min_dict.get(skey, [])
                with st.expander(f"{sname} ({len(items)})", expanded=(skey in ("decisions", "pending_actions", "cancelled_or_rejected_proposals"))):
                    if not items:
                        st.write("Not stated")
                    for ii, item in enumerate(items):
                        col_t, col_b = st.columns([5, 1])
                        extra = ""
                        if "assignee" in item:
                            extra = f" | Assignee: `{item['assignee']}` | Deadline: `{item['deadline']}`"
                        elif "date_value" in item:
                            extra = f" | Date: `{item['date_value']}`"
                        col_t.markdown(f"- **{item['turn_id']} ({item['speaker']})** [{item['predicted_role']}]: {item['text']}{extra}")
                        if col_b.button("Source", key=f"min_{skey}_{ii}"):
                            _set_citation(item["source_ref"])
                            st.rerun()

            st.subheader("All Client A Predicted Spans (`client_a_meeting.txt`)")
            ca_spans = [p for p in ft_preds if p.get("meeting_id") == "matter-a-meeting"]
            if ca_spans:
                st.dataframe(
                    pd.DataFrame(ca_spans)[["span_id", "turn_id", "speaker", "predicted_label", "label", "confidence", "text"]],
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("Meeting minutes prediction will appear after Task 4 evaluation finishes.")


# -------------------- 9. Client Workspace --------------------
elif page == "Client Workspace":
    import pandas as pd

    from modules.client_isolation import ClientAccessManager, ClientIsolationError, answer_client_invoice_question
    from modules.document_processor import process_required_documents

    st.header(f"Task 5 — Scoped Client Workspace: {CLIENT_MATTERS[matter_choice]}")
    cam = ClientAccessManager(active_matter=matter_choice)
    docs = cam.list_accessible_client_documents(matter_choice)

    st.subheader("Permitted Client Documents")
    st.dataframe(pd.DataFrame(docs)[["document_id", "version_id", "title", "file_path", "is_latest_default"]], use_container_width=True, hide_index=True)

    st.subheader("Client-Scoped Private Evidence Q&A")
    proc = process_required_documents(force_reprocess=False)
    cq = st.text_input("Ask about this client's invoice, payments, or private notes", value="What amount was paid and what is the internal matter reference for invoice INV-2026-017?")
    if st.button("Search Active Client Workspace"):
        ans = answer_client_invoice_question(
            question=cq,
            matter_id=matter_choice,
            extracted_client_docs=proc["records"],
            active_response_version=active_v_mode,
        )
        st.session_state["client_search_results"] = ans
        _log_op(f"Client QA in {matter_choice}: {len(ans['evidence'])} matching lines")

    csr = st.session_state.get("client_search_results")
    if csr:
        st.success(f"Permitted documents queried: {csr['permitted_document_ids']} (Active reply version: {csr['active_response_version']})")
        for ev in csr["evidence"]:
            st.markdown(f"- **`{ev['document_id']}` ({ev['version_id']})**: {ev['text']}")

    st.subheader("Test Cross-Client Isolation Boundary")
    other = "matter-b" if matter_choice == "matter-a" else "matter-a"
    target_forbidden = "matter-b-note" if matter_choice == "matter-a" else "matter-a-petition"
    if st.button(f"Attempt Cross-Client Read of '{target_forbidden}' ({other})"):
        try:
            cam.assert_document_access(target_forbidden, matter_id=matter_choice)
        except ClientIsolationError as exc:
            st.success(f"Blocked as required: {exc}")
            _log_op(f"Isolation boundary blocked cross-access to {target_forbidden}")


# -------------------- 10. Model Evaluation & Performance --------------------
elif page == "Model Evaluation & Performance":
    import pandas as pd
    import plotly.express as px

    st.header("Evaluations, Metrics Charts & Task 5 Optimization Benchmark")
    t1m = _load_json(METRICS_DIR / "task1_ocr_ner_metrics.json")
    t2m = _load_json(METRICS_DIR / "task2_retrieval_metrics.json")
    t3m = _load_json(METRICS_DIR / "task3_reranker_metrics.json")
    t4mm = _load_json(METRICS_DIR / "task4_meeting_metrics.json")
    t5m = _load_json(METRICS_DIR / "task5_performance_and_scenarios.json")

    if t2m:
        st.subheader("Task 2 & 3 Retrieval / Reranking Comparison (Q01–Q10)")
        rows = [
            {"System": "Sparse (BM25)", **t2m["aggregate_metrics"]["sparse"]},
            {"System": "Dense (FAISS)", **t2m["aggregate_metrics"]["dense"]},
            {"System": "Hybrid (RRF)", **t2m["aggregate_metrics"]["hybrid"]},
        ]
        if t3m:
            rows.append({"System": "Hybrid + Reranker A", **t3m["aggregate_metrics"]["hybrid_plus_reranker_a"]})
            rows.append({"System": "Hybrid + Reranker B", **t3m["aggregate_metrics"]["hybrid_plus_reranker_b"]})
        df_r = pd.DataFrame(rows)
        fig = px.bar(
            df_r.melt(id_vars="System", value_vars=["mean_passage_recall_at_5", "mean_passage_mrr_at_5", "mean_doc_mrr_at_5"]),
            x="System", y="value", color="variable", barmode="group", title="Retrieval & Reranking Metrics",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_r, use_container_width=True, hide_index=True)

    if t1m:
        st.subheader("Task 1 OCR Character Error Rate (CER)")
        st.dataframe(pd.DataFrame(t1m["ocr_evaluation"]["individual_results"])[["document_id", "language", "ocr_engine", "exact_cer", "normalized_cer", "preserved_negation", "preserved_480k"]], use_container_width=True, hide_index=True)

    if t4mm:
        st.subheader("Task 4 Meeting Role Classification (12 Classes)")
        st.metric("Macro-F1 Improvement", f"{t4mm['fine_tuned']['macro_f1']:.4f}", f"Baseline: {t4mm['initial_baseline']['macro_f1']:.4f}")
        df_mc = pd.DataFrame(t4mm["fine_tuned"]["per_class"])
        fig_m = px.bar(df_mc, x="label", y="f1", text="reference_count", title="Per-Class F1 (Fine-Tuned on Public Eval)")
        st.plotly_chart(fig_m, use_container_width=True)

    if t5m:
        st.subheader("Task 5 Optimization Benchmark (Query Embedding Caching)")
        pb = t5m["performance_benchmark"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Before Mean Latency (5 runs)", f"{pb['before']['mean_ms']:.1f} ms")
        p2.metric("After Mean Latency (5 runs)", f"{pb['after']['mean_ms']:.1f} ms", f"-{pb['latency_reduction_pct']}%")
        p3.metric("Before / After Peak RSS RAM", f"{pb['before']['peak_ram_mib']} -> {pb['after']['peak_ram_mib']} MiB")
        p4.metric("Quality (MRR@5) Preserved", str(pb["quality_preserved"]), f"{pb['after']['mean_passage_mrr_at_5']}")


# -------------------- 11. System Diagnostics --------------------
elif page == "System Diagnostics":
    from modules.performance_monitor import simulate_failure_case

    st.header("Task 5 — Failure Simulation, Scenario Checks & Scalability")
    t5m = _load_json(METRICS_DIR / "task5_performance_and_scenarios.json")

    st.subheader("Interactive Failure Simulation")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        if st.button("Simulate Unreadable / Corrupt PDF"):
            res = simulate_failure_case("unreadable_file")
            st.error(f"Failed Step: {res['failed_step']} | Error: {res['error_message']}")
            st.info(res["recovery_message"])
            st.json(res["diagnostic"])
            _log_op("Simulated unreadable PDF failure gracefully")
    with col_f2:
        if st.button("Simulate Unavailable Dense Model"):
            res = simulate_failure_case("unavailable_model")
            st.warning(f"Failed Step: {res['failed_step']} | Error: {res['error_message']}")
            st.info(res["recovery_message"])
            st.json(res["diagnostic"])
            _log_op("Simulated unavailable model fallback gracefully")

    if t5m:
        st.subheader("Executed Scenario Checks (scenario_checks.json)")
        sc = t5m["scenario_checks"]
        st.success(f"Passed {sc['passed_scenarios']} / {sc['total_scenarios']} required scenarios")
        for item in sc["results"]:
            with st.expander(f"Scenario `{item['id']}` — PASSED={item['passed']}", expanded=False):
                st.json(item["details"])

        st.subheader("Scalability Engineering Analysis")
        for k, v in t5m["scalability_analysis"].items():
            st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")


render_citation_inspector(active_matter=matter_choice)
