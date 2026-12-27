"""Comprehensive end-to-end automated pytest suite for the VAIDH platform."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.labels import MEETING_ROLES
from config.settings import (
    CORPUS_DOCUMENTS_PATH,
    CORPUS_SPLITS_PATH,
    DATASETS_DIR,
    MEETING_DEV_PATH,
    MEETING_PUBLIC_EVAL_PATH,
    MEETING_TRAIN_PATH,
    MODELS_DIR,
    VERSIONING_DB_PATH,
)
from evaluation.evaluate_claims import evaluate_task4_claims
from modules.claim_verification import verify_claim_against_evidence
from modules.client_isolation import (
    ClientAccessManager,
    ClientIsolationError,
    answer_client_invoice_question,
)
from modules.corpus_processor import CORPUS_META_PATH, load_passages
from modules.dense_retrieval import DenseRetriever
from modules.document_processor import process_required_documents
from modules.document_versioning import DocumentVersionManager, compute_sha256
from modules.entity_extractor import extract_entities
from modules.evidence_comparison import compare_client_a_accounts
from modules.hybrid_retrieval import (
    HybridRetriever,
    derive_question_from_petition,
    generate_grounded_answer,
)
from modules.knowledge_graph import GRAPH_RECORD_IDS, LegalGraphRAG, build_legal_knowledge_graph
from modules.meeting_classifier import load_meeting_split_examples
from modules.ocr_engine import compute_cer, extract_pdf_page_smart
from modules.passage_reranker import PassageReranker
from modules.performance_monitor import simulate_failure_case
from modules.source_linking import SourceReference, resolve_source_excerpt
from modules.sparse_retrieval import SparseRetriever
from scripts.validate_data import validate_all


def test_data_validation_integrity():
    report = validate_all(verify_all_checksums=False)
    assert report["status"] == "PASS"
    assert report["checks"]["corpus_records"] == 244
    assert report["checks"]["corpus_words"] == 1000000
    assert report["checks"]["hindi_duplicate_sha256_match"] is True


def test_pdf_extraction_and_hindi_quality_gate():
    en = extract_pdf_page_smart("data/raw_pdfs/statute-contract_source_en.pdf", 31, language="en")
    assert en["mode_used"] == "native"
    assert "74" in en["text"] and "reasonable compensation" in en["text"]

    proc = process_required_documents(force_reprocess=False)
    assert proc["processed_count"] == 9  # 4 public sample pages + 5 client 1-page PDFs
    hi_stat = [r for r in proc["records"] if r["document_id"] == "statute-contract-source-hi"][0]
    assert hi_stat["extraction"]["mode_used"] == "ocr"
    assert hi_stat["extraction"]["native_quality"]["page_type"] == "corrupted_hindi_font_layer"
    assert "संविदा" in hi_stat["extraction"]["text"] or "अधिनियम" in hi_stat["extraction"]["text"]


def test_ocr_cer_and_preservation():
    proc = process_required_documents(force_reprocess=False)
    gt_lines = [
        json.loads(line)
        for line in (BASE_DIR / "data/references/ocr_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    en_rec = [r for r in proc["records"] if r["document_id"] == "controlled-ocr-en"][0]
    hi_rec = [r for r in proc["records"] if r["document_id"] == "controlled-ocr-hi"][0]

    en_cer = compute_cer(en_rec["extraction"]["text"], gt_lines[0]["reference_text"])
    hi_cer = compute_cer(hi_rec["extraction"]["text"], gt_lines[1]["reference_text"])
    assert en_cer["cer"] < 0.05
    assert hi_cer["cer"] < 0.15
    assert "NOT" in en_rec["extraction"]["text"]
    assert "नहीं" in hi_rec["extraction"]["text"]


def test_ner_entity_extraction_with_offsets():
    text = "Aster Components issued Invoice INV-2026-017 for INR 480,000 on 12 February 2026 under Section 74 of the Indian Contract Act."
    ents = extract_entities(
        text=text,
        document_id="test-doc",
        file_path="data/matters/matter-a/petition.pdf",
        version_id="v1",
        page=1,
        matter_scope="matter-a",
    )
    types = {e["entity_type"] for e in ents}
    assert {"ORGANIZATION", "MONEY", "DATE", "LEGAL_REFERENCE"}.issubset(types)
    for e in ents:
        assert text[e["offset_start"]:e["offset_end"]] == e["value"]
        assert e["source_ref"]["document_id"] == "test-doc"


def test_duplicate_detection_and_document_versioning():
    vm = DocumentVersionManager(VERSIONING_DB_PATH)
    dup = vm.check_duplicate_file("data/raw_pdfs/statute_contract_source_hi_duplicate.pdf", matter_scope="public_corpus")
    assert dup["is_duplicate"] is True
    assert dup["canonical_document_id"] == "statute-contract-source-hi"
    assert compute_sha256("data/raw_pdfs/statute_contract_source_hi_duplicate.pdf") == dup["sha256"]

    v1 = vm.get_document_version("matter-a-response", version_id="v1", matter_scope="matter-a")
    v2 = vm.get_document_version("matter-a-response", version_id="v2", matter_scope="matter-a")
    assert v1 is not None and v2 is not None
    assert v1["is_latest_version"] is False
    assert v2["is_latest_version"] is True
    assert "28 March 2026" in v1["extracted_text"]
    assert "30 March 2026" in v2["extracted_text"]

    # Old source link resolves original v1 document cleanly
    resolved_v1 = resolve_source_excerpt(
        SourceReference(
            source_kind="pdf_page",
            document_id="matter-a-response",
            title="Response v1",
            file_path=v1["file_path"],
            version_id="v1",
            page=1,
            exact_text="28 March 2026",
            is_latest_version=False,
            latest_version_id="v2",
        )
    )
    assert resolved_v1["found"] is True
    assert resolved_v1["version_id"] == "v1"
    assert resolved_v1["file_path"] == "data/matters/matter-a/response_v1.pdf"


def test_corpus_coverage_and_source_link_integrity():
    meta = json.loads(CORPUS_META_PATH.read_text(encoding="utf-8"))
    assert meta["corpus_records_covered"] == 244
    assert meta["corpus_words_covered"] == 1000000
    passages = load_passages()
    assert len({p["document_id"] for p in passages}) == 244

    sample = passages[0]
    res = resolve_source_excerpt(
        SourceReference(
            source_kind="corpus_passage",
            document_id=sample["document_id"],
            title=sample["title"],
            file_path="data/clean_corpus/documents.jsonl",
            offset_start=sample["offset_start"],
            offset_end=sample["offset_end"],
            passage_id=sample["passage_id"],
        )
    )
    assert res["found"] is True
    assert res["exact_text"] == sample["text"]


def test_sparse_dense_hybrid_retrieval_and_qa_grounding():
    passages = load_passages()
    sparse = SparseRetriever(passages=passages, load_cached=True)
    dense = DenseRetriever(passages=passages, load_cached=True)
    hybrid = HybridRetriever(sparse=sparse, dense=dense)

    q = "What limit does Section 74 place on compensation for a contractual penalty?"
    s_hits = sparse.search(q, top_k=5, court="Supreme Court of India", decision_date_to="2005-12-31")
    d_hits = dense.search(q, top_k=5, court="Supreme Court of India", decision_date_to="2005-12-31")
    h_hits = hybrid.search(q, top_k=5, court="Supreme Court of India", decision_date_to="2005-12-31")
    assert len(s_hits) == 5 and len(d_hits) == 5 and len(h_hits) == 5
    for h in h_hits:
        assert h["court"] == "Supreme Court of India"
        assert h["decision_date"] <= "2005-12-31"

    pet = derive_question_from_petition()
    assert "no-dues certificate" in pet["generated_question"].lower()

    insuff = generate_grounded_answer("What is the price of mars rover battery xyz123?", [])
    assert insuff["sufficient_evidence"] is False
    assert insuff["answer"] == "Insufficient evidence in the supplied legal corpus."


def test_knowledge_graph_grounding_and_client_exclusion():
    g = build_legal_knowledge_graph(save=False)
    assert 10 <= len(GRAPH_RECORD_IDS) <= 15
    for nid, ndata in g.nodes(data=True):
        did = ndata.get("document_id") or ""
        assert not did.startswith("matter-"), f"Client file {did} leaked into public graph!"
    for _, _, edata in g.edges(data=True):
        assert edata.get("source_document_id")
        assert edata.get("supporting_passage")
        assert edata.get("relation")

    grag = LegalGraphRAG(passages=load_passages())
    _, _, hyb = SparseRetriever(load_cached=True), DenseRetriever(load_cached=True), None
    hyb = HybridRetriever()
    seed = hyb.search("Section 74 reasonable compensation penalty", top_k=5)
    out = grag.retrieve_via_graph("Section 74 reasonable compensation penalty", seed)
    assert len(out["examined_paths"]) >= 1


def test_reranker_pairs_no_leakage_and_inference():
    rel_path = DATASETS_DIR / "relevance_pairs.jsonl"
    assert rel_path.exists()
    pairs = [json.loads(l) for l in rel_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pairs) >= 60
    splits = {json.loads(l)["document_id"]: json.loads(l)["split"] for l in CORPUS_SPLITS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
    for p in pairs:
        assert splits[p["document_id"]] == "train"

    ckpt_a = MODELS_DIR / "reranker_config_a.pt"
    ckpt_b = MODELS_DIR / "reranker_config_b.pt"
    assert ckpt_a.exists() and ckpt_b.exists()
    hybrid = HybridRetriever()
    q = "What limit does Section 74 place on compensation?"
    pool = hybrid.search(q, top_k=10)
    ra = PassageReranker(ckpt_a, encoder_model=hybrid.dense._load_encoder())
    rb = PassageReranker(ckpt_b, encoder_model=hybrid.dense._load_encoder())
    out_a = ra.score_and_rerank(q, pool, top_k=5)
    out_b = rb.score_and_rerank(q, pool, top_k=5)
    assert len(out_a) == 5 and len(out_b) == 5
    assert "reranker_score" in out_a[0]


def test_dynamic_comparison_and_claim_verification():
    comp = compare_client_a_accounts(active_response_version="v2")
    assert comp["documents"]["petition"]["fields"]["payment_date"]["value"] == "MISSING"
    assert comp["documents"]["petition"]["fields"]["amount_paid"]["value"] == "INR 80,000"
    assert comp["documents"]["response_v1"]["fields"]["payment_date"]["value"] == "28 March 2026"
    assert comp["documents"]["response_v2"]["fields"]["payment_date"]["value"] == "30 March 2026"

    claims_res = evaluate_task4_claims()
    assert claims_res["total_claims"] == 9
    assert claims_res["counterfactual_c03_vs_c04"]["c03_original_v1_decision"] == "supported"
    assert claims_res["counterfactual_c03_vs_c04"]["c04_corrected_v2_decision"] == "unsupported"
    c07 = [r for r in claims_res["per_case"] if r["claim_id"] == "C07"][0]
    assert c07["predicted_decision"] == "unsupported"


def test_meeting_labels_context_and_isolation():
    assert len(MEETING_ROLES) == 12
    assert MEETING_ROLES[0] == "OTHER" and MEETING_ROLES[-1] == "DEADLINE"
    train_ex = load_meeting_split_examples(MEETING_TRAIN_PATH)
    dev_ex = load_meeting_split_examples(MEETING_DEV_PATH)
    eval_ex = load_meeting_split_examples(MEETING_PUBLIC_EVAL_PATH)
    assert len(train_ex) == 3893 and len(dev_ex) == 316 and len(eval_ex) == 337
    assert all("client_a_meeting" not in ex["source_file"] for ex in train_ex + dev_ex)

    # Verify strict client isolation between Client A and Client B + Cache Isolation
    cam_a = ClientAccessManager("matter-a")
    cam_b = ClientAccessManager("matter-b")
    with pytest.raises(ClientIsolationError):
        cam_b.assert_document_access("matter-a-petition")
    with pytest.raises(ClientIsolationError):
        cam_b.assert_path_access("data/meetings/client_a_meeting.txt")
    key_a = cam_a.build_cache_key("invoice_qa", "INV-2026-017", matter_id="matter-a", version_map={"reply": "v2"})
    with pytest.raises(ClientIsolationError):
        cam_b.get_cached(key_a, matter_id="matter-b")

    proc = process_required_documents(force_reprocess=False)
    ans_b = answer_client_invoice_question("INV-2026-017", "matter-b", proc["records"])
    assert all("A-CEDAR-741" not in e["text"] for e in ans_b["evidence"])
    assert set(ans_b["permitted_document_ids"]) == {"matter-b-note", "matter-b-response"}


def test_failure_simulation_graceful_handling():
    f1 = simulate_failure_case("unreadable_file")
    f2 = simulate_failure_case("unavailable_model")
    assert f1["handled_gracefully"] is True and f1["failed_step"] == "fitz_open"
    assert f2["handled_gracefully"] is True and "fall back" in f2["recovery_message"].lower()
