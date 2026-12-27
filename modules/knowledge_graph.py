"""Task 2 Evidence-Grounded Legal Knowledge Graph (NetworkX) & GraphRAG."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from config.settings import CORPUS_DOCUMENTS_PATH, DATASETS_DIR
from modules.corpus_processor import load_passages
from modules.sparse_retrieval import matches_filters

GRAPH_JSON_PATH = DATASETS_DIR / "legal_knowledge_graph.json"

# 12 public legal corpus records (9 Supreme Court judgments + 3 statutory extracts)
# Chosen from public corpus records relevant to Q01, Q04, and Q09 (plus connected Contract/Arbitration/Limitation cases).
GRAPH_RECORD_IDS: list[str] = [
    "statute-contract-extract",
    "statute-arbitration-extract",
    "statute-limitation-extract",
    "sc-796c056cd27c4167",  # Fateh Chand vs Balkishan Das (1963) - Q01
    "sc-7e4e483983b04ca5",  # Maula Bux vs Union Of India (1969) - Q02
    "sc-2438a5933b0f5db1",  # ONGC vs Saw Pipes Ltd (2003) - Q03
    "sc-efbf193a24e75f12",  # R.L. Kalathia & Co vs State Of Gujarat (2011) - Q04
    "sc-ab2a746e4d3deaf9",  # National Insurance Co. Ltd vs Boghara Polyfab (2008) - Q10
    "sc-abaf0e20b5b849c1",  # BSNL vs M/S Nortel Networks (2021) - Q06
    "sc-8fcec41b4f558d04",  # Satyabrata Ghose vs Mugneeram Bangur (1953) - Q07
    "sc-4c4284c9c3e39208",  # Major Inder Singh Rekhi vs DDA (1988) - Q05
    "sc-cda23a965265eca6",  # K.K. Modi vs K.N. Modi (1998) - Q08
]


def _extract_snippet(text: str, match_start: int, match_end: int, window: int = 180) -> str:
    s = max(0, match_start - window)
    e = min(len(text), match_end + window)
    return text[s:e].replace("\n", " ").strip()


def build_legal_knowledge_graph(save: bool = True) -> nx.MultiDiGraph:
    """
    Construct a small evidence-grounded legal knowledge graph over the 12 selected public
    corpus records (never includes private client files).
    Every edge stores exact supporting passage, source document_id, relationship_type, and entity IDs.
    Avoids merging similar names by keeping distinct document_id / statutory section identifiers.
    """
    docs_by_id: dict[str, dict[str, Any]] = {}
    with CORPUS_DOCUMENTS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["document_id"] in GRAPH_RECORD_IDS:
                    docs_by_id[row["document_id"]] = row

    G = nx.MultiDiGraph()

    # Add statute / act nodes and section nodes
    acts = {
        "act::contract_1872": ("Indian Contract Act, 1872", "statute-contract-extract"),
        "act::arbitration_1996": ("Arbitration and Conciliation Act, 1996", "statute-arbitration-extract"),
        "act::limitation_1963": ("Limitation Act, 1963", "statute-limitation-extract"),
    }
    for act_id, (act_name, doc_id) in acts.items():
        doc = docs_by_id.get(doc_id, {})
        G.add_node(
            act_id,
            node_type="STATUTORY_ACT",
            label=act_name,
            document_id=doc_id,
            court=doc.get("court"),
            decision_date=doc.get("decision_date"),
            document_type=doc.get("document_type", "statutory_extract"),
            matter_scope="public_corpus",
        )

    # Add statutory sections from actual statutory extracts with exact supporting text
    section_specs = [
        ("sec::contract_73", "Section 73 (Contract Act)", "act::contract_1872", "statute-contract-extract", r"73\.\s*Compensation for loss or damage"),
        ("sec::contract_74", "Section 74 (Contract Act)", "act::contract_1872", "statute-contract-extract", r"74\.\s*Compensation for breach of contract where penalty"),
        ("sec::contract_75", "Section 75 (Contract Act)", "act::contract_1872", "statute-contract-extract", r"75\.\s*Party rightfully rescinding contract"),
        ("sec::arb_11", "Section 11 (Arbitration Act 1996)", "act::arbitration_1996", "statute-arbitration-extract", r"11\.\s*Appointment of arbitrators"),
        ("sec::lim_art137", "Article 137 / Section 43 (Limitation)", "act::limitation_1963", "statute-limitation-extract", r"limitation|section\s+11|article\s+137|three\s+years"),
    ]
    for sec_id, sec_label, act_id, stat_doc_id, pat in section_specs:
        stat_doc = docs_by_id.get(stat_doc_id)
        if not stat_doc:
            continue
        m = re.search(pat, stat_doc["text"], re.IGNORECASE)
        supporting = _extract_snippet(stat_doc["text"], m.start(), m.end(), window=220) if m else stat_doc["text"][:350]
        G.add_node(
            sec_id,
            node_type="STATUTORY_SECTION",
            label=sec_label,
            document_id=stat_doc_id,
            court=stat_doc.get("court"),
            decision_date=stat_doc.get("decision_date"),
            document_type="statutory_extract",
            matter_scope="public_corpus",
        )
        G.add_edge(
            sec_id,
            act_id,
            relation="SECTION_BELONGS_TO_ACT",
            source_document_id=stat_doc_id,
            supporting_passage=supporting,
            note="Statutory extract membership; retains exact source snippet.",
        )

    # Add Judgment nodes (distinct document_id keys prevent merging similar party names)
    for doc_id in GRAPH_RECORD_IDS:
        doc = docs_by_id.get(doc_id)
        if not doc or doc.get("document_type") == "statutory_extract":
            continue
        node_id = f"case::{doc_id}"
        G.add_node(
            node_id,
            node_type="JUDGMENT",
            label=doc["title"],
            document_id=doc_id,
            court=doc.get("court"),
            decision_date=doc.get("decision_date"),
            document_type=doc.get("document_type", "judgment"),
            matter_scope="public_corpus",
        )

    # Extract evidence-backed JUDGMENT_MENTIONS_LAW and CASE_REFERENCES_SECTION edges
    law_patterns = [
        ("act::contract_1872", "JUDGMENT_MENTIONS_LAW", r"Indian Contract Act|Contract Act"),
        ("act::arbitration_1996", "JUDGMENT_MENTIONS_LAW", r"Arbitration and Conciliation Act,?\s*1996"),
        ("act::limitation_1963", "JUDGMENT_MENTIONS_LAW", r"Limitation Act,?\s*1963"),
        ("sec::contract_74", "CASE_REFERENCES_SECTION", r"(?:Section|s\.)\s*74\b"),
        ("sec::contract_73", "CASE_REFERENCES_SECTION", r"(?:Section|s\.)\s*73\b"),
        ("sec::arb_11", "CASE_REFERENCES_SECTION", r"(?:Section|s\.)\s*11\b"),
    ]
    for doc_id, doc in docs_by_id.items():
        if doc.get("document_type") == "statutory_extract":
            continue
        src_node = f"case::{doc_id}"
        text = doc["text"]
        for target_node, rel_type, pat in law_patterns:
            if not G.has_node(target_node):
                continue
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                snippet = _extract_snippet(text, m.start(), m.end(), window=180)
                G.add_edge(
                    src_node,
                    target_node,
                    relation=rel_type,
                    source_document_id=doc_id,
                    supporting_passage=snippet,
                    note="Textual mention/reference only; does not certify current legal force.",
                )

    # Extract CASE_CITES_CASE edges using distinctive case-title markers (never merging similar names)
    case_markers = [
        ("case::sc-796c056cd27c4167", "Fateh Chand", r"Fateh\s+Chand\s+v\.?\s*Balkishan|Fateh\s+Chand"),
        ("case::sc-7e4e483983b04ca5", "Maula Bux", r"Maula\s+Bux\s+v\.?\s*Union\s+of\s+India|Maula\s+Bux"),
        ("case::sc-2438a5933b0f5db1", "Saw Pipes", r"ONGC\s+v\.?\s*Saw\s+Pipes|Saw\s+Pipes"),
        ("case::sc-ab2a746e4d3deaf9", "Boghara Polyfab", r"Boghara\s+Polyfab"),
        ("case::sc-8fcec41b4f558d04", "Satyabrata Ghose", r"Satyabrata\s+Ghose"),
        ("case::sc-cda23a965265eca6", "K.K. Modi", r"K\.K\.\s*Modi\s+v"),
    ]
    for doc_id, doc in docs_by_id.items():
        if doc.get("document_type") == "statutory_extract":
            continue
        src_node = f"case::{doc_id}"
        text = doc["text"]
        for target_node, short_name, pat in case_markers:
            if target_node == src_node or not G.has_node(target_node):
                continue
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                snippet = _extract_snippet(text, m.start(), m.end(), window=180)
                G.add_edge(
                    src_node,
                    target_node,
                    relation="CASE_CITES_CASE",
                    source_document_id=doc_id,
                    supporting_passage=snippet,
                    note="Citation indicates mention in judgment text, not necessarily approval/agreement.",
                )

    if save:
        export = {
            "record_ids": GRAPH_RECORD_IDS,
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "nodes": [{"id": n, **d} for n, d in G.nodes(data=True)],
            "edges": [{"source": u, "target": v, **d} for u, v, d in G.edges(data=True)],
        }
        GRAPH_JSON_PATH.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    return G


class LegalGraphRAG:
    """Graph-assisted passage retrieval obeying court, date, document_type, and client filters."""

    def __init__(self, passages: Optional[list[dict[str, Any]]] = None):
        self.graph = build_legal_knowledge_graph(save=True)
        self.passages = passages or load_passages()
        self.passages_by_doc: dict[str, list[dict[str, Any]]] = {}
        for p in self.passages:
            self.passages_by_doc.setdefault(p["document_id"], []).append(p)

    def retrieve_via_graph(
        self,
        query: str,
        seed_results: list[dict[str, Any]],
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
        max_graph_passages: int = 4,
    ) -> dict[str, Any]:
        """
        Follow evidence-backed links from seed documents (or section mentions in query)
        to discover linked statute/judgment passages while enforcing query filters.
        """
        examined_paths: list[dict[str, Any]] = []
        candidate_passages: list[dict[str, Any]] = []
        seen_pids = {p["passage_id"] for p in seed_results}

        # Identify seed nodes in graph
        seed_doc_ids = []
        for p in seed_results[:5]:
            if p["document_id"] not in seed_doc_ids:
                seed_doc_ids.append(p["document_id"])

        q_low = query.lower()
        seed_nodes = [f"case::{did}" for did in seed_doc_ids if self.graph.has_node(f"case::{did}")]
        # Also seed statutory section if explicitly named in query
        if "section 74" in q_low and self.graph.has_node("sec::contract_74"):
            seed_nodes.append("sec::contract_74")
        if "section 73" in q_low and self.graph.has_node("sec::contract_73"):
            seed_nodes.append("sec::contract_73")

        q_terms = {w for w in re.findall(r"[a-z0-9]+", q_low) if len(w) > 3}

        for s_node in seed_nodes:
            # 1-hop outgoing or incoming edges
            out_edges = list(self.graph.out_edges(s_node, data=True))
            in_edges = list(self.graph.in_edges(s_node, data=True))

            for u, v, edata in out_edges + in_edges:
                neighbor = v if u == s_node else u
                ndata = self.graph.nodes[neighbor]
                target_doc_id = ndata.get("document_id")

                # 2-hop: if neighbor is a statutory section, follow SECTION_BELONGS_TO_ACT or citing judgments
                hop2_edges = []
                if ndata.get("node_type") == "STATUTORY_SECTION":
                    for u2, v2, ed2 in list(self.graph.out_edges(neighbor, data=True)) + list(self.graph.in_edges(neighbor, data=True)):
                        n2 = v2 if u2 == neighbor else u2
                        if n2 != s_node:
                            hop2_edges.append((u2, v2, ed2, n2))

                if target_doc_id and target_doc_id in self.passages_by_doc:
                    matching_ps = [
                        p
                        for p in self.passages_by_doc[target_doc_id]
                        if matches_filters(p, court=court, decision_date_to=decision_date_to, document_type=document_type)
                    ]
                    if matching_ps:
                        best_p = max(
                            matching_ps,
                            key=lambda p: len(q_terms & set(re.findall(r"[a-z0-9]+", p["text"].lower()))),
                        )
                        path_record = {
                            "path": f"{self.graph.nodes[s_node]['label']} --[{edata['relation']}]--> {ndata['label']}",
                            "source_document_id": edata["source_document_id"],
                            "supporting_passage": edata["supporting_passage"],
                            "retrieved_document_id": target_doc_id,
                            "retrieved_passage_id": best_p["passage_id"],
                            "status": "retrieved" if best_p["passage_id"] not in seen_pids else "already_in_seed",
                        }
                        examined_paths.append(path_record)
                        if best_p["passage_id"] not in seen_pids:
                            p_copy = dict(best_p)
                            p_copy["retrieval_method"] = "graph_rag"
                            p_copy["graph_path"] = path_record["path"]
                            p_copy["score"] = 0.015  # deterministic GraphRAG boost score
                            candidate_passages.append(p_copy)
                            seen_pids.add(best_p["passage_id"])
                    else:
                        examined_paths.append(
                            {
                                "path": f"{self.graph.nodes[s_node]['label']} --[{edata['relation']}]--> {ndata['label']}",
                                "source_document_id": edata["source_document_id"],
                                "supporting_passage": edata["supporting_passage"],
                                "retrieved_document_id": target_doc_id,
                                "retrieved_passage_id": None,
                                "status": "filtered_out_by_query_restrictions",
                            }
                        )

                for u2, v2, ed2, n2 in hop2_edges:
                    n2_data = self.graph.nodes[n2]
                    d2_id = n2_data.get("document_id")
                    if not d2_id or d2_id not in self.passages_by_doc:
                        continue
                    matching_p2 = [
                        p
                        for p in self.passages_by_doc[d2_id]
                        if matches_filters(p, court=court, decision_date_to=decision_date_to, document_type=document_type)
                    ]
                    if matching_p2:
                        best_p2 = max(
                            matching_p2,
                            key=lambda p: len(q_terms & set(re.findall(r"[a-z0-9]+", p["text"].lower()))),
                        )
                        path_str = (
                            f"{self.graph.nodes[s_node]['label']} --[{edata['relation']}]--> "
                            f"{ndata['label']} --[{ed2['relation']}]--> {n2_data['label']}"
                        )
                        examined_paths.append(
                            {
                                "path": path_str,
                                "source_document_id": f"{edata['source_document_id']} -> {ed2['source_document_id']}",
                                "supporting_passage": edata["supporting_passage"],
                                "retrieved_document_id": d2_id,
                                "retrieved_passage_id": best_p2["passage_id"],
                                "status": "retrieved" if best_p2["passage_id"] not in seen_pids else "already_in_seed",
                            }
                        )
                        if best_p2["passage_id"] not in seen_pids:
                            p_copy = dict(best_p2)
                            p_copy["retrieval_method"] = "graph_rag"
                            p_copy["graph_path"] = path_str
                            p_copy["score"] = 0.012
                            candidate_passages.append(p_copy)
                            seen_pids.add(best_p2["passage_id"])

                if len(candidate_passages) >= max_graph_passages:
                    break
            if len(candidate_passages) >= max_graph_passages:
                break

        # Fuse: keep top-3 seed results and interleave top graph-discovered passages into top-5
        fused = list(seed_results[:3]) + candidate_passages[:2] + list(seed_results[3:])
        # Deduplicate preserving order
        dedup_fused = []
        seen = set()
        for p in fused:
            if p["passage_id"] not in seen:
                dedup_fused.append(p)
                seen.add(p["passage_id"])

        return {
            "graph_records_count": len(GRAPH_RECORD_IDS),
            "examined_paths": examined_paths[:10],
            "graph_added_passages": candidate_passages[:max_graph_passages],
            "fused_results": dedup_fused,
        }
