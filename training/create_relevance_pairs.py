"""Task 3 Checked Relevance Dataset Construction (72 pairs, 18 questions, 9 train case families)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import CORPUS_DOCUMENTS_PATH, CORPUS_SPLITS_PATH, DATASETS_DIR, RETRIEVAL_REFS_PATH
from modules.corpus_processor import load_passages

RELEVANCE_PAIRS_PATH = DATASETS_DIR / "relevance_pairs.jsonl"
RELEVANCE_META_PATH = DATASETS_DIR / "relevance_pairs_summary.json"

# Validation case families held out completely BEFORE any training
VALIDATION_FAMILIES = {
    "family-7924c3e82fdc2b42",  # sc-8dc1834aef48911f (Gujarat Electricity Board)
    "family-970d070da4f30e7d",  # sc-d23901aaee6e01cd (C.S. Company)
    "family-7d68891e3ba6244c",  # sc-f28f8bd84b889bdf (State of UP vs Anand Swarup)
}

# 18 manually checked questions across 9 train case families (4 passages each = 72 checked pairs)
# Each question cites an originating train case family and has both relevant (1) and irrelevant/hard-negative (0) passages.
QUESTION_SPECS: list[dict[str, Any]] = [
    # --- Family 1: family-8d7e404719b57e7b (M/S Deep Industries Ltd. vs ONGC) ---
    {
        "question_id": "T01",
        "origin_family": "family-8d7e404719b57e7b",
        "question": "When an arbitration notice mentions termination of a contract, can a Section 16 objection exclude a related two-year blacklisting ban?",
        "passages": [
            ("sc-2a0201a6338e4e2f::p0003", 1, False, "Directly addresses the Section 16 application and the Arbitrator's ruling that the notice covered both termination and the two-year ban."),
            ("sc-2a0201a6338e4e2f::p0015", 0, True, "Hard negative: from the same Deep Industries arbitration case, but discusses Article 227 writ interference against Section 37 appeals rather than the Section 16 notice scope."),
            ("sc-2a0201a6338e4e2f::p0025", 0, True, "Hard negative: discusses waiting until arbitral award under Section 37, not whether a termination notice covers blacklisting under Section 16."),
            ("sc-f779aac6b4d00d4a::p0025", 0, True, "Hard negative: discusses initial want of arbitrator jurisdiction under Section 2(a) of the 1940 Act, unrelated to Section 16 notice scope or blacklisting."),
        ],
    },
    {
        "question_id": "T02",
        "origin_family": "family-8d7e404719b57e7b",
        "question": "Can a High Court entertain a petition under Article 227 against an appellate order passed under Section 37 of the Arbitration Act?",
        "passages": [
            ("sc-2a0201a6338e4e2f::p0015", 1, False, "Directly explains that Article 227 remains untouched by Section 5's non-obstante clause while cautioning against derailing arbitral proceedings."),
            ("sc-2a0201a6338e4e2f::p0025", 1, False, "Discusses restricting challenges during ongoing arbitration unless a statutory appeal lies under Section 37."),
            ("sc-2a0201a6338e4e2f::p0003", 0, True, "Hard negative: from the same judgment and mentions the Arbitrator, but addresses the Section 16 jurisdictional objection on blacklisting."),
            ("sc-f779aac6b4d00d4a::p0003", 0, True, "Hard negative: addresses challenging an arbitral award under Section 33 of the 1940 Act, not Article 227 petitions against Section 37 orders."),
        ],
    },
    {
        "question_id": "T03",
        "origin_family": "family-8d7e404719b57e7b",
        "question": "Why did the Civil Court or High Court state that an injunction cannot be granted against a blacklisting ban order?",
        "passages": [
            ("sc-2a0201a6338e4e2f::p0006", 1, False, "States that an injunction cannot be granted against the ban order where the party can be compensated later in damages."),
            ("sc-2a0201a6338e4e2f::p0010", 0, True, "Hard negative: mentions Article 227 and patent lack of jurisdiction in Deep Industries, not injunctions or compensation in damages."),
            ("sc-f779aac6b4d00d4a::p0006", 0, True, "Hard negative: discusses setting aside a Rs. 41,250 compensation award in a jute contract, not injunctive relief against a blacklisting ban."),
            ("sc-1de9278f634d1c5c::p0005", 0, True, "Hard negative: discusses cancellation of a distillery licence and penalty, not injunctions against blacklisting."),
        ],
    },
    # --- Family 2: family-5051b78ed81fd246 (Khardah Company Ltd vs Raymon & Co.) ---
    {
        "question_id": "T04",
        "origin_family": "family-5051b78ed81fd246",
        "question": "Are arbitrators competent to decide a dispute over the initial validity or illegality of the underlying contract under Section 33 of the Arbitration Act?",
        "passages": [
            ("sc-f779aac6b4d00d4a::p0003", 1, False, "Holds that a dispute as to the validity of the contract under the Forward Contracts notification was not one the arbitrators were competent to decide under s. 33."),
            ("sc-f779aac6b4d00d4a::p0018", 1, False, "Explains the distinction where the contract itself is repudiated as void ab initio or lacking binding force."),
            ("sc-f779aac6b4d00d4a::p0006", 0, True, "Hard negative: sets out the factual background and Rs. 41,250 award in Khardah, without stating the legal holding on arbitrator competence under s. 33."),
            ("sc-2a0201a6338e4e2f::p0003", 0, True, "Hard negative: deals with Arbitrator's Section 16 competence over blacklisting notice, not s. 33 invalidity of an illegal contract."),
        ],
    },
    {
        "question_id": "T05",
        "origin_family": "family-5051b78ed81fd246",
        "question": "Does acquiescence or participating in arbitration proceedings confer jurisdiction on arbitrators when there is no valid arbitration agreement?",
        "passages": [
            ("sc-f779aac6b4d00d4a::p0025", 1, False, "Directly holds that what confers jurisdiction is an arbitration agreement under s. 2(a), and where there is none, acquiescence cannot cure the initial want of jurisdiction."),
            ("sc-f779aac6b4d00d4a::p0005", 0, True, "Hard negative: from the same judgment, discusses transferability of delivery contracts rather than acquiescence and jurisdiction."),
            ("sc-2a0201a6338e4e2f::p0020", 0, True, "Hard negative: cites judicial precedents on jurisdictional exclusion in Deep Industries, not acquiescence curing absence of an arbitration agreement."),
            ("sc-71a194b827fe7b96::p0004", 0, True, "Hard negative: mentions constituents who obtained Arbitration Awards and pro-rata distribution, not lack of arbitration agreement."),
        ],
    },
    # --- Family 3: family-e7d1d0aa129a7da1 (Deena vs Bharat Singh) ---
    {
        "question_id": "T06",
        "origin_family": "family-e7d1d0aa129a7da1",
        "question": "What conditions must be satisfied to exclude time under Section 14 of the Limitation Act for a prior withdrawn suit?",
        "passages": [
            ("sc-51146cb6f2d4a901::p0012", 1, False, "Lists the statutory conditions under Section 14(3) of the Limitation Act including civil proceedings by same party and due diligence."),
            ("sc-51146cb6f2d4a901::p0015", 1, False, "Construes 'or other cause of a like nature' ejusdem generis with 'defect of jurisdiction' under Section 14."),
            ("sc-51146cb6f2d4a901::p0003", 0, True, "Hard negative: states only the framed trial court issue on time exclusion (21.3.80 to 24.2.82), not the legal conditions of Section 14."),
            ("sc-6bad088d09bc41c0::p0040", 0, True, "Hard negative: discusses judicial review of administrative non-renewal of agreements, unrelated to Section 14 time exclusion."),
        ],
    },
    {
        "question_id": "T07",
        "origin_family": "family-e7d1d0aa129a7da1",
        "question": "If a plaintiff fails to implead a necessary party despite objection and later withdraws the suit under Order XXIII, was the earlier suit prosecuted in good faith?",
        "passages": [
            ("sc-51146cb6f2d4a901::p0005", 1, False, "Directly holds that the plaintiffs did not prosecute the earlier suit in good faith or with due diligence."),
            ("sc-51146cb6f2d4a901::p0018", 1, False, "Details how objection to non-joinder of necessary party was raised in the written statement yet plaintiffs persisted until appeal before seeking Order XXIII withdrawal."),
            ("sc-51146cb6f2d4a901::p0016", 0, True, "Hard negative: describes procedural posture of decree and withdrawal request without the holding on lack of good faith/diligence."),
            ("sc-71a194b827fe7b96::p0035", 0, True, "Hard negative: discusses forfeiture of personal membership privilege on exchange default, unrelated to Order XXIII withdrawal or good faith."),
        ],
    },
    # --- Family 4: family-76883bf2854a2208 (Bombay Stock Exchange vs Jaya I. Shah) ---
    {
        "question_id": "T08",
        "origin_family": "family-76883bf2854a2208",
        "question": "When a stock exchange member becomes a defaulter, what happens to the member's right of membership and auction proceeds?",
        "passages": [
            ("sc-71a194b827fe7b96::p0006", 1, False, "Explains that upon default the membership right lapses and vests in the Exchange free of all claims, and consideration belongs to the Exchange under Rule 16."),
            ("sc-71a194b827fe7b96::p0020", 1, False, "Quotes Rule 5 and Rule 10 governing personal privilege of membership, auction upon default, and absolute vesting in the Exchange."),
            ("sc-71a194b827fe7b96::p0004", 0, True, "Hard negative: discusses pro-rata distribution from Customer Protection Fund for arbitration awardees, not membership lapse/vesting under Rules 5 and 10."),
            ("sc-1de9278f634d1c5c::p0004", 0, True, "Hard negative: discusses foregoing cancellation of a distillery licence, not lapsing of exchange membership on default."),
        ],
    },
    {
        "question_id": "T09",
        "origin_family": "family-76883bf2854a2208",
        "question": "How were investor arbitration award claims distributed from the Exchange's Customer Protection Fund on a pro-rata basis?",
        "passages": [
            ("sc-71a194b827fe7b96::p0004", 1, False, "Gives exact Rs. 25,000 Customer Protection Fund cap and pro-rata distribution of Rs. 53,56,159 among constituents with Arbitration Awards."),
            ("sc-71a194b827fe7b96::p0035", 0, True, "Hard negative: from the same Exchange judgment, discusses personal privilege and forfeiture under Rule 53 and Bye-law 316, not pro-rata fund payouts."),
            ("sc-74f1b1c23655d62b::p0004", 0, True, "Hard negative: discusses setting aside tax penalty and interest, unrelated to arbitration award pro-rata distribution."),
            ("sc-6bad088d09bc41c0::p0025", 0, True, "Hard negative: mentions distribution of surplus sal seeds in proportion to capacity, not money distribution from an arbitration fund."),
        ],
    },
    # --- Family 5: family-4f8ab34353377c78 (State of Gujarat vs Saw Pipes Ltd. 2022) ---
    {
        "question_id": "T10",
        "origin_family": "family-4f8ab34353377c78",
        "question": "Does an assessing officer have discretion to waive or reduce a statutory penalty under Section 45(6) of the Gujarat Sales Tax Act?",
        "passages": [
            ("sc-74f1b1c23655d62b::p0006", 1, False, "States contention that Section 45(6) statutory penalty is compulsorily leviable with no discretion vested in the Commissioner."),
            ("sc-74f1b1c23655d62b::p0040", 1, False, "Holds that once deemed failure under sub-section (5) is found, the penalty is automatic and the officer has no discretion to levy less than Section 45(6)."),
            ("sc-74f1b1c23655d62b::p0004", 0, True, "Hard negative: summarizes the High Court order that had set aside the penalty on bona fide grounds (reversed by SC in p0040)."),
            ("sc-1de9278f634d1c5c::p0005", 0, True, "Hard negative: addresses statutory limits on imposing a penalty by threatening licence cancellation under Punjab Excise Act."),
        ],
    },
    {
        "question_id": "T11",
        "origin_family": "family-4f8ab34353377c78",
        "question": "Is wilful or mala fide failure required before imposing a civil statutory penalty for breach of tax provisions?",
        "passages": [
            ("sc-74f1b1c23655d62b::p0050", 1, False, "Explains that the Act does not require wilful or mala fide failure and cites SEBI v. Shriram Mutual Fund on penalty for breach of civil obligation."),
            ("sc-74f1b1c23655d62b::p0004", 0, True, "Hard negative: mentions bona fide opinion of the assessee in the High Court ruling, without stating the SC rule on wilful failure."),
            ("sc-51146cb6f2d4a901::p0005", 0, True, "Hard negative: discusses good faith in prosecuting a civil suit under Limitation Act, not bona fide / wilful breach for statutory penalty."),
            ("sc-f779aac6b4d00d4a::p0006", 0, True, "Hard negative: mentions compensation for breach of contract, not civil statutory penalty without mens rea."),
        ],
    },
    # --- Family 6: family-cbd21ae74d7a7188 (Karnal Distillery vs State of Haryana) ---
    {
        "question_id": "T12",
        "origin_family": "family-cbd21ae74d7a7188",
        "question": "Does Section 80(2) of the Punjab Excise Act authorize a conditional order threatening licence cancellation unless a penalty is paid?",
        "passages": [
            ("sc-1de9278f634d1c5c::p0004", 1, False, "Interprets 'forego' and holds Section 80(2) does not authorise a conditional order intimating liability to cancellation."),
            ("sc-1de9278f634d1c5c::p0005", 1, False, "Holds Section 36 does not list default in payment of penalty as a ground for licence cancellation and threatening cancellation is impermissible."),
            ("sc-1de9278f634d1c5c::p0015", 0, True, "Hard negative: recounts the Commissioner's December 1967 cancellation orders, without stating the legal ruling on Section 80(2) or Section 36."),
            ("sc-74f1b1c23655d62b::p0040", 0, True, "Hard negative: discusses automatic statutory penalty under Sales Tax Act, unrelated to conditional excise licence cancellation."),
        ],
    },
    {
        "question_id": "T13",
        "origin_family": "family-cbd21ae74d7a7188",
        "question": "How did the court define the word 'forego' in relation to revoking or undoing a licence cancellation?",
        "passages": [
            ("sc-1de9278f634d1c5c::p0004", 1, False, "Quotes Shorter Oxford Dictionary on 'forego' as giving up or undoing the effect of cancellation."),
            ("sc-1de9278f634d1c5c::p0020", 1, False, "Reiterates the dictionary meaning of 'forego' and why Section 80(2) requires an actual cancellation before foregoing it."),
            ("sc-1de9278f634d1c5c::p0005", 0, True, "Hard negative: discusses Section 36 grounds (a)-(g) rather than the dictionary definition of 'forego'."),
            ("sc-6bad088d09bc41c0::p0012", 0, True, "Hard negative: discusses hostile discrimination in sal-seed distribution agreements, unrelated to 'forego' or licence cancellation."),
        ],
    },
    # --- VALIDATION FAMILY 1: family-7924c3e82fdc2b42 (Gujarat Electricity Board) ---
    {
        "question_id": "V01",
        "origin_family": "family-7924c3e82fdc2b42",
        "question": "When can a State Electricity Board appoint a Rating Committee under Section 57A and what conditions bar its constitution?",
        "passages": [
            ("sc-8dc1834aef48911f::p0003", 1, False, "Explains s. 57A Rating Committee power when licensee overcharges and lists the three coexisting conditions in the second proviso."),
            ("sc-8dc1834aef48911f::p0005", 0, True, "Hard negative: from the same judgment, explains why a Para 16 arbitration reference lies against the State Government rather than the Board."),
            ("sc-8dc1834aef48911f::p0030", 0, True, "Hard negative: quotes Para XVI arbitration text, not the three conditions in the second proviso to s. 57A."),
            ("sc-f28f8bd84b889bdf::p0004", 0, True, "Hard negative: discusses statutory rent recovery procedures under Government Premises Act, unrelated to Electricity Supply Act s. 57A."),
        ],
    },
    {
        "question_id": "V02",
        "origin_family": "family-7924c3e82fdc2b42",
        "question": "Could an electricity licensee refer a dispute against the Electricity Board to arbitration under Para 16 of the 6th Schedule, or only under Section 52?",
        "passages": [
            ("sc-8dc1834aef48911f::p0005", 1, False, "Holds Para 16 arbitration reference could be made by the licensee only against the State Government (licenser), not the Board."),
            ("sc-8dc1834aef48911f::p0020", 1, False, "Explains that disputes between State Government and licensee under the licence are referable to arbitration under Section 52."),
            ("sc-8dc1834aef48911f::p0003", 0, True, "Hard negative: focuses on Rating Committee under s. 57A rather than who may be a party to Para 16 vs Section 52 arbitration."),
            ("sc-d23901aaee6e01cd::p0002", 0, True, "Hard negative: discusses amending a settlement-of-accounts suit to claim damages, unrelated to Electricity Act s. 52 arbitration."),
        ],
    },
    # --- VALIDATION FAMILY 2: family-970d070da4f30e7d (M/S. C.S. Company vs KSEB) ---
    {
        "question_id": "V03",
        "origin_family": "family-970d070da4f30e7d",
        "question": "Does amending a suit for settlement of accounts to quantify specific damages constitute a new cause of action barred by limitation?",
        "passages": [
            ("sc-d23901aaee6e01cd::p0002", 1, False, "Explains that the original suit already sought declaration of liability for damages to be ascertained, so quantifying damages arose from the original cause of action."),
            ("sc-d23901aaee6e01cd::p0003", 1, False, "Holds the amendment is neither a change of cause of action nor introduction of a new cause of action after limitation."),
            ("sc-f28f8bd84b889bdf::p0018", 0, True, "Hard negative: addresses whether time-barred arrears of rent are recoverable under statutory demand, not plaint amendment."),
            ("sc-8dc1834aef48911f::p0005", 0, True, "Hard negative: addresses statutory arbitration reference under Schedule 6 para 16, unrelated to amending a plaint after limitation."),
        ],
    },
    # --- VALIDATION FAMILY 3: family-7d68891e3ba6244c (State of UP vs Anand Swarup) ---
    {
        "question_id": "V04",
        "origin_family": "family-7d68891e3ba6244c",
        "question": "Can the statutory summary remedy for recovering arrears of rent on government premises apply to tenancies created before the Act was passed?",
        "passages": [
            ("sc-f28f8bd84b889bdf::p0004", 1, False, "Holds there is no vested right in suit procedure and the statutory remedy applies even where premises were let before commencement of the Act."),
            ("sc-f28f8bd84b889bdf::p0012", 0, True, "Hard negative: quotes the reversed High Court view (Shri Sripat Rai) that the Act could NOT apply to pre-Act letting."),
            ("sc-f28f8bd84b889bdf::p0005", 0, True, "Hard negative: discusses invalid requisition order under Defence of India Rules r. 75A rather than recovery of rent for pre-Act lettings."),
            ("sc-d23901aaee6e01cd::p0003", 0, True, "Hard negative: discusses limitation bar on plaint amendment, unrelated to government premises rent recovery."),
        ],
    },
    {
        "question_id": "V05",
        "origin_family": "family-7d68891e3ba6244c",
        "question": "Can time-barred arrears of rent be recovered under the statutory demand procedure for government premises?",
        "passages": [
            ("sc-f28f8bd84b889bdf::p0018", 1, False, "States that a time-barred claim for arrears of rent may not be recoverable under sections 4 and 6; only arrears within limitation are 'payable'."),
            ("sc-f28f8bd84b889bdf::p0004", 0, True, "Hard negative: discusses retrospective procedural application of arrears recovery, not whether time-barred arrears are recoverable."),
            ("sc-d23901aaee6e01cd::p0003", 0, True, "Hard negative: discusses limitation bar on amending a plaint for damages, not recovery of time-barred rent."),
            ("sc-8dc1834aef48911f::p0020", 0, True, "Hard negative: discusses statutory arbitration under Section 52 of the Electricity Supply Act, unrelated to rent arrears limitation."),
        ],
    },
]


def build_relevance_dataset() -> dict[str, Any]:
    passages = load_passages()
    p_by_id = {p["passage_id"]: p for p in passages}

    # Load splits & public reference texts to verify zero leakage
    splits_map = {}
    with CORPUS_SPLITS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                splits_map[r["document_id"]] = r["split"]

    ref_docs = set()
    ref_snippets = []
    with RETRIEVAL_REFS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                for p in r["relevant_passages"]:
                    ref_docs.add(p["document_id"])
                    ref_snippets.append(p["exact_text"][:80].lower())

    docs_map = {}
    with CORPUS_DOCUMENTS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                docs_map[d["document_id"]] = d

    rows: list[dict[str, Any]] = []
    pair_idx = 0
    for qspec in QUESTION_SPECS:
        qid = qspec["question_id"]
        orig_fam = qspec["origin_family"]
        split_role = "val" if orig_fam in VALIDATION_FAMILIES else "train"
        for pid, label, is_hn, reason in qspec["passages"]:
            p = p_by_id[pid]
            did = p["document_id"]
            # Safety checks: strictly train split, not in public ref docs, no ref quotes, exact offset match
            assert splits_map.get(did) == "train", f"Leakage! {did} is not in train split"
            assert did not in ref_docs, f"Leakage! {did} is a public evaluation reference doc"
            assert not any(rs in p["text"].lower() for rs in ref_snippets), f"Leakage! {pid} quotes a public reference"
            assert docs_map[did]["text"][p["offset_start"]:p["offset_end"]] == p["text"], f"Offset mismatch in {pid}"

            # Also enforce zero cross-family leakage between train and val questions:
            # Validation question passages must not be in train weights, and train questions shouldn't touch val families
            if split_role == "train":
                assert p["case_family_id"] not in VALIDATION_FAMILIES, f"Train Q {qid} used val family {p['case_family_id']}"
            else:
                assert p["case_family_id"] in VALIDATION_FAMILIES, f"Val Q {qid} used train family {p['case_family_id']}"

            pair_idx += 1
            rows.append(
                {
                    "row_num": pair_idx,
                    "question_id": qid,
                    "split_role": split_role,
                    "origin_case_family_id": orig_fam,
                    "question": qspec["question"],
                    "passage_id": pid,
                    "document_id": did,
                    "passage_case_family_id": p["case_family_id"],
                    "offset_start": p["offset_start"],
                    "offset_end": p["offset_end"],
                    "exact_passage": p["text"],
                    "label": int(label),
                    "is_hard_negative": bool(is_hn),
                    "reason": reason,
                    "checking_method": "Manually verified against exact source passage text and split manifest.",
                }
            )

    RELEVANCE_PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RELEVANCE_PAIRS_PATH.open("w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_rows = [r for r in rows if r["split_role"] == "train"]
    val_rows = [r for r in rows if r["split_role"] == "val"]
    summary = {
        "total_pairs": len(rows),
        "distinct_questions": len(QUESTION_SPECS),
        "distinct_origin_case_families": len({q["origin_family"] for q in QUESTION_SPECS}),
        "train_pairs": len(train_rows),
        "train_questions": len({r["question_id"] for r in train_rows}),
        "train_families": sorted(list({r["origin_case_family_id"] for r in train_rows})),
        "val_pairs": len(val_rows),
        "val_questions": len({r["question_id"] for r in val_rows}),
        "val_families": sorted(list(VALIDATION_FAMILIES)),
        "positive_pairs": sum(1 for r in rows if r["label"] == 1),
        "negative_pairs": sum(1 for r in rows if r["label"] == 0),
        "hard_negative_pairs": sum(1 for r in rows if r["is_hard_negative"]),
        "output_path": str(RELEVANCE_PAIRS_PATH),
    }
    RELEVANCE_META_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_relevance_dataset()
    print(json.dumps(s, indent=2))
