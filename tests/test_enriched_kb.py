"""Tests for enriched reference KB extraction, leakage quarantine, and FTS5 retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from cogcore.memory.fts_index import SQLiteFTSIndex, search_mcq_fts
from scripts.build_enriched_reference_kb import (
    EvalLeakFilter,
    extract_medrag_passages,
    extract_openstax_passages,
    extract_wiki_body_passages,
)


def test_openstax_extractor_handles_stringified_and_filters_non_en() -> None:
    chapters_repr = str([
        {
            "title": "Preface",
            "sections": [{"title": "About OpenStax", "paragraph": "OpenStax is a nonprofit educational initiative based at Rice University with free books."}],
        },
        {
            "title": "Cell Structure",
            "sections": [
                {
                    "title": "Mitochondria and ATP",
                    "paragraph": (
                        "Mitochondria are double-membrane organelles often called the powerhouses of eukaryotic cells "
                        "because they synthesize adenosine triphosphate (ATP) through oxidative phosphorylation."
                    ),
                },
                {
                    "title": "Review Questions",
                    "paragraph": "Which organelle generates ATP via oxidative phosphorylation in eukaryotic plant and animal cells?",
                },
            ],
        },
    ])
    row_en = {"book_title": "Biology 2e", "language": "en", "chapters": chapters_repr}
    row_es = {"book_title": "Biologia", "language": "es", "chapters": chapters_repr}

    assert extract_openstax_passages(row_es, 0) == []
    passages = extract_openstax_passages(row_en, 1)
    assert len(passages) == 1
    assert passages[0].title == "Biology 2e: Mitochondria and ATP"
    assert "oxidative phosphorylation" in passages[0].text
    assert passages[0].metadata["source"] == "openstax"


def test_wiki_body_extractor_skips_lead_and_references() -> None:
    lead = "Photosynthesis is a system of biological processes by which photosynthetic organisms convert light energy."
    body1 = (
        "In plants, algae, and cyanobacteria, photosynthesis uses carbon dioxide and water releasing oxygen "
        "as a waste product inside specialized chloroplasts containing chlorophyll pigments."
    )
    body2 = (
        "The light-dependent reactions capture photons to split water molecules and generate NADPH and ATP "
        "used by the Calvin cycle to fix atmospheric carbon dioxide into three-carbon sugars."
    )
    refs = "Author A (2020) textbook reference citation line long enough to exceed 120 characters just in case someone put long refs."
    row = {
        "title": "Photosynthesis",
        "text": "\n".join([lead, body1, "See also", body2, "References", refs]),
    }
    passages = extract_wiki_body_passages(row, 42, max_paras=5)
    assert len(passages) == 2
    assert all(lead not in p.text for p in passages)
    assert all(refs not in p.text for p in passages)
    assert all(p.metadata["source"] == "wikipedia_body" for p in passages)


def test_eval_leak_filter_blocks_substrings_and_allows_clean(tmp_path: Path) -> None:
    eval_file = tmp_path / "mmlu_redux_test.jsonl"
    leaked_q = "What is the primary physiological mechanism by which loop diuretics inhibit sodium reabsorption in the ascending limb?"
    eval_file.write_text(json.dumps({"question": leaked_q}) + "\n", encoding="utf-8")

    flt = EvalLeakFilter.from_eval_dir(tmp_path)
    assert flt.num_keys == 1
    assert flt.contains_leak(f"Intro text. {leaked_q} Extra words here.")
    assert not flt.contains_leak("Loop diuretics inhibit the NKCC2 cotransporter in the thick ascending limb of the loop of Henle.")

    stats: dict[str, int] = {}
    med_rows = [
        {"id": "leak_0", "title": "Pharmacology", "content": f"Question stem: {leaked_q} Answer explained clearly in prose here."},
        {"id": "clean_1", "title": "Pharmacology", "content": "Furosemide is a loop diuretic acting on the NKCC2 transporter in the thick ascending limb of the loop of Henle."},
    ]
    kept = []
    for idx, r in enumerate(med_rows):
        kept.extend(extract_medrag_passages(r, idx, eval_filter=flt, stats=stats))
    assert stats.get("dropped_leak_collisions") == 1
    assert len(kept) == 1
    assert "Furosemide" in kept[0].text


def test_enriched_textbook_fts_retrieval(tmp_path: Path) -> None:
    db_path = tmp_path / "textbooks.db"
    med_row = {
        "id": "biochem_1",
        "title": "Lehninger Biochemistry",
        "content": "The pyruvate dehydrogenase complex converts pyruvate into acetyl-CoA, generating NADH and releasing carbon dioxide inside the mitochondrial matrix.",
    }
    passages = extract_medrag_passages(med_row, 0)
    with SQLiteFTSIndex(db_path) as idx:
        idx.add_passages(passages)
        hits = search_mcq_fts(
            idx,
            "Which enzyme complex converts pyruvate to acetyl-CoA in the mitochondrial matrix?",
            ["Pyruvate dehydrogenase", "Hexokinase", "Lactate dehydrogenase", "Citrate synthase"],
            top_k=2,
        )
    assert len(hits) == 1
    assert "acetyl-CoA" in hits[0].text
