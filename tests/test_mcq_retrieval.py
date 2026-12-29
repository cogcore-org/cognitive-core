"""Unit tests for option-aware MCQ FTS5 retrieval and stopword filtering."""

from __future__ import annotations

from pathlib import Path

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex, _sanitize_fts_query, search_mcq_fts


def test_sanitize_fts_query_strips_stopwords_with_fallback() -> None:
    q = "Which of the following is most likely correct about photosynthesis?"
    sanitized = _sanitize_fts_query(q)
    assert "photosynthesis" in sanitized
    assert '"which"' not in sanitized.lower()
    assert '"following"' not in sanitized.lower()

    stop_only = "Which of the following is true"
    assert _sanitize_fts_query(stop_only) != ""


def test_search_title_exact_and_search_mcq_fts(tmp_path: Path) -> None:
    db_path = tmp_path / "wiki.db"
    with SQLiteFTSIndex(db_path) as idx:
        idx.add_passages(
            [
                Passage(
                    "d1",
                    "Argumentation theory",
                    "Argumentation studies informal reasoning errors, claims, and debate targets.",
                ),
                Passage(
                    "d2",
                    "Formal logic",
                    "Formal logic examines valid deductive inference rules without informal fallacies.",
                ),
                Passage(
                    "d3",
                    "Straw man",
                    "A straw man fallacy attacks a fabricated caricature instead of the actual stance.",
                ),
                Passage(
                    "d4",
                    "Barr body",
                    "A Barr body is an inactive X chromosome condensed into heterochromatin in female somatic cells.",
                ),
            ]
        )
        exact = idx.search_title_exact("Straw man", top_k=2)
        assert exact and exact[0].title == "Straw man"

        # Question has zero mention of 'straw man', so option-aware retrieval must rescue it.
        q = "Which informal reasoning error misrepresents an opponent's claim to refute an easier target?"
        choices = ["Red herring", "Straw man", "Appeal to authority", "Circular reasoning"]
        q_only = idx.search(q, top_k=1)
        assert not q_only or q_only[0].title != "Straw man"

        mcq_hits = search_mcq_fts(idx, q, choices, top_k=4)
        titles = [h.title for h in mcq_hits]
        assert "Straw man" in titles

        # Question-subject page ("Barr body") must also remain in top-4 alongside option titles.
        idx.add_passages([Passage("d5", "Euchromatin", "Euchromatin is lightly packed transcriptionally active chromatin.")])
        q_barr = "The Barr body found within female mammalian cells' nuclei is an example of"
        barr_hits = search_mcq_fts(idx, q_barr, ["Euchromatin", "Heterochromatin", "Pseudogene", "Centromere"], top_k=4)
        assert "Barr body" in [h.title for h in barr_hits]
