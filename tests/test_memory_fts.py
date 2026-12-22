"""Unit tests for disk-backed SQLite FTS5 memory index and protocol parsing."""

from pathlib import Path

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from cogcore.memory.protocol import build_rag_prompt, format_evidence, parse_model_action


def test_sqlite_fts5_ingest_and_search(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.db"
    passages = [
        Passage("doc1", "Alpha Lab", "Dr. Ada Lovelace directs Alpha Lab in Valenport."),
        Passage("doc2", "Beta Lab", "Dr. Alan Turing leads cryptographic telemetry in Oakhaven."),
        Passage("doc3", "Gamma Lab", "Alpha Lab runs protocol Borealis-3 for photonic lattices."),
    ]
    with SQLiteFTSIndex(db_path) as idx:
        assert idx.add_passages(passages) == 3
        assert idx.count() == 3

        hits = idx.search("Alpha Lab protocol?", top_k=2)
        assert len(hits) == 2
        assert hits[0].doc_id == "doc3"

        # Ensure FTS5 operators/punctuation in user queries never raise syntax errors.
        weird = idx.search('AND OR NOT "unclosed: (query)***', top_k=2)
        assert isinstance(weird, list)
        assert idx.search("   ", top_k=2) == []


def test_protocol_parse_and_format(tmp_path: Path) -> None:
    with SQLiteFTSIndex(tmp_path / "mem.db") as idx:
        idx.add_passages([Passage("d1", "Title", "Fact about Helios-2.")])
        hits = idx.search("Helios-2")
    evidence = format_evidence(hits)
    assert "<evidence>" in evidence and "Helios-2" in evidence

    prompt = build_rag_prompt("Which protocol?", [evidence])
    assert "Question: Which protocol?" in prompt

    assert parse_model_action("<search>Alpha Lab</search>").kind == "search"
    assert parse_model_action("<abstain/>").kind == "abstain"
    ans = parse_model_action("Thinking...\n<answer>Borealis-3</answer>")
    assert ans.kind == "answer" and ans.content == "Borealis-3"
    assert parse_model_action("plain response").kind == "raw"


def test_hybrid_knowledge_index_two_stage_rerank_and_gate(tmp_path: Path) -> None:
    import types
    import torch
    from cogcore.memory.hybrid_index import HybridKnowledgeIndex

    db_path = tmp_path / "wiki_leads.db"
    passages = [
        Passage("d1", "Photoperiodism", "Plants measure day length via phytochrome photoreceptors to time flowering."),
        Passage("d2", "Biennial plant", "A biennial plant takes two years to complete its biological life cycle."),
        Passage("d3", "Root pressure", "Osmotic pressure within the cells of a root system drives sap upward."),
    ]
    with SQLiteFTSIndex(db_path) as idx:
        idx.add_passages(passages)

    with HybridKnowledgeIndex(db_path, rerank_when_no_vectors=False, device="cpu") as idx:
        # Inject tiny deterministic stub encoder verifying two-stage BM25 -> dense rerank + min_dense_sim gate
        class _StubTok:
            def __call__(self, texts, **_kw):
                return {"texts": texts}

        def _fake_encode(texts: list[str]) -> torch.Tensor:
            vecs = []
            for t in texts:
                tl = t.lower()
                if "flowering" in tl or "photoperiod" in tl:
                    vecs.append(torch.tensor([1.0, 0.0], dtype=torch.float16))
                else:
                    vecs.append(torch.tensor([0.1, 0.99], dtype=torch.float16))
            return torch.nn.functional.normalize(torch.stack(vecs), dim=-1).to(torch.float16)

        idx._tok = _StubTok()
        idx._enc = types.SimpleNamespace()
        idx._encode_texts = _fake_encode  # type: ignore[method-assign]

        hits = idx.search("day length plant flowering", top_k=2)
        assert hits and hits[0].doc_id == "d1" and "dense_sim" in hits[0].metadata

        idx._min_dense_sim = 0.85
        gated = idx.search("day length plant flowering", top_k=2)
        assert len(gated) == 1 and gated[0].doc_id == "d1"
