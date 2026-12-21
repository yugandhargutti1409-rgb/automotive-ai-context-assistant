import numpy as np
import pytest

from autocontext.index.bm25 import BM25
from autocontext.index.embeddings import HashingEmbedder
from autocontext.index.store import IndexError_, build_index, load_index, save_index
from autocontext.index.text import tokenize
from autocontext.retrieval.retrievers import Retriever


def test_tokenize_keeps_technical_terms_and_drops_stopwords():
    assert tokenize("What is the 0-100 time and V2G at 7.4 kW?") == ["0-100", "time", "v2g", "7.4", "kw"]


def test_bm25_ranks_the_document_with_rare_matching_terms_first():
    bm25 = BM25(["heat pump heating in winter", "tyre pressure and rolling resistance", "winter tyres grip"])
    scores = bm25.scores("heat pump")
    assert int(np.argmax(scores)) == 0
    assert scores[1] == 0
    assert bm25.scores("the and of").sum() == 0  # stopwords only
    with pytest.raises(ValueError):
        BM25([])


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(64)
    a, b = e.embed(["cold battery charging", "cold battery charging"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)
    assert np.allclose(e.embed([""])[0], 0)


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_each_method_finds_the_relevant_document(small_index, method):
    result = Retriever(small_index).search("lane centring steering", method, k=3)
    assert result.method == method
    assert result.hits[0].chunk.doc_id == "lane-assist"
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.latency_ms >= 0


def test_hybrid_fuses_both_rankings_with_rrf(small_index):
    result = Retriever(small_index, rrf_k=60).search("cold battery preconditioning", "hybrid", k=5)
    top = result.hits[0]
    expected = sum(1 / (60 + r) for r in (top.bm25_rank, top.dense_rank) if r is not None)
    assert top.score == pytest.approx(expected)
    assert result.doc_ids == list(dict.fromkeys(h.chunk.doc_id for h in result.hits))


def test_search_validates_input(small_index):
    retriever = Retriever(small_index)
    with pytest.raises(ValueError):
        retriever.search("   ", "hybrid")
    with pytest.raises(ValueError):
        retriever.search("battery", "magic")  # type: ignore[arg-type]
    assert len(retriever.search("battery", "hybrid", k=500).hits) <= len(small_index.chunks)


def test_index_round_trip_and_stale_detection(kb_dir, tmp_path):
    embedder = HashingEmbedder(128)
    index, _ = build_index(kb_dir, embedder, max_words=60, overlap=10)
    save_index(index, tmp_path / "idx")
    loaded = load_index(tmp_path / "idx", embedder)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in index.chunks]
    assert np.allclose(loaded.vectors, index.vectors)

    with pytest.raises(IndexError_, match="built with"):
        load_index(tmp_path / "idx", HashingEmbedder(256))
    chunks_file = tmp_path / "idx" / "chunks.jsonl"
    chunks_file.write_text(chunks_file.read_text(encoding="utf-8").replace("cold", "warm"), encoding="utf-8")
    with pytest.raises(IndexError_, match="does not match"):
        load_index(tmp_path / "idx", embedder)
    with pytest.raises(IndexError_, match="missing"):
        load_index(tmp_path / "nothing", embedder)
