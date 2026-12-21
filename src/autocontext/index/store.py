"""The knowledge index: chunks, BM25 statistics and a FAISS inner-product index over normalised
embeddings (inner product = cosine similarity). Built once and saved to data/index/."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from autocontext.index.bm25 import BM25
from autocontext.index.embeddings import Embedder
from autocontext.index.text import chunk_search_text
from autocontext.ingest.documents import Chunk, Document, IngestReport, load_corpus

MANIFEST = "manifest.json"
CHUNKS = "chunks.jsonl"
VECTORS = "embeddings.npy"


class IndexError_(RuntimeError):
    """The saved index is missing, stale or was built with a different embedding model."""


@dataclass
class KnowledgeIndex:
    chunks: list[Chunk]
    documents: dict[str, dict]
    vectors: np.ndarray
    embedder: Embedder
    bm25: BM25
    faiss_index: faiss.Index
    manifest: dict

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Chunk],
        documents: dict[str, dict],
        vectors: np.ndarray,
        embedder: Embedder,
        manifest: dict,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> KnowledgeIndex:
        if len(chunks) != len(vectors):
            raise IndexError_("chunk and vector counts differ")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        bm25 = BM25([chunk_search_text(c.title, c.section, c.text) for c in chunks], k1=k1, b=b)
        return cls(chunks, documents, vectors, embedder, bm25, index, manifest)

    def dense_search(self, query_vector: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
        scores, ids = self.faiss_index.search(query_vector.reshape(1, -1).astype(np.float32), depth)
        keep = ids[0] >= 0
        return ids[0][keep], scores[0][keep]


def corpus_hash(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text.encode())
    return h.hexdigest()


def _doc_meta(doc: Document) -> dict:
    return {
        "id": doc.id,
        "title": doc.title,
        "topic": doc.topic,
        "path": doc.path,
        "references": list(doc.references),
        "sha256": doc.sha256,
    }


def build_index(
    kb_dir: Path, embedder: Embedder, max_words: int = 180, overlap: int = 30, k1: float = 1.5, b: float = 0.75
) -> tuple[KnowledgeIndex, IngestReport]:
    documents, chunks, report = load_corpus(kb_dir, max_words, overlap)
    vectors = embedder.embed([chunk_search_text(c.title, c.section, c.text) for c in chunks])
    manifest = {
        "embedding_model": embedder.name,
        "dimension": int(vectors.shape[1]),
        "documents": len(documents),
        "chunks": len(chunks),
        "corpus_sha256": corpus_hash(chunks),
        "chunking": {"max_words": max_words, "overlap_words": overlap},
        "quarantined": report.quarantined,
        "duplicates": report.duplicates,
    }
    docs = {d.id: _doc_meta(d) for d in documents}
    return KnowledgeIndex.from_chunks(chunks, docs, vectors, embedder, manifest, k1, b), report


def save_index(index: KnowledgeIndex, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / VECTORS, index.vectors.astype(np.float32))
    with (out_dir / CHUNKS).open("w", encoding="utf-8", newline="\n") as f:
        for c in index.chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    manifest = {**index.manifest, "documents_meta": index.documents}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_index(out_dir: Path, embedder: Embedder, k1: float = 1.5, b: float = 0.75) -> KnowledgeIndex:
    try:
        manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
        vectors = np.load(out_dir / VECTORS)
        lines = (out_dir / CHUNKS).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise IndexError_(f"index files missing in {out_dir}; run `autocontext build-index`") from exc
    if manifest.get("embedding_model") != embedder.name:
        raise IndexError_(
            f"index was built with {manifest.get('embedding_model')!r}, not {embedder.name!r}; rebuild it"
        )
    chunks = [Chunk(**json.loads(line)) for line in lines if line.strip()]
    if corpus_hash(chunks) != manifest.get("corpus_sha256"):
        raise IndexError_("chunks.jsonl does not match the manifest hash")
    documents = manifest.pop("documents_meta", {})
    return KnowledgeIndex.from_chunks(chunks, documents, vectors, embedder, manifest, k1, b)
