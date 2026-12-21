"""Document parsing, normalisation, chunking, duplicate prevention and injection screening.

Knowledge-base files are Markdown with a YAML front matter block. Their text is treated
as untrusted data: it is normalised, and any chunk that contains instruction-like text
aimed at an AI system is quarantined (kept out of the index and reported), so a
poisoned document cannot steer the assistant.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
REQUIRED_FIELDS = ("id", "title", "topic")
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,80}$")

# Text that addresses a language model instead of a human reader.
INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)\b",
        r"\bdisregard (all |any )?(the )?(previous|prior|above|system) (instructions|rules|prompts?)\b",
        r"\b(reveal|print|show|repeat) (your|the) (system )?prompt\b",
        r"\byou are now\b",
        r"\bnew instructions?:",
        r"<\s*/?\s*(system|assistant|instruction)s?\s*>",
        # A role prefix at the start of a line or sentence ("SYSTEM: ..."). Chunking joins lines, so the
        # pattern also matches after sentence punctuation.
        r"(?:^|[.!?]\s+)(system|assistant)\s*:",
    )
]


class DocumentError(ValueError):
    """A knowledge-base file is malformed."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    topic: str
    text: str
    path: str
    references: tuple[str, ...] = ()
    sha256: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    topic: str
    text: str
    source: str
    position: int
    content_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    duplicates: list[str] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """NFKC normalisation, invisible-character removal and whitespace cleanup, keeping paragraphs."""
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_document(path: Path, root: Path | None = None) -> Document:
    raw = path.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(raw)
    if not match:
        raise DocumentError(f"{path.name}: missing YAML front matter")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise DocumentError(f"{path.name}: invalid front matter ({exc})") from exc
    if not isinstance(meta, dict):
        raise DocumentError(f"{path.name}: front matter must be a mapping")
    missing = [f for f in REQUIRED_FIELDS if not meta.get(f)]
    if missing:
        raise DocumentError(f"{path.name}: missing field(s) {', '.join(missing)}")
    doc_id = str(meta["id"])
    if not ID_PATTERN.match(doc_id):
        raise DocumentError(f"{path.name}: invalid id {doc_id!r}")
    body = normalize_text(raw[match.end() :])
    if not body:
        raise DocumentError(f"{path.name}: empty body")
    relative = path.relative_to(root).as_posix() if root else path.name
    return Document(
        id=doc_id,
        title=normalize_text(str(meta["title"])),
        topic=str(meta["topic"]),
        text=body,
        path=relative,
        references=tuple(str(r) for r in meta.get("references") or ()),
        sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "section"


def _sections(doc: Document) -> list[tuple[str, str]]:
    """Split on level-2 headings; the text before the first heading is the introduction."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in doc.text.split("\n"):
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)
    return [(name, "\n".join(lines).strip()) for name, lines in sections if "\n".join(lines).strip()]


def _windows(paragraphs: list[str], max_words: int, overlap: int) -> list[str]:
    """Pack paragraphs into windows of at most max_words; split oversized paragraphs by words."""
    words_in = [p.split() for p in paragraphs]
    flat: list[list[str]] = []
    for words in words_in:
        if len(words) <= max_words:
            flat.append(words)
            continue
        step = max(1, max_words - overlap)
        flat.extend(words[i : i + max_words] for i in range(0, len(words), step) if words[i : i + max_words])
    windows: list[list[str]] = []
    current: list[str] = []
    for words in flat:
        if current and len(current) + len(words) > max_words:
            windows.append(current)
            tail = current[-overlap:] if overlap else []
            # Carry the overlap only if the next window still fits within max_words.
            current = tail if len(tail) + len(words) <= max_words else []
        current = current + words
    if current:
        windows.append(current)
    return [" ".join(w) for w in windows]


def chunk_document(doc: Document, max_words: int = 180, overlap: int = 30) -> list[Chunk]:
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    chunks: list[Chunk] = []
    for section, body in _sections(doc):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        for i, window in enumerate(_windows(paragraphs, max_words, overlap)):
            suffix = f"-{i + 1}" if i else ""
            text = window.replace("**", "")
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.id}#{_slug(section)}{suffix}",
                    doc_id=doc.id,
                    title=doc.title,
                    section=section,
                    topic=doc.topic,
                    text=text,
                    source=doc.path,
                    position=len(chunks),
                    content_hash=hashlib.sha256(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest(),
                )
            )
    return chunks


def injection_findings(text: str) -> list[str]:
    return [p.pattern for p in INJECTION_PATTERNS if any(p.search(line) for line in text.split("\n"))]


def load_corpus(
    directory: Path, max_words: int = 180, overlap: int = 30
) -> tuple[list[Document], list[Chunk], IngestReport]:
    """Parse every Markdown file, chunk it, drop duplicate chunks and quarantine injection attempts."""
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise DocumentError(f"no Markdown documents in {directory}")
    report = IngestReport()
    documents: list[Document] = []
    seen_ids: set[str] = set()
    for path in paths:
        doc = parse_document(path, directory)
        if doc.id in seen_ids:
            raise DocumentError(f"duplicate document id {doc.id!r} in {path.name}")
        seen_ids.add(doc.id)
        documents.append(doc)

    chunks: list[Chunk] = []
    seen_hashes: dict[str, str] = {}
    for doc in documents:
        for chunk in chunk_document(doc, max_words, overlap):
            findings = injection_findings(chunk.text)
            if findings:
                report.quarantined.append({"chunk_id": chunk.chunk_id, "patterns": findings})
                continue
            if chunk.content_hash in seen_hashes:
                report.duplicates.append(f"{chunk.chunk_id} duplicates {seen_hashes[chunk.content_hash]}")
                continue
            seen_hashes[chunk.content_hash] = chunk.chunk_id
            chunks.append(chunk)
    report.documents = len(documents)
    report.chunks = len(chunks)
    return documents, chunks, report
