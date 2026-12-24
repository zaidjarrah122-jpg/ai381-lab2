"""Tiny retriever over llm/docs/ (English and Arabic), with BM25 scoring.

No vector database: the knowledge base is a handful of Markdown files, so
keyword search is fast, explainable and good enough. Each document is split
into chunks on '## ' headings; a chunk is what the agent puts in the prompt.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent / "docs"

_TOKEN = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
_EN_STOP = set("a an the is are was of to in on for and or what how much does do i my me can with per by it".split())
_AR_STOP = set("في من على عن ما ماذا كم هل هي هو أن إلى الى مع".split())


def _normalize_ar(word: str) -> str:
    word = _ARABIC_DIACRITICS.sub("", word)
    word = re.sub("[إأآا]", "ا", word).replace("ة", "ه").replace("ى", "ي")
    if word.startswith("ال") and len(word) > 4:   # very light stemming: drop the article
        word = word[2:]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        word = _normalize_ar(raw)
        if word and word not in _EN_STOP and word not in _AR_STOP:
            tokens.append(word)
    return tokens


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str
    score: float = 0.0

    def as_source(self) -> dict:
        return {"doc_id": self.doc_id, "title": self.title, "score": round(self.score, 3)}


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        parts = re.split(r"\n(?=## )", text)
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            title = part.splitlines()[0].lstrip("# ").strip()
            chunks.append(Chunk(doc_id=f"{path.stem}#{i}", title=title, text=part))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.text) for c in self.chunks]
        self.avg_len = sum(map(len, self.doc_tokens)) / max(len(self.doc_tokens), 1)
        df = Counter(t for toks in self.doc_tokens for t in set(toks))
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        q = tokenize(query)
        results = []
        for chunk, toks in zip(self.chunks, self.doc_tokens):
            tf = Counter(toks)
            score = 0.0
            for term in q:
                if term in tf:
                    f = tf[term]
                    score += self.idf[term] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len)
                    )
            if score > 0:
                results.append(Chunk(chunk.doc_id, chunk.title, chunk.text, score))
        results.sort(key=lambda c: c.score, reverse=True)
        return results[:k]
