"""Document agent internals: PDF -> page-tagged chunks -> embeddings -> vector search (FR-05)."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

DIM = 512
_st_model = None


def _hash_embed(text: str) -> np.ndarray:
    """Dependency-free hashing embedder (unigrams + bigrams). Swap for sentence-transformers when installed."""
    v = np.zeros(DIM, dtype=np.float32)
    toks = re.findall(r"[a-z0-9]+", text.lower())
    grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    for g in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0 if (h >> 9) & 1 else -1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def embed(texts: list[str]) -> list[list[float]]:
    global _st_model
    try:  # optional, better multilingual embeddings
        if _st_model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore
            _st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        return [list(map(float, e)) for e in _st_model.encode(texts, normalize_embeddings=True)]
    except Exception:
        _st_model = False if _st_model is None else _st_model
        return [list(map(float, _hash_embed(t))) for t in texts]


def pdf_chunks(path: str | Path, max_chars: int = 900, overlap: int = 120) -> list[dict]:
    import fitz  # PyMuPDF

    out = []
    with fitz.open(str(path)) as doc:
        for pno, page in enumerate(doc, start=1):
            text = re.sub(r"[ \t]+", " ", page.get_text("text")).strip()
            if not text:
                continue
            section = text.split("\n", 1)[0][:80]
            start = 0
            while start < len(text):
                piece = text[start:start + max_chars]
                out.append({"page": pno, "section": section, "text": piece})
                if start + max_chars >= len(text):
                    break
                start += max_chars - overlap
    return out


def search(wh, query: str, k: int = 4, doc_id: str | None = None) -> list[dict]:
    df = wh.df("SELECT chunk_id, doc_id, page, section, text, embedding FROM doc_chunk"
               + (" WHERE doc_id = ?" if doc_id else ""), [doc_id] if doc_id else [])
    if df.empty:
        return []
    q = np.asarray(embed([query])[0], dtype=np.float32)
    mat = np.vstack([np.asarray(e, dtype=np.float32) for e in df["embedding"]])
    if mat.shape[1] != q.shape[0]:
        return []
    scores = mat @ q
    idx = np.argsort(-scores)[:k]
    return [{**df.iloc[i][["chunk_id", "doc_id", "page", "section", "text"]].to_dict(), "score": float(scores[i])} for i in idx]
