import json
import re
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import load_chunks

INDEX_DIR = Path(__file__).parent.parent / "index"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
STOPWORDS = set("a an the is are of to in on for and or my i do does what how can if it be".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9₹]+", text.lower()) if w not in STOPWORDS]


@lru_cache
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL_NAME)


def embed(texts):
    vectors = np.array(list(embedder().embed(texts)), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


def build_index():
    INDEX_DIR.mkdir(exist_ok=True)
    chunks = load_chunks()
    vectors = embed([c["text"] for c in chunks])

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(INDEX_DIR / "vectors.faiss"))
    #(INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks")


class Retriever:
    def __init__(self, mode="hybrid"):
        if not (INDEX_DIR / "vectors.faiss").exists():
            build_index()
        self.mode = mode
        #self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text())
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(INDEX_DIR / "vectors.faiss"))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, query, top_k=5):
        rankings = []

        if self.mode in ("vector", "hybrid"):
            _, ids = self.index.search(embed([query]), 15)
            rankings.append(ids[0])

        if self.mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(tokenize(query))
            rankings.append(np.argsort(scores)[::-1][:15])

        # reciprocal rank fusion
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank)

        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [self.chunks[i] for i in best]


if __name__ == "__main__":
    build_index()
