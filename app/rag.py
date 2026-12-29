"""Chunking, embeddings, ChromaDB storage, semantic retrieval."""
import re
import chromadb
from .core import DATA

STOP = set("a an the is are was of to in on for and or what how can does do i my our company companys policy customer after within with be it me about days day".split())

def words(t):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP}

def chunks():
    out = []
    for f in sorted((DATA / "Knowledge_Base").glob("*.txt")):
        text = f.read_text()
        if "Catalog" in f.stem:
            parts = [l.strip() for l in text.splitlines() if l.strip()]
        else:
            parts = [s.strip() for s in re.split(r"(?<=\.)\s+", " ".join(text.split())) if s]
        out += [{"source": f.name, "chunk": i + 1, "text": p} for i, p in enumerate(parts)]
    return out

class Store:
    def __init__(self):
        self.items = chunks()
        docs = [f"{c['source'][:-4].replace('_', ' ')}: {c['text']}" for c in self.items]
        try:  # all-MiniLM-L6-v2, downloaded on first run
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            ef = DefaultEmbeddingFunction(); vectors = ef(docs)
            self.embed, self.kind = ef, "MiniLM"
        except Exception:  # offline fallback
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(ngram_range=(1, 2)).fit(docs)
            self.embed, self.kind = (lambda x: v.transform(x).toarray().tolist()), "TF-IDF"
            vectors = self.embed(docs)
        client = chromadb.EphemeralClient()
        self.col = client.get_or_create_collection("policies", metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self.col.upsert(ids=[str(i) for i in range(len(docs))], embeddings=vectors, documents=docs)

    def search(self, query, k=4):
        res = self.col.query(query_embeddings=self.embed([query]), n_results=len(self.items))
        q = words(query)
        ranked = []
        for i, dist in zip(res["ids"][0], res["distances"][0]):
            c = self.items[int(i)]
            overlap = len(q & words(c["source"].replace("_", " ") + " " + c["text"]))
            if overlap:  # no shared term = not treated as support
                ranked.append((1 - dist + 0.15 * overlap, c))
        return [c for _, c in sorted(ranked, key=lambda x: -x[0])[:k]]
