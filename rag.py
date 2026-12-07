"""Reusable policy chunking and ChromaDB cosine-similarity retrieval (Part D)."""

import glob
import os
import chromadb
from chromadb.utils import embedding_functions

POLICIES_DIR = os.path.join("data", "policies")


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character windows while start + overlap < len(text)."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


class PolicyStore:
    """In-memory ChromaDB store for Tata Play policy chunks using all-MiniLM-L6-v2."""

    def __init__(
        self,
        policies_dir: str = POLICIES_DIR,
        chunk_size: int = 400,
        overlap: int = 60,
        collection_name: str = "tataplay_policies",
    ) -> None:
        self.client = chromadb.Client()
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        # Ensure fresh in-memory collection for repeated builds
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        ids, docs, metas = [], [], []
        self.chunk_counts: dict[str, int] = {}
        for path in sorted(glob.glob(os.path.join(policies_dir, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                raw_text = f.read().strip()
            pieces = chunk_text(raw_text, size=chunk_size, overlap=overlap)
            self.chunk_counts[fname] = len(pieces)
            for idx, piece in enumerate(pieces):
                ids.append(f"{fname}__chunk_{idx}")
                docs.append(piece)
                metas.append({"source": fname, "chunk": idx})

        self.collection.add(ids=ids, documents=docs, metadatas=metas)
        self.total_chunks = len(ids)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """Return top-k chunks with keys: source, similarity, text, chunk."""
        res = self.collection.query(query_texts=[query], n_results=k)
        out = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append({
                "source": meta["source"],
                "chunk": meta["chunk"],
                "similarity": float(1.0 - dist),
                "text": doc,
            })
        return out
