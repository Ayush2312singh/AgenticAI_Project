"""Turn text into vectors: lists of numbers where similar meanings end up close together."""

import os
import threading
from typing import Protocol

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"  # small (about 130 MB), runs on a normal CPU, MIT license
# bge models work best when a search question starts with this sentence (documents get no prefix).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL)
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        # Loaded on first use only: importing it is slow, and the first run downloads the model.
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            texts, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        prompt = QUERY_PREFIX if "bge" in self.model_name.lower() else None
        vector = self._load().encode(text, prompt=prompt, show_progress_bar=False, normalize_embeddings=True)
        return vector.tolist()


_embedder: SentenceTransformerEmbedder | None = None


def get_embedder() -> Embedder:
    """One shared embedder, so the model is loaded only once."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformerEmbedder()
    return _embedder


def chunk_to_text(file_path: str, kind: str, name: str | None, content: str) -> str:
    """The text we embed: the code plus where it lives, which helps match questions about it."""
    label = f"{kind} {name}" if name else kind
    return f"{file_path}\n{label}\n{content}"
