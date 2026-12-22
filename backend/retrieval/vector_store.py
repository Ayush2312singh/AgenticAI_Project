"""Store and search vectors with ChromaDB. Each repository gets its own collection."""

import re
from pathlib import Path

import chromadb

SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,100}$")


def _client(chroma_dir: Path) -> chromadb.ClientAPI:
    # Telemetry is switched off, so nothing is sent from your computer.
    return chromadb.PersistentClient(path=str(chroma_dir), settings=chromadb.Settings(anonymized_telemetry=False))


def _collection_name(repo_id: str) -> str:
    if not SAFE_ID.match(repo_id):
        raise ValueError("Invalid repository id")
    return f"repo_{repo_id}"


def _create(client, repo_id: str):
    # "cosine" compares the direction of two vectors, which suits text embeddings.
    return client.get_or_create_collection(
        _collection_name(repo_id), embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )


def reset_collection(chroma_dir: Path, repo_id: str) -> None:
    """Start with an empty collection for this repository."""
    client = _client(chroma_dir)
    name = _collection_name(repo_id)
    if name in {collection.name for collection in client.list_collections()}:
        client.delete_collection(name)
    _create(client, repo_id)


def add_vectors(chroma_dir: Path, repo_id: str, ids: list[int], vectors: list[list[float]]) -> None:
    _create(_client(chroma_dir), repo_id).add(ids=[str(i) for i in ids], embeddings=vectors)


def search_vectors(chroma_dir: Path, repo_id: str, vector: list[float], limit: int) -> list[tuple[int, float]]:
    """Return (chunk id, distance) pairs, closest first. Distance 0 means identical direction."""
    client = _client(chroma_dir)
    name = _collection_name(repo_id)
    if name not in {collection.name for collection in client.list_collections()}:
        return []
    collection = client.get_collection(name, embedding_function=None)
    if collection.count() == 0:
        return []
    result = collection.query(query_embeddings=[vector], n_results=limit)
    return [(int(i), round(d, 4)) for i, d in zip(result["ids"][0], result["distances"][0])]
