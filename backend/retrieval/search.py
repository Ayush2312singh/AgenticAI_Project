"""Search a repository: keyword, semantic or both merged."""

from pathlib import Path
from typing import Literal

from backend.database import db
from backend.retrieval import embeddings, vector_store
from backend.retrieval.hybrid import reciprocal_rank_fusion

SEARCH_CANDIDATES = 50  # how many results each method contributes before merging
Mode = Literal["hybrid", "keyword", "semantic"]


class SemanticNotReady(Exception):
    """Semantic search was requested, but the embeddings are not finished."""


def search(db_path: Path, chroma_dir: Path, repo_id: str, question: str, limit: int, mode: Mode = "hybrid") -> dict:
    note = None
    semantic: list[tuple[int, float]] = []
    if mode != "keyword":
        status = db.get_embedding_status(db_path, repo_id)
        state = status["status"] if status else "none"
        if state == "done":
            vector = embeddings.get_embedder().embed_query(question)
            semantic = vector_store.search_vectors(chroma_dir, repo_id, vector, SEARCH_CANDIDATES)
        elif mode == "semantic":
            raise SemanticNotReady(f"Semantic search is not ready (embedding status: {state})")
        else:
            note = f"Semantic search is not ready (embedding status: {state}); showing keyword results"

    keyword_rows = [] if mode == "semantic" else db.search_chunks(db_path, repo_id, question, SEARCH_CANDIDATES)
    if not semantic and mode != "semantic":
        return {
            "query": question, "mode_requested": mode, "mode_used": "keyword", "note": note,
            "results": [{**row, "found_by": ["keyword"]} for row in keyword_rows[:limit]],
        }

    keyword_ids = [row["chunk_id"] for row in keyword_rows]
    distances = dict(semantic)
    fused = reciprocal_rank_fusion([keyword_ids, [chunk_id for chunk_id, _ in semantic]])[:limit]
    chunks = db.get_chunks_by_ids(db_path, repo_id, [chunk_id for chunk_id, _ in fused])
    results = []
    for chunk_id, score in fused:
        found_by = (["keyword"] if chunk_id in keyword_ids else []) + (["semantic"] if chunk_id in distances else [])
        results.append({**chunks[chunk_id], "score": round(score, 4), "found_by": found_by,
                        "semantic_distance": distances.get(chunk_id)})
    return {
        "query": question, "mode_requested": mode, "mode_used": "semantic" if mode == "semantic" else "hybrid",
        "note": note, "results": results,
    }
