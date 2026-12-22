"""Background job: embed all chunks of a repository and store the vectors."""

from pathlib import Path

from backend.database import db
from backend.retrieval import embeddings, vector_store

BATCH_SIZE = 32


def embed_repository(db_path: Path, chroma_dir: Path, repo_id: str) -> None:
    """Never raises: any problem is saved as status "failed" so search can fall back to keywords."""
    try:
        embedder = embeddings.get_embedder()
        total = db.count_chunks(db_path, repo_id)
        db.set_embedding_status(db_path, repo_id, "running", model=embedder.model_name, total=total, done=0)
        vector_store.reset_collection(chroma_dir, repo_id)

        done, after_id = 0, 0
        while batch := db.list_chunks_after(db_path, repo_id, after_id, BATCH_SIZE):
            texts = [embeddings.chunk_to_text(c["file_path"], c["kind"], c["name"], c["content"]) for c in batch]
            vector_store.add_vectors(chroma_dir, repo_id, [c["chunk_id"] for c in batch], embedder.embed_documents(texts))
            done += len(batch)
            after_id = batch[-1]["chunk_id"]
            db.set_embedding_status(db_path, repo_id, "running", done=done)
        db.set_embedding_status(db_path, repo_id, "done", done=done)
    except Exception as error:
        db.set_embedding_status(db_path, repo_id, "failed", error=f"{type(error).__name__}: {error}"[:300])
