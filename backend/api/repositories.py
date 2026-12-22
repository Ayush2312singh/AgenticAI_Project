"""Endpoints for adding and browsing repositories."""

import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from backend.code_intelligence.indexer import index_repository
from backend.database import db
from backend.ingestion.github import (
    GitHubError,
    download_github_zip,
    parse_github_url,
    validate_branch,
)
from backend.ingestion.scanner import find_repo_root, scan_repository
from backend.ingestion.zip_extractor import UnsafeZipError, extract_zip
from backend.retrieval import embedding_job, embeddings, vector_store
from backend.retrieval.hybrid import reciprocal_rank_fusion

router = APIRouter(prefix="/repositories", tags=["repositories"])

# Uploaded ZIPs, extracted repositories and the database live here (ignored by Git).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
SEARCH_CANDIDATES = 50  # how many results each search method contributes before merging
RUNNING_JOB_TIMEOUT = timedelta(seconds=120)  # a "running" job that has not updated for this long is stuck


class GitHubRequest(BaseModel):
    url: str
    branch: str | None = None


def _db_path() -> Path:
    return DATA_DIR / "app.db"


def _chroma_dir() -> Path:
    return DATA_DIR / "chroma"


def _new_zip_path(repo_id: str) -> Path:
    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir / f"{repo_id}.zip"


def _extract_repository(
    saved_zip: Path, repo_id: str, source_type: str, source_name: str, background_tasks: BackgroundTasks
) -> dict:
    """Safely extract a saved ZIP, record it in the database and describe the result."""
    repo_dir = DATA_DIR / "repos" / repo_id
    try:
        _, skipped = extract_zip(saved_zip, repo_dir)
    except UnsafeZipError as error:
        raise HTTPException(status_code=400, detail=str(error))

    try:
        files = scan_repository(repo_dir)
        index = index_repository(find_repo_root(repo_dir), files)
        db.save_repository(
            _db_path(), repo_id, source_type, source_name, len(skipped), files,
            index.symbols, index.imports, index.chunks,
        )
    except Exception:
        shutil.rmtree(repo_dir, ignore_errors=True)  # do not leave a half-recorded repository
        raise

    # Embedding is slow, so it runs after the answer is sent. Keyword search works straight away.
    db.set_embedding_status(_db_path(), repo_id, "pending", total=len(index.chunks), done=0)
    background_tasks.add_task(embedding_job.embed_repository, _db_path(), _chroma_dir(), repo_id)

    languages: dict[str, int] = {}
    for file in files:
        languages[file.language] = languages.get(file.language, 0) + 1
    reasons: dict[str, int] = {}
    for reason in skipped.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "repo_id": repo_id,
        "files_extracted": len(files),
        "files_skipped": len(skipped),
        "skipped_reasons": reasons,
        "languages": dict(sorted(languages.items(), key=lambda item: -item[1])),
        "embedding_status": "pending",
        "code_index": {
            "files_parsed": index.files_parsed,
            "files_with_syntax_errors": index.files_with_syntax_errors,
            "files_failed": index.files_failed,
            "symbols": len(index.symbols),
            "imports": len(index.imports),
            "chunks": len(index.chunks),
        },
    }


@router.post("/upload")
def upload_repository(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip file")

    repo_id = uuid.uuid4().hex  # random name, so user input never becomes a folder name
    saved_zip = _new_zip_path(repo_id)
    try:
        size = 0
        with open(saved_zip, "wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="ZIP file is too large")
                output.write(chunk)
        return _extract_repository(saved_zip, repo_id, "zip", file.filename[:200], background_tasks)
    finally:
        saved_zip.unlink(missing_ok=True)  # the original ZIP is not kept


@router.post("/github")
def import_github_repository(request: GitHubRequest, background_tasks: BackgroundTasks):
    repo_id = uuid.uuid4().hex
    saved_zip = _new_zip_path(repo_id)
    try:
        owner, repo = parse_github_url(request.url)
        branch = validate_branch(request.branch)
        download_github_zip(owner, repo, branch, saved_zip)
        source_name = f"{owner}/{repo}" + (f"@{branch}" if branch else "")
        return _extract_repository(saved_zip, repo_id, "github", source_name, background_tasks)
    except GitHubError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error))
    finally:
        saved_zip.unlink(missing_ok=True)


@router.get("")
def list_repositories():
    return {"repositories": db.list_repositories(_db_path())}


@router.get("/{repo_id}")
def get_repository(repo_id: str):
    repository = db.get_repository(_db_path(), repo_id)
    if repository is None:
        raise HTTPException(status_code=404, detail="Repository not found")
    return repository


def _require_repository(repo_id: str) -> None:
    if db.get_repository(_db_path(), repo_id) is None:
        raise HTTPException(status_code=404, detail="Repository not found")


@router.get("/{repo_id}/files")
def list_repository_files(repo_id: str, language: str | None = None):
    _require_repository(repo_id)
    return {"files": db.list_files(_db_path(), repo_id, language)}


@router.get("/{repo_id}/symbols")
def list_repository_symbols(
    repo_id: str,
    kind: str | None = None,
    file: str | None = None,
    name: str | None = None,
    limit: int = Query(500, ge=1, le=5000),
):
    """Functions, classes and methods. kind can be function, method or class."""
    _require_repository(repo_id)
    return {"symbols": db.list_symbols(_db_path(), repo_id, kind, file, name, limit)}


@router.get("/{repo_id}/imports")
def list_repository_imports(
    repo_id: str,
    file: str | None = None,
    limit: int = Query(500, ge=1, le=5000),
):
    _require_repository(repo_id)
    return {"imports": db.list_imports(_db_path(), repo_id, file, limit)}


@router.get("/{repo_id}/embedding")
def get_embedding_status(repo_id: str):
    """Progress of the background job that prepares meaning-based (semantic) search."""
    _require_repository(repo_id)
    return db.get_embedding_status(_db_path(), repo_id) or {"status": "none"}


@router.post("/{repo_id}/embedding")
def restart_embedding(repo_id: str, background_tasks: BackgroundTasks):
    """Run embedding again, for example after a failure."""
    _require_repository(repo_id)
    current = db.get_embedding_status(_db_path(), repo_id)
    if current and current["status"] in ("pending", "running"):
        updated = datetime.fromisoformat(current["updated_at"])
        if datetime.now(timezone.utc) - updated < RUNNING_JOB_TIMEOUT:
            raise HTTPException(status_code=409, detail="Embedding is already in progress")
    total = db.count_chunks(_db_path(), repo_id)
    db.set_embedding_status(_db_path(), repo_id, "pending", total=total, done=0)
    background_tasks.add_task(embedding_job.embed_repository, _db_path(), _chroma_dir(), repo_id)
    return db.get_embedding_status(_db_path(), repo_id)


@router.get("/{repo_id}/search")
def search_repository(
    repo_id: str,
    q: str = Query(..., min_length=1, max_length=300),
    limit: int = Query(10, ge=1, le=50),
    mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
):
    """Find the code that best matches your question.

    keyword  = matches your words (fast, always available)
    semantic = matches your meaning (needs embeddings to be done)
    hybrid   = both, merged (falls back to keyword while embeddings are not ready)
    """
    _require_repository(repo_id)
    note = None
    semantic: list[tuple[int, float]] = []
    if mode != "keyword":
        status = db.get_embedding_status(_db_path(), repo_id)
        if status and status["status"] == "done":
            vector = embeddings.get_embedder().embed_query(q)
            semantic = vector_store.search_vectors(_chroma_dir(), repo_id, vector, SEARCH_CANDIDATES)
        elif mode == "semantic":
            raise HTTPException(status_code=409, detail=f"Semantic search is not ready (embedding status: {status['status'] if status else 'none'})")
        else:
            note = f"Semantic search is not ready (embedding status: {status['status'] if status else 'none'}); showing keyword results"

    keyword_rows = [] if mode == "semantic" else db.search_chunks(_db_path(), repo_id, q, SEARCH_CANDIDATES)
    if not semantic and mode != "semantic":
        return {"query": q, "mode_requested": mode, "mode_used": "keyword", "note": note,
                "results": [{**row, "found_by": ["keyword"]} for row in keyword_rows[:limit]]}

    keyword_ids = [row["chunk_id"] for row in keyword_rows]
    distances = dict(semantic)
    fused = reciprocal_rank_fusion([keyword_ids, [chunk_id for chunk_id, _ in semantic]])[:limit]
    chunks = db.get_chunks_by_ids(_db_path(), repo_id, [chunk_id for chunk_id, _ in fused])
    results = []
    for chunk_id, score in fused:
        found_by = (["keyword"] if chunk_id in keyword_ids else []) + (["semantic"] if chunk_id in distances else [])
        results.append({**chunks[chunk_id], "score": round(score, 4), "found_by": found_by,
                        "semantic_distance": distances.get(chunk_id)})
    return {"query": q, "mode_requested": mode, "mode_used": "semantic" if mode == "semantic" else "hybrid",
            "note": note, "results": results}
