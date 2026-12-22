"""Endpoints for adding and browsing repositories."""

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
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

router = APIRouter(prefix="/repositories", tags=["repositories"])

# Uploaded ZIPs, extracted repositories and the database live here (ignored by Git).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


class GitHubRequest(BaseModel):
    url: str
    branch: str | None = None


def _db_path() -> Path:
    return DATA_DIR / "app.db"


def _new_zip_path(repo_id: str) -> Path:
    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir / f"{repo_id}.zip"


def _extract_repository(saved_zip: Path, repo_id: str, source_type: str, source_name: str) -> dict:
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
def upload_repository(file: UploadFile = File(...)):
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
        return _extract_repository(saved_zip, repo_id, "zip", file.filename[:200])
    finally:
        saved_zip.unlink(missing_ok=True)  # the original ZIP is not kept


@router.post("/github")
def import_github_repository(request: GitHubRequest):
    repo_id = uuid.uuid4().hex
    saved_zip = _new_zip_path(repo_id)
    try:
        owner, repo = parse_github_url(request.url)
        branch = validate_branch(request.branch)
        download_github_zip(owner, repo, branch, saved_zip)
        source_name = f"{owner}/{repo}" + (f"@{branch}" if branch else "")
        return _extract_repository(saved_zip, repo_id, "github", source_name)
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


@router.get("/{repo_id}/search")
def search_repository(repo_id: str, q: str = Query(..., min_length=1, max_length=300), limit: int = Query(10, ge=1, le=50)):
    """Keyword search: find the pieces of code that best match your words."""
    _require_repository(repo_id)
    return {"query": q, "results": db.search_chunks(_db_path(), repo_id, q, limit)}
