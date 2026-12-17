"""Endpoints for adding repositories (ZIP upload or GitHub URL)."""

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.ingestion.github import (
    GitHubError,
    download_github_zip,
    parse_github_url,
    validate_branch,
)
from backend.ingestion.zip_extractor import UnsafeZipError, extract_zip

router = APIRouter(prefix="/repositories", tags=["repositories"])

# Uploaded ZIPs and extracted repositories are stored here (ignored by Git).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


class GitHubRequest(BaseModel):
    url: str
    branch: str | None = None


def _new_zip_path(repo_id: str) -> Path:
    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir / f"{repo_id}.zip"


def _extract_repository(saved_zip: Path, repo_id: str) -> dict:
    """Safely extract a saved ZIP and describe the result."""
    try:
        extracted, skipped = extract_zip(saved_zip, DATA_DIR / "repos" / repo_id)
    except UnsafeZipError as error:
        raise HTTPException(status_code=400, detail=str(error))

    reasons: dict[str, int] = {}
    for reason in skipped.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "repo_id": repo_id,
        "files_extracted": len(extracted),
        "files_skipped": len(skipped),
        "skipped_reasons": reasons,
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
        return _extract_repository(saved_zip, repo_id)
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
        return _extract_repository(saved_zip, repo_id)
    except GitHubError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error))
    finally:
        saved_zip.unlink(missing_ok=True)
