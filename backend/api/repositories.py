"""Endpoints for uploading repositories."""

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.ingestion.zip_extractor import UnsafeZipError, extract_zip

router = APIRouter(prefix="/repositories", tags=["repositories"])

# Uploaded ZIPs and extracted repositories are stored here (ignored by Git).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


@router.post("/upload")
def upload_repository(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip file")

    repo_id = uuid.uuid4().hex  # random name, so user input never becomes a folder name
    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_zip = uploads_dir / f"{repo_id}.zip"

    try:
        size = 0
        with open(saved_zip, "wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="ZIP file is too large")
                output.write(chunk)

        try:
            extracted, skipped = extract_zip(saved_zip, DATA_DIR / "repos" / repo_id)
        except UnsafeZipError as error:
            raise HTTPException(status_code=400, detail=str(error))
    finally:
        saved_zip.unlink(missing_ok=True)  # the original ZIP is not kept

    reasons: dict[str, int] = {}
    for reason in skipped.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "repo_id": repo_id,
        "files_extracted": len(extracted),
        "files_skipped": len(skipped),
        "skipped_reasons": reasons,
    }
