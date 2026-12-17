"""Safely extract an untrusted ZIP file."""

import shutil
import stat
import zipfile
import zlib
from pathlib import Path

MAX_FILES = 5_000
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_TOTAL_BYTES = 200 * 1024 * 1024  # 200 MB in total

IGNORED_FOLDERS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
SECRET_SUFFIXES = (".pem", ".key")
SECRET_NAMES = {".env", "id_rsa", "id_ed25519"}
WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {
    f"{port}{number}" for port in ("com", "lpt") for number in range(1, 10)
}


class UnsafeZipError(Exception):
    """The ZIP file is dangerous, broken or too large."""


def _split_safe_path(name: str) -> list[str]:
    """Split a path from the ZIP into parts, rejecting anything suspicious."""
    parts = name.split("/")
    for part in parts:
        # "..", names ending in a dot or space, drive letters and backslashes
        # can all make Windows write somewhere unexpected.
        if not part or part != part.rstrip(". ") or ":" in part or "\\" in part or "\0" in part:
            raise UnsafeZipError(f"Unsafe path in ZIP: {name!r}")
    return parts


def _skip_reason(info: zipfile.ZipInfo, parts: list[str], max_file_bytes: int) -> str | None:
    """Return why a file should be skipped, or None to keep it."""
    lowered = [part.lower() for part in parts]
    filename = lowered[-1]
    if any(folder in IGNORED_FOLDERS for folder in lowered[:-1]):
        return "ignored folder"
    if stat.S_ISLNK(info.external_attr >> 16):
        return "symbolic link"
    is_env = filename.startswith(".env.") and filename != ".env.example"
    if is_env or filename in SECRET_NAMES or filename.endswith(SECRET_SUFFIXES):
        return "possible secret"
    if any(part.split(".")[0] in WINDOWS_RESERVED for part in lowered):
        return "name reserved by Windows"
    if info.file_size > max_file_bytes:
        return "file too large"
    return None


def extract_zip(
    zip_path: Path,
    destination: Path,
    *,
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> tuple[list[str], dict[str, str]]:
    """Extract zip_path into a new folder.

    Returns (extracted file names, {skipped file name: reason}).
    """
    # Fails if the folder exists, so the cleanup below never deletes old data.
    destination.mkdir(parents=True, exist_ok=False)
    extracted: list[str] = []
    skipped: dict[str, str] = {}
    total_bytes = 0

    try:
        with zipfile.ZipFile(zip_path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                parts = _split_safe_path(info.filename)
                reason = _skip_reason(info, parts, max_file_bytes)
                if reason:
                    skipped[info.filename] = reason
                    continue
                if info.flag_bits & 0x1:
                    raise UnsafeZipError("Password-protected ZIP files are not supported")

                total_bytes += info.file_size
                if len(extracted) >= max_files:
                    raise UnsafeZipError("Too many files in ZIP")
                if total_bytes > max_total_bytes:
                    raise UnsafeZipError("ZIP is too large when extracted")

                target = destination.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                # "xb" refuses to overwrite a file that was already written.
                with archive.open(info) as source, open(target, "xb") as output:
                    shutil.copyfileobj(source, output)
                extracted.append(info.filename)
    except UnsafeZipError:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, OSError) as error:
        shutil.rmtree(destination, ignore_errors=True)
        raise UnsafeZipError(f"Could not extract ZIP: {error}") from error

    return extracted, skipped
