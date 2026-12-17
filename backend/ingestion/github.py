"""Download public GitHub repositories as ZIP files."""

import re
from pathlib import Path
from urllib.parse import urlparse

import httpx2

API_URL = "https://api.github.com"
DOWNLOAD_HOST = "codeload.github.com"  # GitHub redirects ZIP downloads here
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024  # 100 MB

OWNER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")
REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
BRANCH_PATTERN = re.compile(r"^[A-Za-z0-9._/-]{1,100}$")


class GitHubError(Exception):
    """A GitHub URL or download problem, with the HTTP status to return."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def parse_github_url(url: str) -> tuple[str, str]:
    """Return (owner, repo) from https://github.com/owner/repo, or raise GitHubError."""
    parsed = urlparse(url.strip())
    # Comparing the whole netloc also rejects logins, ports and look-alike hosts.
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise GitHubError("Use a URL like https://github.com/owner/repo")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise GitHubError("Use a URL like https://github.com/owner/repo")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    if not OWNER_PATTERN.match(owner) or not REPO_PATTERN.match(repo) or set(repo) <= {"."}:
        raise GitHubError("That does not look like a valid GitHub owner/repository")
    return owner, repo


def validate_branch(branch: str | None) -> str | None:
    if branch is None or branch == "":
        return None
    if not BRANCH_PATTERN.match(branch) or ".." in branch or branch.startswith("/") or branch.endswith("/"):
        raise GitHubError("Invalid branch name")
    return branch


def download_github_zip(
    owner: str,
    repo: str,
    branch: str | None,
    destination: Path,
    *,
    client: httpx2.Client | None = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> None:
    """Download a public repository as a ZIP file saved at destination."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "agentic-dev-assistant"}
    path = f"/repos/{owner}/{repo}/zipball" + (f"/{branch}" if branch else "")
    own_client = client is None
    client = client or httpx2.Client(timeout=30)
    try:
        # We never fetch a URL typed by the user: this address is built by us.
        first = client.get(API_URL + path, headers=headers, follow_redirects=False)
        if first.status_code == 404:
            raise GitHubError("Repository or branch not found (private repositories are not supported yet)", 404)
        if first.status_code in (403, 429):
            raise GitHubError("GitHub rate limit reached. Please try again later", 429)
        if first.status_code not in (301, 302, 303, 307, 308):
            raise GitHubError(f"Unexpected answer from GitHub ({first.status_code})", 502)

        location = urlparse(first.headers.get("location", ""))
        if location.scheme != "https" or location.hostname != DOWNLOAD_HOST:
            raise GitHubError("GitHub sent us to an unexpected address", 502)

        with client.stream("GET", location.geturl(), headers=headers) as response:
            if response.status_code != 200:
                raise GitHubError(f"Download failed ({response.status_code})", 502)
            size = 0
            with open(destination, "wb") as output:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise GitHubError("Repository is too large", 413)
                    output.write(chunk)
    except httpx2.TimeoutException:
        raise GitHubError("GitHub took too long to respond", 504)
    except httpx2.HTTPError:
        raise GitHubError("Could not reach GitHub", 502)
    finally:
        if own_client:
            client.close()
