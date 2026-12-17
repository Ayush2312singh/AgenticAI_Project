import io
import zipfile

import httpx2
import pytest

from backend.ingestion.github import (
    GitHubError,
    download_github_zip,
    parse_github_url,
    validate_branch,
)


def make_zip_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("repo-abc123/main.py", "x = 1")
    return buffer.getvalue()


def make_client(handler):
    return httpx2.Client(transport=httpx2.MockTransport(handler))


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/octocat/Hello-World",
        "https://github.com/octocat/Hello-World/",
        "https://github.com/octocat/Hello-World.git",
        "  https://github.com/octocat/Hello-World  ",
    ],
)
def test_parse_valid_urls(url):
    assert parse_github_url(url) == ("octocat", "Hello-World")


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/octocat/Hello-World",
        "https://github.com.evil.com/octocat/Hello-World",
        "https://evil.com/github.com/octocat/Hello-World",
        "https://user@github.com/octocat/Hello-World",
        "https://github.com:8080/octocat/Hello-World",
        "https://github.com/octocat",
        "https://github.com/octocat/Hello-World/tree/main",
        "https://github.com/octocat/..",
        "file:///etc/passwd",
        "not a url",
    ],
)
def test_parse_rejects_bad_urls(url):
    with pytest.raises(GitHubError):
        parse_github_url(url)


def test_validate_branch():
    assert validate_branch(None) is None
    assert validate_branch("") is None
    assert validate_branch("feature/login") == "feature/login"
    for bad in ["../x", "a b", "/main", "main/", "x;rm"]:
        with pytest.raises(GitHubError):
            validate_branch(bad)


def test_download_follows_github_redirect(tmp_path):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.url.host == "api.github.com":
            return httpx2.Response(302, headers={"location": "https://codeload.github.com/x/y/legacy.zip/abc"})
        return httpx2.Response(200, content=make_zip_bytes())

    target = tmp_path / "repo.zip"
    download_github_zip("octocat", "Hello-World", "dev", target, client=make_client(handler))
    assert seen[0] == "https://api.github.com/repos/octocat/Hello-World/zipball/dev"
    assert zipfile.is_zipfile(target)


def test_download_refuses_redirect_to_other_host(tmp_path):
    def handler(request):
        return httpx2.Response(302, headers={"location": "https://evil.com/steal"})

    with pytest.raises(GitHubError) as error:
        download_github_zip("a", "b", None, tmp_path / "r.zip", client=make_client(handler))
    assert error.value.status_code == 502


@pytest.mark.parametrize("status, expected", [(404, 404), (403, 429), (500, 502)])
def test_download_error_statuses(tmp_path, status, expected):
    def handler(request):
        return httpx2.Response(status)

    with pytest.raises(GitHubError) as error:
        download_github_zip("a", "b", None, tmp_path / "r.zip", client=make_client(handler))
    assert error.value.status_code == expected


def test_download_stops_when_too_large(tmp_path):
    def handler(request):
        if request.url.host == "api.github.com":
            return httpx2.Response(302, headers={"location": "https://codeload.github.com/x"})
        return httpx2.Response(200, content=b"x" * 1000)

    with pytest.raises(GitHubError) as error:
        download_github_zip("a", "b", None, tmp_path / "r.zip", client=make_client(handler), max_bytes=100)
    assert error.value.status_code == 413
