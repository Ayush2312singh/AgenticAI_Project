import stat
import zipfile

import pytest

from backend.ingestion.zip_extractor import UnsafeZipError, extract_zip


def make_zip(folder, files):
    """Create a small ZIP for a test. files = {name: text}."""
    path = folder / "test.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def test_extracts_normal_files(tmp_path):
    zip_path = make_zip(tmp_path, {"app/main.py": "print('hi')", ".env.example": "KEY="})
    extracted, skipped = extract_zip(zip_path, tmp_path / "out")
    assert extracted == ["app/main.py", ".env.example"]
    assert skipped == {}
    assert (tmp_path / "out" / "app" / "main.py").read_text() == "print('hi')"


@pytest.mark.parametrize("bad_name", ["../evil.py", "a/../../evil.py", "/evil.py", "C:/evil.py", ".env "])
def test_rejects_unsafe_paths(tmp_path, bad_name):
    zip_path = make_zip(tmp_path, {"good.py": "x = 1", bad_name: "bad"})
    with pytest.raises(UnsafeZipError):
        extract_zip(zip_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "evil.py").exists()


def test_skips_secrets_and_ignored_folders(tmp_path):
    zip_path = make_zip(tmp_path, {".env": "KEY=1", "node_modules/a.js": "x", "ok.py": "x"})
    extracted, skipped = extract_zip(zip_path, tmp_path / "out")
    assert extracted == ["ok.py"]
    assert skipped == {".env": "possible secret", "node_modules/a.js": "ignored folder"}
    assert not (tmp_path / "out" / ".env").exists()


def test_skips_symbolic_links(tmp_path):
    zip_path = tmp_path / "test.zip"
    link = zipfile.ZipInfo("link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(link, "../outside")
    _, skipped = extract_zip(zip_path, tmp_path / "out")
    assert skipped == {"link": "symbolic link"}


def test_skips_large_file(tmp_path):
    zip_path = make_zip(tmp_path, {"big.csv": "x" * 100, "ok.py": "x"})
    extracted, skipped = extract_zip(zip_path, tmp_path / "out", max_file_bytes=10)
    assert extracted == ["ok.py"]
    assert skipped == {"big.csv": "file too large"}


@pytest.mark.parametrize("limit", [{"max_files": 1}, {"max_total_bytes": 5}])
def test_rejects_zip_over_limits(tmp_path, limit):
    zip_path = make_zip(tmp_path, {"a.py": "1234", "b.py": "1234"})
    with pytest.raises(UnsafeZipError):
        extract_zip(zip_path, tmp_path / "out", **limit)
    assert not (tmp_path / "out").exists()


def test_rejects_file_that_is_not_a_zip(tmp_path):
    fake = tmp_path / "fake.zip"
    fake.write_text("not a zip")
    with pytest.raises(UnsafeZipError):
        extract_zip(fake, tmp_path / "out")
