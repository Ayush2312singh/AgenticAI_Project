import pytest

from backend.security.redaction import REDACTED, redact_secrets


@pytest.mark.parametrize(
    "secret",
    [
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
        "github_pat_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6",
        "gsk_" + "abcdEFGH1234ijklMNOP5678",
        "sk-" + "proj_abcdEFGH1234ijklMNOP5678qrst",
        "xoxb-1234567890-abcdefghij",
    ],
)
def test_known_key_shapes_are_hidden(secret):
    text, count = redact_secrets(f"client = Client('{secret}')")
    assert secret not in text and REDACTED in text and count == 1


def test_private_key_block_is_hidden():
    block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\nabc\n-----END RSA PRIVATE KEY-----"
    text, count = redact_secrets(f"KEY = '''{block}'''\nprint('after')")
    assert "MIIEpAIBAAKCAQEA" not in text and "print('after')" in text and count == 1


def test_unfinished_private_key_block_is_hidden_to_the_end():
    text, _ = redact_secrets("-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg")
    assert "MIIEvQ" not in text


@pytest.mark.parametrize(
    "line, leaked",
    [
        ('password = "hunter22"', "hunter22"),
        ("DB_PASSWORD='s3cr3t-value'", "s3cr3t-value"),
        ('"api_key": "abcdef123456"', "abcdef123456"),
        ("token: 'abc123def456'", "abc123def456"),
        ('SECRET_KEY = "django-insecure-xyz"', "django-insecure-xyz"),
    ],
)
def test_assigned_secret_values_are_hidden_but_the_name_stays(line, leaked):
    text, count = redact_secrets(line)
    assert leaked not in text and REDACTED in text and count == 1
    assert text.split("=")[0].split(":")[0].strip(" \"'") in line


@pytest.mark.parametrize(
    "line",
    [
        "password = get_password()",
        'password = ""',
        "token = request.token",
        'password = "abc"',  # too short to be a real secret
        "def check_password(user, password):",
        "api_key = os.environ['API_KEY']",
        "username = 'alice123'",
    ],
)
def test_ordinary_code_is_left_alone(line):
    assert redact_secrets(line) == (line, 0)


def test_counts_and_repeating_is_harmless():
    code = 'password = "hunter22"\nkey = "AKIAIOSFODNN7EXAMPLE"\nok = 1\n'
    once, count = redact_secrets(code)
    assert count == 2 and "ok = 1" in once
    assert redact_secrets(once) == (once, 0)
