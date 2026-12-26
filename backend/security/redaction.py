"""Hide secrets in code before it is sent to an outside service."""

import re

PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.DOTALL)
# Keys that have a recognisable shape. Each match is replaced as a whole.
TOKEN_SHAPES = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}"  # AWS access key id
    r"|gh[pousr]_[A-Za-z0-9]{30,}"  # GitHub tokens
    r"|github_pat_[A-Za-z0-9_]{30,}"
    r"|gsk_[A-Za-z0-9]{20,}"  # Groq
    r"|sk-[A-Za-z0-9_-]{20,}"  # OpenAI-style
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"  # Slack
    r"|AIza[0-9A-Za-z_-]{35})\b"  # Google
)
# password = "something", "api_key": "something", token: 'something' ... only the value is replaced.
ASSIGNMENT = re.compile(
    r"""(?P<key>(?:password|passwd|pwd|secret|api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|private[_-]?key)\w*["']?\s*[:=]\s*)(?P<quote>["'])(?P<value>[^"'\s]{6,})(?P=quote)""",
    re.IGNORECASE,
)
REDACTED = "[REDACTED]"


def redact_secrets(text: str) -> tuple[str, int]:
    """Return the text with secrets replaced by [REDACTED], and how many were replaced."""
    count = 0

    def replace_whole(match: re.Match) -> str:
        nonlocal count
        count += 1
        return REDACTED

    def replace_value(match: re.Match) -> str:
        nonlocal count
        if match.group("value") == REDACTED:  # already hidden by an earlier rule
            return match.group(0)
        count += 1
        return f"{match.group('key')}{match.group('quote')}{REDACTED}{match.group('quote')}"

    text = PRIVATE_KEY.sub(replace_whole, text)
    text = TOKEN_SHAPES.sub(replace_whole, text)
    text = ASSIGNMENT.sub(replace_value, text)
    return text, count
