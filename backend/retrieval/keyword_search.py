"""Turn code and questions into search terms for SQLite full-text search."""

import re

# "AuthService" -> Auth, Service    "verify_token" -> verify, token    "HTTPServer" -> HTTP, Server
WORD_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "do", "does", "did", "how", "what", "where",
    "when", "why", "which", "who", "of", "in", "on", "to", "for", "and", "or", "it", "this", "that",
    "with", "from", "by", "as", "at", "me", "my", "i", "can", "you", "show", "explain", "tell",
}
MAX_TERMS = 20


def split_identifier(word: str) -> list[str]:
    return [part.lower() for part in WORD_PARTS.findall(word)]


def expand_identifiers(text: str) -> str:
    """List the pieces of every camelCase name in the text, so a search for "auth" finds AuthService."""
    parts: set[str] = set()
    for match in IDENTIFIER.finditer(text):
        pieces = split_identifier(match.group())
        if len(pieces) > 1:
            parts.update(pieces)
    return " ".join(sorted(parts))


def build_match_query(question: str) -> str | None:
    """Make a safe SQLite FTS5 query from free text. Returns None if nothing searchable is left."""
    terms: set[str] = set()
    for word in re.findall(r"[A-Za-z0-9]+", question):
        for term in {word.lower(), *split_identifier(word)}:
            if len(term) >= 2 and term not in STOP_WORDS:
                terms.add(term)
    if not terms:
        return None
    # Only letters and digits survive above, so quoting each term makes injection impossible.
    return " OR ".join(f'"{term}"' for term in sorted(terms)[:MAX_TERMS])
