import pytest

from backend.retrieval.keyword_search import build_match_query, expand_identifiers, split_identifier


def test_split_identifier():
    assert split_identifier("AuthService") == ["auth", "service"]
    assert split_identifier("verify_token") == ["verify", "token"]
    assert split_identifier("HTTPServer") == ["http", "server"]
    assert split_identifier("parseV2Data") == ["parse", "v", "2", "data"]


def test_expand_identifiers_lists_camel_case_parts():
    assert expand_identifiers("class AuthService: user_name = getHttpClient()") == (
        "auth client get http name service user"
    )
    assert expand_identifiers("plain words here") == ""


def test_question_becomes_search_terms_without_filler_words():
    query = build_match_query("Where is authentication implemented?")
    assert query == '"authentication" OR "implemented"'


def test_camel_case_in_question_is_split():
    assert build_match_query("AuthService") == '"auth" OR "authservice" OR "service"'


@pytest.mark.parametrize("text", ["", "   ", "the is a", "?!*", "a"])
def test_nothing_searchable_returns_none(text):
    assert build_match_query(text) is None


@pytest.mark.parametrize("attack", ['" OR 1=1 --', "NEAR(a b)", "foo*", "col:foo", 'a" b', "(((", "AND OR NOT"])
def test_special_characters_cannot_break_the_query(attack):
    query = build_match_query(attack)
    assert query is None or all(part.strip('"').isalnum() for part in query.split(" OR "))
