import pytest

from backend.retrieval import vector_store


def test_nearest_vector_comes_first_with_distance(tmp_path):
    vector_store.reset_collection(tmp_path, "r1")
    vector_store.add_vectors(tmp_path, "r1", [10, 20, 30], [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    found = vector_store.search_vectors(tmp_path, "r1", [1.0, 0.1], limit=3)
    assert [chunk_id for chunk_id, _ in found] == [10, 30, 20]
    assert found[0][1] < found[1][1] < found[2][1]


def test_asking_for_more_than_exists_is_fine(tmp_path):
    vector_store.reset_collection(tmp_path, "r1")
    vector_store.add_vectors(tmp_path, "r1", [1], [[1.0, 0.0]])
    assert len(vector_store.search_vectors(tmp_path, "r1", [1.0, 0.0], limit=50)) == 1


def test_repositories_are_kept_apart(tmp_path):
    vector_store.add_vectors(tmp_path, "r1", [1], [[1.0, 0.0]])
    vector_store.add_vectors(tmp_path, "r2", [2], [[1.0, 0.0]])
    assert [i for i, _ in vector_store.search_vectors(tmp_path, "r1", [1.0, 0.0], 5)] == [1]
    assert [i for i, _ in vector_store.search_vectors(tmp_path, "r2", [1.0, 0.0], 5)] == [2]


def test_unknown_or_empty_repository_gives_no_results(tmp_path):
    assert vector_store.search_vectors(tmp_path, "nope", [1.0, 0.0], 5) == []
    vector_store.reset_collection(tmp_path, "empty")
    assert vector_store.search_vectors(tmp_path, "empty", [1.0, 0.0], 5) == []


def test_reset_removes_old_vectors(tmp_path):
    vector_store.add_vectors(tmp_path, "r1", [1], [[1.0, 0.0]])
    vector_store.reset_collection(tmp_path, "r1")
    assert vector_store.search_vectors(tmp_path, "r1", [1.0, 0.0], 5) == []


@pytest.mark.parametrize("bad", ["../x", "a b", "", "x" * 101, "a/b"])
def test_unsafe_repository_ids_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        vector_store.search_vectors(tmp_path, bad, [1.0], 1)
