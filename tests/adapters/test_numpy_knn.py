"""adapters.numpy_knn: exact cosine neighbours, self excluded, ties by row order, normalised in place."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from llm_ports.adapters.numpy_knn import exact_neighbours  # noqa: E402
from llm_ports.rag.metrics import parity_scores  # noqa: E402

IDS = ["a", "a", "b", "b", "c"]


def _x() -> object:
    return np.asarray(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.7, 0.7]],
        dtype=np.float32,
    )


def test_the_nearest_other_row_comes_first_and_never_the_query() -> None:
    got = exact_neighbours(IDS, _x(), [0, 2], 2)
    assert got == [["a", "c"], ["b", "c"]]


def test_ties_break_on_row_order() -> None:
    x = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert exact_neighbours(["q", "r1", "r2", "r3"], x, [0], 2) == [["r1", "r2"]]
    x = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert exact_neighbours(["q", "r1", "r2", "r3"], x, [3], 3) == [["q", "r1", "r2"]]


def test_k_is_capped_at_the_other_rows() -> None:
    assert len(exact_neighbours(IDS, _x(), [4], 50)[0]) == len(IDS) - 1


def test_the_matrix_is_normalised_in_place() -> None:
    x = np.asarray([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    exact_neighbours(["a", "b"], x, [0], 1)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0)


def test_a_zero_row_ranks_last_and_does_not_raise() -> None:
    x = np.asarray([[1.0, 0.0], [0.0, 0.0], [0.9, 0.1]], dtype=np.float32)
    assert exact_neighbours(["q", "zero", "near"], x, [0], 2) == [["near", "zero"]]


@pytest.mark.parametrize(("ids", "k"), [(IDS, 0), (["a"], 1), (IDS[:3], 1)])
def test_bad_arguments_are_refused(ids: list[str], k: int) -> None:
    with pytest.raises(ValueError, match="exact_neighbours"):
        exact_neighbours(ids, _x(), [0], k)


def test_the_gate_end_to_end_same_space_agrees_with_itself() -> None:
    queries = [0, 2]
    old = exact_neighbours(IDS, _x(), queries, 2)
    new = exact_neighbours(IDS, _x(), queries, 2)
    got = parity_scores(zip([IDS[q] for q in queries], old, new, strict=True), ks=(1, 2))
    assert got == {"old_hit1": 1.0, "new_hit1": 1.0, "agree1": 1.0, "old_hit2": 1.0, "new_hit2": 1.0, "agree2": 1.0}
