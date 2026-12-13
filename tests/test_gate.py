import numpy as np
import pytest

from speaker_segment_gate import screen_segments


def test_bad_subwindow_vetoes_a_good_whole_score():
    result = screen_segments([[1, 0]], [[1, 0], [1, 0]], [[[1, 0]], [[1, 0], [0, -1]]], min_window=0.5)
    assert result.final[0].accepted is True
    assert result.final[1].whole == 1
    assert result.final[1].weakest_index == 1
    assert result.final[1].accepted is False


def test_adaptation_uses_only_accepted_support_and_preserves_the_anchor():
    result = screen_segments(
        [[1, 0]], [[3, 2], [1, 1], [1, 0]], [[[3, 2]], [[1, 1]], [[0, 1]]],
        min_whole=0.6, min_window=0.6, adapt_fraction=0.5, durations=[1, 2, 10],
    )
    assert result.support_indices == (0,)
    assert result.reference == (1, 0)
    np.testing.assert_allclose(np.linalg.norm(result.adapted_reference), 1)
    assert result.final[1].whole > result.initial[1].whole
    assert result.final[2].accepted is False


def test_no_support_and_empty_queries_return_valid_results():
    rejected = screen_segments([[1, 0]], [[0, 1]], [[[0, 1]]], adapt_fraction=1)
    assert rejected.initial == rejected.final and rejected.support_indices == ()
    assert screen_segments([[1, 0]], np.zeros((0, 2)), []).final == ()


@pytest.mark.parametrize("kwargs", [{"anchor_weight": 0.1}, {"min_window": np.nan}, {"durations": [0]}])
def test_rejects_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        screen_segments([[1, 0]], [[1, 0]], [[[1, 0]]], **kwargs)


def test_rejects_missing_windows_bad_dimensions_and_cancelled_references():
    with pytest.raises(ValueError, match="one window"):
        screen_segments([[1, 0]], [[1, 0]], [])
    with pytest.raises(ValueError, match="dimensions"):
        screen_segments([[1, 0]], [[1, 0]], [[[1, 0, 0]]])
    with pytest.raises(ValueError, match="cancel"):
        screen_segments([[1, 0], [-1, 0]], [[1, 0]], [[[1, 0]]])
