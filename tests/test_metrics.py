import numpy as np
import pytest

from unet_em.metrics import best_threshold, pixel_f1, rand_score, regions


def two_cells(gap: int = 0) -> np.ndarray:
    """A 40x40 slice split in two by a 3-pixel vertical membrane, with an optional gap."""
    membrane = np.zeros((40, 40), dtype=bool)
    membrane[:, 19:22] = True
    membrane[:gap, 19:22] = False
    return membrane


def test_perfect_prediction():
    truth = two_cells()
    assert regions(truth).max() == 2
    assert pixel_f1(truth, truth) == 1
    assert rand_score(truth, truth) == pytest.approx(1)


def test_a_small_gap_costs_more_in_rand_than_in_f1():
    truth, broken = two_cells(), two_cells(gap=3)
    assert pixel_f1(truth, broken) > 0.95
    assert rand_score(truth, broken) == pytest.approx(2 / 3, abs=0.02)  # two equal cells merged into one


def test_membrane_thickness_does_not_matter_for_rand():
    thick = np.zeros((40, 40), dtype=bool)
    thick[:, 17:24] = True
    assert rand_score(two_cells(), thick) > 0.99


def test_predicting_membrane_everywhere_is_not_rewarded():
    assert rand_score(two_cells(), np.random.default_rng(0).random((40, 40)) < 0.6) < 0.5


def test_best_threshold_separates_the_classes():
    truth = two_cells()[None]
    threshold, score = best_threshold(truth, np.where(truth, 0.7, 0.3))
    assert 0.3 < threshold <= 0.7 and score == pytest.approx(1)
