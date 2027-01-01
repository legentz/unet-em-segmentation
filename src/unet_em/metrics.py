"""Segmentation scores. Pixel F1 rewards overlap; the Rand score rewards getting whole cells right."""

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def pixel_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    """F1 on the membrane class. Both inputs are boolean, True on membrane."""
    overlap = np.logical_and(truth, prediction).sum()
    total = truth.sum() + prediction.sum()
    return float(2 * overlap / total) if total else 1.0


def regions(membrane: np.ndarray) -> np.ndarray:
    """Label each area enclosed by membrane in one slice. Membrane pixels get 0."""
    return ndimage.label(~membrane)[0]  # the default structure is 4-connected


def thin(membrane: np.ndarray, margin: int = 16) -> np.ndarray:
    """Thin membranes to one pixel. Skeletons shrink at loose ends, so the image is extended first:
    otherwise membranes would stop short of the border and the cells on each side would merge."""
    extended = np.pad(membrane, margin, mode="edge")
    return skeletonize(extended)[margin:-margin, margin:-margin]


def rand_score(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Foreground-restricted Rand score after thinning, for one slice (Arganda-Carreras et al., 2015).

    Predicted membranes are thinned to one pixel, so that thickness does not matter. Pairs of pixels are
    then compared: do they share a cell in the truth, and do they share one in the prediction? One small
    gap in a membrane merges two cells and costs a lot here, while pixel F1 barely moves.
    """
    true_regions = regions(truth)
    predicted_regions = regions(thin(prediction))
    inside = true_regions > 0
    t, p = true_regions[inside].astype(np.int64), predicted_regions[inside].astype(np.int64)

    # Thinned membrane pixels inside a true cell belong to no region: count each one as its own region.
    lost = p == 0
    joint = np.bincount(t[~lost] * (p.max(initial=0) + 1) + p[~lost])
    both = (joint.astype(np.float64) ** 2).sum() + lost.sum()
    in_truth = (np.bincount(t).astype(np.float64) ** 2).sum()
    in_prediction = (np.bincount(p[~lost]).astype(np.float64) ** 2).sum() + lost.sum()
    return float(2 * both / (in_truth + in_prediction))


def score_stack(truth: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = probability >= threshold
    return {
        "rand": float(np.mean([rand_score(t, p) for t, p in zip(truth, prediction)])),
        "f1": pixel_f1(truth, prediction),
        "accuracy": float((truth == prediction).mean()),
    }


def best_threshold(truth: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    """Threshold with the highest Rand score, and that score.

    Pick the threshold on validation slices. On test slices only the score is of interest: it is the
    upper bound that the ISBI challenge reports, which assumes the ideal threshold is known.
    """
    candidates = np.round(np.arange(0.05, 0.96, 0.05), 2)
    scores = [score_stack(truth, probability, t)["rand"] for t in candidates]
    best = int(np.argmax(scores))
    return float(candidates[best]), scores[best]
