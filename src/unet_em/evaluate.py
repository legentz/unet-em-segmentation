"""Score the trained runs on the test stack. The threshold comes from the validation slices."""

import json
from pathlib import Path

import numpy as np

from . import data
from .metrics import best_threshold, score_stack
from .model import pick_device, predict
from .train import load_model


def predict_stack(model, images: np.ndarray, device) -> np.ndarray:
    x = data.to_input(images).to(device)
    return np.concatenate([predict(model, x[i : i + 1]).cpu().numpy()[:, 0] for i in range(len(x))])


def main(runs: Path = Path("runs")) -> None:
    data.download()
    device = pick_device()
    val_images = data.load_images("train")[data.VAL_SLICES]
    val_truth = data.load_labels("train")[data.VAL_SLICES]
    test_images, test_truth = data.load_images("test"), data.load_labels("test")

    results = {}
    for name in ("skip", "noskip"):
        if not (runs / name / "model.pt").exists():
            print(f"{name}: no trained model, skipped")
            continue
        model = load_model(runs / name, device)
        threshold, _ = best_threshold(val_truth, predict_stack(model, val_images, device))
        probability = predict_stack(model, test_images, device)
        np.save(runs / name / "test_probability.npy", probability.astype(np.float16))
        results[name] = {
            "threshold": threshold,
            **score_stack(test_truth, probability, threshold),
            "rand_ideal_threshold": best_threshold(test_truth, probability)[1],
        }

    # Reference points: the image's own darkness as the membrane probability, and "everything is cell".
    dark = 1 - data.load_images("test") / 255
    threshold, _ = best_threshold(val_truth, 1 - val_images / 255)
    results["dark_pixels"] = {"threshold": threshold, **score_stack(test_truth, dark, threshold)}
    results["all_cell"] = {"threshold": None, **score_stack(test_truth, np.zeros_like(dark), 0.5)}

    (runs / "metrics.json").write_text(json.dumps(results, indent=1))
    for name, scores in results.items():
        print(name, {key: value and round(value, 4) for key, value in scores.items()})


if __name__ == "__main__":
    main()
