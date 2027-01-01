"""Write the images and numbers used by the demo page in docs/. Run `unet_em.evaluate` first."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data
from .metrics import score_stack
from .model import pick_device
from .train import load_model

SLICES = (2, 9, 16, 23, 28)  # spread over the test stack
FEATURE_SLICE = 16
MAPS_PER_STAGE = 3


def save(array: np.ndarray, path: Path, **options) -> None:
    Image.fromarray(array.astype(np.uint8)).save(path, **options)


def capture_stages(model, x: torch.Tensor) -> dict[str, np.ndarray]:
    """Run one slice and keep the output of every block, in the order the signal goes through them."""
    stages, hooks = {}, []
    depth = len(model.encoder)
    blocks = {f"down{i + 1}": block for i, block in enumerate(model.encoder)}
    blocks["bottom"] = model.bottleneck
    blocks |= {f"up{depth - i}": block for i, block in enumerate(model.decoder)}
    for name, block in blocks.items():
        hooks.append(block.register_forward_hook(lambda _m, _i, out, name=name: stages.update({name: out[0]})))
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()
    return {name: stages[name].float().cpu().numpy() for name in blocks}


def strongest_maps(stage: np.ndarray) -> np.ndarray:
    """Pick the channels that vary most across the image and stretch each one to 0-255, side by side."""
    order = np.argsort(stage.std(axis=(1, 2)))[::-1][:MAPS_PER_STAGE]
    tiles = []
    for channel in stage[order]:
        low, high = np.percentile(channel, (1, 99))
        tiles.append(np.clip((channel - low) / max(high - low, 1e-6), 0, 1) * 255)
    return np.concatenate(tiles, axis=1)


def main(runs: Path = Path("runs"), out: Path = Path("docs/assets")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    images, truth = data.load_images("test"), data.load_labels("test")
    metrics = json.loads((runs / "metrics.json").read_text())
    probability = {name: np.load(runs / name / "test_probability.npy").astype(np.float32) for name in ("skip", "noskip")}

    slices = []
    for index in SLICES:
        save(images[index], out / f"slice{index}.webp", quality=85)
        Image.fromarray(truth[index]).save(out / f"truth{index}.png", optimize=True)
        scores = {}
        for name, stack in probability.items():
            # 32 grey levels are plenty for a threshold slider and compress far better than 256.
            save(np.round(stack[index] * 31) * 255 / 31, out / f"{name}{index}.png", optimize=True)
            part = slice(index, index + 1)
            scores[name] = score_stack(truth[part], stack[part], metrics[name]["threshold"])
        slices.append({"index": index, "scores": scores})

    device = pick_device()
    model = load_model(runs / "skip", device)
    stages = []
    x = data.to_input(images[FEATURE_SLICE : FEATURE_SLICE + 1]).to(device)
    for name, stage in capture_stages(model, x).items():
        save(strongest_maps(stage), out / f"stage-{name}.webp", quality=80)
        stages.append({"name": name, "channels": stage.shape[0], "size": stage.shape[1]})

    parameters = sum(p.numel() for p in model.parameters())
    summary = {
        "metrics": metrics, "slices": slices, "stages": stages,
        "featureSlice": FEATURE_SLICE, "maps": MAPS_PER_STAGE, "parameters": parameters,
    }  # fmt: skip
    (out / "demo.json").write_text(json.dumps(summary, indent=1))
    print(f"Wrote {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.1f} MB to {out}")


if __name__ == "__main__":
    main()
