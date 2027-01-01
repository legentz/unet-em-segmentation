"""Train a U-Net and keep the weights with the lowest validation loss."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data
from .model import UNet, pick_device


def train(out: Path, skip: bool, steps: int, batch_size: int, crop: int, width: int, lr: float, seed: int) -> None:
    data.download()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    device = pick_device()

    images = data.to_input(data.load_images("train")).to(device)
    labels = torch.from_numpy(data.load_labels("train")).float().unsqueeze(1).to(device)
    train_x, train_y = images[data.TRAIN_SLICES], labels[data.TRAIN_SLICES]
    val_x, val_y = images[data.VAL_SLICES], labels[data.VAL_SLICES]

    model = UNet(width=width, skip=skip).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)

    out.mkdir(parents=True, exist_ok=True)
    best, history, start, running = float("inf"), [], time.time(), 0.0
    for step in range(1, steps + 1):
        model.train()
        x, y = data.sample_batch(train_x, train_y, batch_size, crop, generator)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        running += loss.detach()

        if step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_loss = sum(
                    F.binary_cross_entropy_with_logits(model(val_x[i : i + 1]), val_y[i : i + 1]).item()
                    for i in range(len(val_x))
                ) / len(val_x)
            train_loss, running = float(running) / (step % 100 or 100), 0.0
            history.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
            if val_loss < best:
                best = val_loss
                config = {"width": width, "skip": skip}
                torch.save({"config": config, "step": step, "model": model.state_dict()}, out / "model.pt")
            print(f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}  {time.time() - start:.0f}s", flush=True)
    (out / "history.json").write_text(json.dumps(history, indent=1))


def load_model(run: Path, device: torch.device) -> UNet:
    checkpoint = torch.load(run / "model.pt", map_location=device, weights_only=True)
    model = UNet(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-skip", action="store_true", help="train the variant without skip connections")
    parser.add_argument("--out", type=Path, help="default: runs/skip or runs/noskip")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--width", type=int, default=32, help="channels in the first block")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = vars(parser.parse_args())
    skip = not args.pop("no_skip")
    args["out"] = args["out"] or Path("runs") / ("skip" if skip else "noskip")
    train(skip=skip, **args)
