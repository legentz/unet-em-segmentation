"""Download, load and augment the ISBI 2012 electron microscopy stacks."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

URL = "https://downloads.imagej.net/ISBI-2012-challenge.zip"
SHA256 = "9ecd3012d9f11e36b9a6bfb6edc53a9c1a90853d20ded11e584934a6131d7bbf"
DATA_DIR = Path("data/isbi2012")
FILES = ("train-volume.tif", "train-labels.tif", "test-volume.tif", "test-labels.tif")

# Neighbouring slices look alike, so validation is a contiguous block and not a random sample.
TRAIN_SLICES = slice(0, 25)
VAL_SLICES = slice(25, 30)


def download(data_dir: Path = DATA_DIR) -> None:
    if all((data_dir / name).exists() for name in FILES):
        return
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise RuntimeError("The downloaded archive does not match the expected checksum.")
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in FILES:
            (data_dir / name).write_bytes(archive.read(name))


def read_stack(path: Path) -> np.ndarray:
    """Read a multi-page TIFF as a (slices, height, width) uint8 array."""
    with Image.open(path) as image:
        pages = []
        for index in range(image.n_frames):
            image.seek(index)
            pages.append(np.array(image, dtype=np.uint8))
    return np.stack(pages)


def load_images(split: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    return read_stack(data_dir / f"{split}-volume.tif")


def load_labels(split: str, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Return True on membrane. The files store the opposite: 0 is membrane, 255 is cell."""
    return read_stack(data_dir / f"{split}-labels.tif") < 128


def to_input(images: np.ndarray) -> torch.Tensor:
    """Turn uint8 slices into a (slices, 1, height, width) float tensor centred near zero."""
    return (torch.from_numpy(images).float().unsqueeze(1) / 255 - 0.5) / 0.2


def sample_batch(images, labels, batch_size, crop, generator=None):
    """Cut random crops with random rotation, scale, flips, elastic warping and contrast.

    `images` and `labels` are (slices, 1, height, width) tensors on the same device. Random numbers are
    drawn on the CPU so that a seed gives the same batches on every device.
    """
    device, size = images.device, images.shape[-1]

    def rand(*shape, low=0.0, high=1.0):
        return (torch.rand(*shape, generator=generator) * (high - low) + low).to(device)

    index = torch.randint(len(images), (batch_size,), generator=generator).to(device)
    angle = rand(batch_size, high=2 * torch.pi)
    scale = rand(batch_size, low=0.8, high=1.25) * crop / size
    flip = (rand(batch_size) < 0.5).float() * 2 - 1
    centre = rand(batch_size, 2, low=-1, high=1) * (1 - crop / size)

    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, centre[:, 0]], 1), torch.stack([sin * flip, cos, centre[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, (batch_size, 1, crop, crop), align_corners=False)

    # Elastic warping: a coarse random field, upsampled to a smooth displacement of up to ~10 pixels.
    field = rand(batch_size, 2, 5, 5, low=-1, high=1) * 10 * 2 / size
    warp = F.interpolate(field, size=(crop, crop), mode="bicubic", align_corners=True)
    grid = grid + warp.permute(0, 2, 3, 1)

    x = F.grid_sample(images[index], grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = F.grid_sample(labels[index], grid, mode="nearest", padding_mode="reflection", align_corners=False)

    contrast = rand(batch_size, 1, 1, 1, low=0.8, high=1.2)
    brightness = rand(batch_size, 1, 1, 1, low=-0.3, high=0.3)
    return x * contrast + brightness, y


if __name__ == "__main__":
    download()
    print(f"Dataset ready in {DATA_DIR}")
