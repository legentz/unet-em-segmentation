import numpy as np
import torch
from PIL import Image

from unet_em import data


def test_validation_slices_are_never_trained_on():
    indices = np.arange(30)
    assert not set(indices[data.TRAIN_SLICES]) & set(indices[data.VAL_SLICES])
    assert len(indices[data.TRAIN_SLICES]) + len(indices[data.VAL_SLICES]) == 30


def test_labels_are_true_on_membrane(tmp_path):
    # In the files, black (0) is membrane and white (255) is cell.
    pages = [Image.fromarray(np.array([[0, 255]], dtype=np.uint8))] * 2
    pages[0].save(tmp_path / "train-labels.tif", save_all=True, append_images=pages[1:])
    labels = data.load_labels("train", tmp_path)
    assert labels.shape == (2, 1, 2)
    assert labels[0].tolist() == [[True, False]]


def test_augmentation_moves_image_and_label_together():
    label = torch.zeros(3, 1, 256, 256)
    label[:, :, 60:120, 90:200] = 1
    x, y = data.sample_batch(label.clone(), label, 16, 128, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (16, 1, 128, 128)
    assert set(y.unique().tolist()) == {0.0, 1.0}
    for image, mask in zip(x, y):
        if mask.any() and not mask.all():
            assert image[mask == 1].mean() - image[mask == 0].mean() > 0.6


def test_the_same_seed_gives_the_same_batch():
    images, labels = torch.randn(3, 1, 128, 128), torch.ones(3, 1, 128, 128)
    first, second = (data.sample_batch(images, labels, 4, 64, torch.Generator().manual_seed(7))[0] for _ in "ab")
    assert torch.equal(first, second)
