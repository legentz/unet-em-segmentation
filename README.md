# U-Net for electron microscopy

Find the outline of every neuron in an electron microscope image.

**[Try the live demo](https://legentz.github.io/unet-em-segmentation/)**: move a lens over the tissue, change the
threshold and watch cells merge, and follow the signal through the network.

[![The demo: a microscope slice with a lens that shows the separated cells](docs/cover.webp)](https://legentz.github.io/unet-em-segmentation/)

## Background

Mapping how a nervous system is wired starts with a slow job: tracing the border of every cell, slice after slice, in
electron microscope images. The [ISBI 2012 segmentation challenge](https://imagej.net/events/isbi-2012-segmentation-challenge)
asked whether software could do it, and published the images together with an expert's outlines. The U-Net
paper beat the previous best method on it.

This repository began as a university project in 2020, an implementation of the U-Net paper on those images. It is now
rebuilt from scratch, with new code, a test on unseen slices and an interactive demo.

## Results

Trained on 25 slices, tuned on 5, scored on 30 slices from a separate stack:

| Method | Rand score | Pixel F1 | Pixel accuracy |
| --- | --- | --- | --- |
| **U-Net** | **0.975** | **0.864** | **0.919** |
| U-Net without skip connections | 0.961 | 0.846 | 0.900 |
| Dark pixels = membrane | 0.573 | 0.609 | 0.696 |
| No membrane at all | 0.144 | 0 | 0.706 |

- **Read the Rand score first.** It asks whether pixels are grouped into the right cells, so a one-pixel gap that
  merges two cells is costly. Pixel accuracy is misleading here: finding nothing already gives 0.706.
- **Skip connections matter less than expected.** With the ideal threshold for each network, the two score the same
  (0.977 and 0.979). Each was trained once, so small differences may be chance.
- The Rand score is the foreground-restricted score after thinning
  ([Arganda-Carreras et al., 2015](https://doi.org/10.3389/fnana.2015.00142)), reimplemented here. Do not compare it to
  the third decimal with published leaderboards.

## Run it

Needs Python 3.11 or later. Training takes about 8 minutes on an Apple M5 Pro and also runs on CUDA.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

python -m unet_em.train             # downloads the data (31 MB) and trains
python -m unet_em.train --no-skip   # the variant without skip connections
python -m unet_em.evaluate          # the table above
python -m unet_em.export_demo       # rebuilds the demo images
python -m http.server -d docs 8000  # opens the demo at http://localhost:8000
```

## How the model works

- **Model:** a U-Net with 7.8 million parameters, padded convolutions and batch normalisation. It outputs one logit per
  pixel.
- **Little data:** every batch is cut from the 25 slices with random rotation, scale, mirroring, elastic warping and
  contrast.
- **Prediction:** the average over the 8 flips and rotations of each slice.
- **Threshold:** chosen on the validation slices, never on the test stack.

## How the demo works

The network runs ahead of time and `export_demo.py` saves one probability map per slice. The browser does the rest:

- **Lens and cells:** it applies the threshold, fills each enclosed area and gives it a colour. Raise the threshold and
  thin membranes break, so neighbouring cells merge.
- **Path through the network:** real activations of one test slice, block by block.
- **Comparison:** the same slice with and without skip connections, with a divider to drag.

There is no server and nothing is uploaded.

| File | What it does |
| --- | --- |
| [`data.py`](src/unet_em/data.py) | download, splits, augmentation |
| [`model.py`](src/unet_em/model.py) | network and prediction |
| [`metrics.py`](src/unet_em/metrics.py) | Rand score and pixel scores |
| [`docs/`](docs) | the demo: plain HTML, CSS and JavaScript, no build step |

## References

| Source | What it is |
| --- | --- |
| [ISBI 2012 segmentation challenge](https://imagej.net/events/isbi-2012-segmentation-challenge) | official page of the project behind the dataset |
| [Dataset download](https://downloads.imagej.net/ISBI-2012-challenge.zip) | images and expert labels, 31 MB |
| [Cardona et al., 2010](https://doi.org/10.1371/journal.pbio.1000502) | the study that produced the images, made with [TrakEM2](https://imagej.net/plugins/trakem2) |
| [Arganda-Carreras et al., 2015](https://doi.org/10.3389/fnana.2015.00142) | challenge results and the Rand score |
| [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597) | the U-Net paper ([project page](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/)) |

## Licence

The code is under the [MIT licence](LICENSE). The microscope images, including those in `docs/assets`, are free to use
for **non-commercial** segmentation software; please cite Cardona et al., 2010.
