# unet-em-segmentation

Segment neuron membranes in electron microscopy slices with a U-Net (PyTorch), plus a static demo page
in `docs/` for GitHub Pages. The README describes the product; this file is for working on it.

## Commands

```bash
python3.14 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q                          # before every commit
.venv/bin/python -m unet_em.data             # download + checksum the dataset into data/
.venv/bin/python -m unet_em.train            # writes runs/skip/; add --no-skip for runs/noskip/
.venv/bin/python -m unet_em.evaluate         # test metrics for both runs -> runs/metrics.json
.venv/bin/python -m unet_em.export_demo      # regenerates docs/assets/
python3 -m http.server -d docs 8000          # view the demo
```

## Invariants (break one and the numbers still look fine)

- The network outputs **logits**; the sigmoid lives in the loss and in `predict`. Never put an activation
  after the last convolution: a ReLU there keeps every probability at 0.5 or above.
- Class 1 is **membrane**. The dataset files use the opposite (0 = membrane, 255 = cell): the flip
  happens once, in `data.load_labels`.
- Train on slices 0-24, validate on 25-29 (a contiguous block, because neighbouring slices look alike),
  test on the separate 30-slice test stack. The threshold is chosen on validation, never on test.
- Images and labels go through the same geometric transform; labels use nearest-neighbour sampling.
- Regions are 4-connected, because skeletonised membranes are 8-connected.

## Conventions

- English everywhere, short sentences. No notebooks. Code is written from scratch.
- Lead with the task and the result. The origin (a university project from 2020, rebuilt from scratch) gets
  one short mention in the README and the demo.
- `data/`, `runs/` and weights are not committed. `docs/assets/` is.
- Dataset terms: non-commercial use, cite Cardona et al. 2010. The MIT licence covers the code only.
- Nothing is pushed or published without Leandro's explicit OK.
