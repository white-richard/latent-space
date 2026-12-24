# Latent Space

Shared datasets and weights for my projects, and a shelf of standalone ML code I've written or gathered,
including a substantial amount of third-party code.

## Data and weights

On ankita, `datasets/` and `model_weights/` live in this checkout and are not tracked by git.
[CATALOG.md](CATALOG.md) records what each one is. From a project's root, link to them:

```bash
ln -s ~/.code/latent-space/datasets datasets
ln -s ~/.code/latent-space/model_weights model_weights
```

Do not move or rename this checkout: projects link to it by path.

## Code shelf

Code for ideas I want to try, plus pieces worth reusing. Put the source and purpose at the top of each file.
This code changes, so a project whose results must stay reproducible should copy the file in, or save a
snapshot of the version it ran.

| Under `src/latent_space/` | What it is |
|---|---|
| `tiny_lora.py` | TinyLoRA layer (tested) |
| `schedulers/` | warmup-hold-decay (tested) and cosine schedules |
| `loss/`, `stochastic_cross_entropy.py` | circle loss, KoLeo loss, cross-entropy that skips some correct samples |
| `clahev2.py`, `process_anyres_image.py` | CLAHE transform, any-resolution image tiling |
| `umap_features.py`, `PaCMAP.py` | embedding plots |
| `dali_loader.py`, `data_utils/` | DALI and ImageNet loaders (DALI is not in the extras) |
| `models/dinov3.py`, `load_ltng_dinov3_ckpt.py` | DINOv3 loaders |
| `models/vision_transformer/`, `models/mHC_util/` | DINOv3 ViT modified to support mHC |
| `mlflow_helper.py` | MLflow logging, kept for i2moe |
| `set_seeds.py` | seeding |

## Working on this repo

```bash
git submodule update --init --recursive     # DINOv3
uv venv --python 3.10
uv sync --all-extras                        # or pick extras from pyproject.toml
uv run pytest tests -q
```

`fish setup.fish` pulls the latest code and submodule, then syncs.

## License

This project is licensed under the **MIT License** for my original contributions only.

A significant portion of this repository consists of code, snippets, and notebooks sourced from third‑party projects, blogs, papers, and other public resources. For such third‑party material:

- Ownership remains with the original authors.
- The original licenses and terms apply to that code.
- Where possible, attribution is retained in comments, headers, or references.

If you are planning to use any part of this repository beyond personal experimentation or learning, you should:

- Verify the license of the specific files or components you intend to use.
- Attribute the original authors as required by their licenses.
- Remove or replace any code where the license is unclear or incompatible with your use case.

Copyright (c) Richard White (for original code and documentation in this repository)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice (including the next paragraph) shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
