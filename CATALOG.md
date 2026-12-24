# Catalog

What is in `datasets/` and `model_weights/` on ankita. Git ignores both folders; this file is their record.
Projects reach them through symlinks, so **do not move or rename this checkout**.

- Add a row when you add a folder. Put details (URL, date, checksum, license) in a `SOURCE.md` inside it.
- `?` means not recorded yet, not "none". Sizes are from 2026-12-23.
- "Used by" lists projects whose tracked files mention the name. It can miss uses, so check before deleting.
- Clinical data: check each dataset's terms before copying it to another machine.

Linked projects: tta-mammo, diffusion-prt, research-template, mammofm, mammoclip, lasagna (datasets only).
genesis-agent keeps its own data in DVC and does not use this store.

## Made here (hardest to replace, back these up)

| Path under `datasets/` | Made by | Used by |
|---|---|---|
| `meta_v8/` | ? | tta-mammo, mammoclip |
| `meta_v7/` | ? | tta-mammo, mammoclip |
| `meta_v5/` | ? | tta-mammo, mammoclip |
| `meta_v4/` | ? | mammoclip |
| `meta_v2/`, `meta_v4-preembedfix/`, `meta_v6/` | ? | ? |
| `meta_v4_bak/` | copy; its one file is identical to `meta_v4/` | ? |
| `all_datasets_cv-4fold.csv` (top level) | ? | ? |
| `tta_embed_source_70_10_20_seed0.csv` | ? | tta-mammo |
| `vindr_baselines_official_val10_seed0.csv` | ? | tta-mammo |
| `it3_vindr_evaluation.csv` | tta-mammo `experiments/it3_vindr/prepare_eval_cohort.py` | tta-mammo |
| `tta_hivec_it3_tuning.csv` | tta-mammo `experiments/tta_hivec_it3/prepare_cohort.py` | tta-mammo |
| `tta_hivec_it3_tuning_v2.csv` | ? | tta-mammo |
| `mammofm_rsna_70_20_10_seed0.csv` | tta-mammo `experiments/mammofm_rsna_reproduction/` | tta-mammo |

## Mammography

| Path under `datasets/` | Size | Source | Used by |
|---|---|---|---|
| `embed` | link | EMBED, link to the server's shared copy; see its `EMBED_license.md` | tta-mammo, mammoclip |
| `embed-mammoclip_icassp/` | 282G | EMBED, processed: ? | tta-mammo, mammoclip |
| `rsna-mammoclip_icassp/` | 31G | RSNA, processed: ? | tta-mammo, mammoclip |
| `tompei-cmmd/` | 18G | ? | tta-mammo, mammoclip |
| `tompei-cmmd-mammoclip/` | 2.6G | TOMPEI-CMMD, processed: ? | tta-mammo, mammoclip |
| `mammobench/` | 11G | `SOURCE.md` | tta-mammo |
| `vindr-mammoclip/` | 7.8G | VinDr, processed: ? | tta-mammo, mammoclip, i2moe |
| `mmd-mammoclip/` | 5.1G | ? | mammoclip |
| `cbis-ddsm-mammoclip/` | 1.4G | CBIS-DDSM, processed: ? | mammoclip |
| `inbreast-mammoclip/` | 185M | INbreast, processed: ? | mammoclip |
| `mias-mammoclip/` | 163M | MIAS v1.21, processed: ? | mammoclip |

## Other medical images

| Path under `datasets/` | Size | Source | Used by |
|---|---|---|---|
| `camelyon17_v1.0/` | 11G | `SOURCE.md` | tta-mammo |
| `histopantum/` | 5.8G | `SOURCE.md` (license conflict noted there) | tta-mammo |
| `histopath_c/` | 1.8G | tta-mammo `experiments/histopath_c_repro/README.md` | tta-mammo |
| `gliomamri/` | 152K | `SOURCE.md`; the images were not available | tta-mammo |

## Natural images

| Path under `datasets/` | Size | Source | Used by |
|---|---|---|---|
| `ImageNet-C/` | 55G | ? | tta-mammo |
| `ImageNet-C-extra/` | 32G | <https://zenodo.org/records/2235448> (`extra.tar`) | tta-mammo |
| `ImageNetV2/` | 4.7G | its `README.md` | tta-mammo |
| `ImageNet-R/` | 4.2G | <https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar> | tta-mammo |
| `ImageNet-A/` | 1.3G | <https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar> | tta-mammo |
| `CIFAR-100-C/` | 5.5G | <https://zenodo.org/records/3555552> | tta-mammo |
| `CIFAR-10-C/` | 5.5G | ? | tta-mammo |
| `CIFAR10/`, `CIFAR100/`, `MNIST_torchvision/` | 566M | ? | tta-mammo (CIFAR10, MNIST) |
| `flickr30k/` | 8.3G | ? | ? |

## Paper reproduction files

| Path under `datasets/` | Contents |
|---|---|
| `bn_adapt_paper/`, `deyo_paper/`, `it3_paper/`, `lame_paper/`, `sar_paper/`, `spa_paper/` | paper PDFs |
| `it3_age_authors/`, `it3_age_checkpoint/`, `it3_age_utkface/` | IT3 age experiment; see tta-mammo `experiments/it3_age_repro/README.md` |
| `it3_cifar_checkpoint/` | IT3 CIFAR checkpoint: source ? |
| `lame_support/` | LAME's MSRA ResNet-50 and class index; URLs in `SOURCE_URL` |

## Weights

| Path under `model_weights/` | Size | Source | Used by |
|---|---|---|---|
| `dinov3/` | 32G | official DINOv3 LVD-1689M files, SHA prefix in each name | tta-mammo, mammoclip, i2moe |
| `dinov3-vitb16-pretrain-lvd1689m/` | 327M | DINOv3 ViT-B/16 in Hugging Face format: ? | tta-mammo |
| `Mammo-FM_ASU_Trained_CLIP.tar` | 2.0G | link and SHA-256 in `mammofm_sha.md` | tta-mammo, mammofm, mammoclip |
| `mammoclip-b5-best_epoch_7.tar` | 1.5G | ? | tta-mammo, mammoclip |
| `mammoclip_downstream/` | 874M | ? | ? |
| `MammoSAE/` | 257M | ? | ? |
| `camelyon17-wilds/` | 272M | WILDS ERM seeds 0-9; SHA-256 in tta-mammo `docs/protocols/camelyon17-erm-checkpoints.toml` | tta-mammo |
| `C-RADIOv4-SO400M/` | 2.8G | its `README.md` | tta-mammo |
| `siglip2-base-patch16-512/` | 1.5G | its `README.md` | ? |
| `siglip2-base-patch16-naflex/` | 1.4G | its `README.md` | ? |
| `medsiglip-896/` | 796M | ? | ? |
| `rad-dino/` | 331M | its `README.md` | tta-mammo |
| `resnet50-19c8e357.pth` | 98M | ? | tta-mammo, mammofm |
| `convnext_tiny-983f1562.pth` | link | link into the torch hub cache; breaks if that cache is cleared | ? |
| `already_clean_vision/` | 11M | NLTK data only | ? |

## Old outputs

`artifacts/` (1.7G) holds MLflow artifacts from May and June 2026. `mlflow.db` beside it is empty.
