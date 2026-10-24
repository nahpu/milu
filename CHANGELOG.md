# Changelog

## Upcoming Release

- First version of the `milu` command line tool, built on `nahpu_dl` from the NAHPU API.
  - `milu train init` writes a training config from a CSV or TSV file.
  - `milu train run` trains a new tabular model or fine-tunes a model package (full, head-only,
    or gradual unfreezing), with early stopping and a held-out test report.
  - `milu test` evaluates a model and writes JSON and CSV reports.
  - `milu infer` writes predictions as CSV or JSON, with top-k labels.
  - `milu embed` writes embeddings as CSV or JSON lines.
  - `milu models info` shows what a model package contains.
  - `milu convert` rewrites weights as burnpack or SafeTensors.
- Image models (ResNet, MobileNetV2) trained on image folders or extracted NAHPU data
  packages, with photos labeled by taxon rank (`--rank`).
- `milu models list` and `milu models pull` download ImageNet-pretrained models from the
  Hugging Face Hub; `milu models import` converts torchvision or timm checkpoints.
- `test`, `infer`, and `embed` accept tables, image files, image folders, and NAHPU data
  packages.
- Text models and ONNX support are planned.
