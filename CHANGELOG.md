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
- Tabular data only for now. Image and text models and ONNX support are planned.
