# milu

Deep learning (DL) training tools for NAHPU, designed to simplify custom model training and fine-tuning for NAHPU DL features. 

## Status

Early development. Tabular models (for example, specimen measurements) work end to end. Image
models, text models, and ONNX import and export are planned.

milu is the command line front end. Models, data loading, and weight storage live in the
`nahpu_dl` crate of the [NAHPU API](https://github.com/nahpu/nahpu_api), so the NAHPU app can
run the same models. Until `nahpu_dl` is published, build milu with `nahpu_api` checked out next
to it (`../nahpu_api`).

## Usage

Write a training config from a CSV or TSV file, edit it, then train:

```bash
milu train init -i measurements.csv -t genus --id-column catalog -n skull_genus
```

```bash
milu train run -c milu_train.toml --formats burnpack,safetensors
```

The model package is written to `out_models/skull_genus`. Evaluate it, predict, or extract
embeddings:

```bash
milu test -m out_models/skull_genus -i holdout.csv -t genus --id-column catalog
```

```bash
milu infer -m out_models/skull_genus -i new_specimens.csv --id-column catalog
```

```bash
milu embed -m out_models/skull_genus -i new_specimens.csv --format jsonl
```

Results go to `milu_results/`. Run `milu --help` for all options.

## Etymology

Like other NAHPU ecosystem tools named after deer and their close relatives, milu is named after [Elaphurus davidianus](https://www.mammaldiversity.org/taxon/1006318/), a deer native to NE China.
