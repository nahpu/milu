# milu

_Machine Intelligence and Learning Utilities_

Deep learning (DL) training tools for NAHPU, designed to simplify custom model training and fine-tuning for NAHPU DL features. 

## Status

Early development. Tabular models (for example, specimen measurements) and image models (for
example, specimen photos) work end to end. Text models and ONNX import and export are planned.

milu is the command-line front end. Models, data loading, and weight storage live in the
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

Results go to `milu_results/`.

### Images

Fine-tune an ImageNet-pretrained model on specimen photos. The input can be a folder with one
sub-directory per class, or an extracted NAHPU data package, where photos are labeled by the
specimen's taxon:

```bash
milu models pull resnet18
```

```bash
milu train init -i nahpu_package/ --rank genus --base-model out_models/resnet18 -n genus_id
```

```bash
milu train run
```

`milu models list` shows the downloadable models. `milu models import` converts a torchvision
or timm checkpoint you already have. Run `milu --help` for all options.

## Etymology

Like other NAHPU ecosystem tools named after deer and their close relatives, milu is named after [Elaphurus davidianus](https://www.mammaldiversity.org/taxon/1006318/), a deer native to NE China.
