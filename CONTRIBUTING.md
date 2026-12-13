# Contributing

Work from the repository root. The CPU install and the train, evaluate, predict, severity, and local demo commands are in [`docs/quickstart.md`](docs/quickstart.md). Package lists are [`requirements.txt`](requirements.txt), [`requirements-dev.txt`](requirements-dev.txt), and [`requirements-demo.txt`](requirements-demo.txt).

## Development setup

The smoke-test workflow in [`.github/workflows/smoke.yml`](.github/workflows/smoke.yml) uses Python 3.12. CPU wheels are enough for the five sample pairs in `dataset/`. From the repository root, the workflow installs:

```
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

`requirements.txt` is the runtime stack for `train.py`, `evaluate.py`, `predict.py`, and `severity.py`. `requirements-dev.txt` is pytest. `requirements-demo.txt` is the Streamlit page. The workflow does not install that file. [`docs/quickstart.md`](docs/quickstart.md) installs it before `streamlit run streamlit_app.py`.

## Running tests

The workflow's test step, from the repository root, is:

```
python -m pytest
```

This repository has no pytest configuration file, so the command takes no path and no extra option. A passing run means the tests in `tests/` finished. It is not a measured accuracy, Dice, or IoU.

## Small pull requests

Keep each pull request to one change. Describe that change in the pull request, and put an unrelated edit in its own pull request.

## Honest reporting

Never invent results, metrics, or dataset claims. Do not write a loss, Dice, IoU, pixel share, image count, image size, site, camera, date, contact, or license that no file in this repository already states. A figure printed by `train.py`, `evaluate.py`, `predict.py`, or `severity.py` on a local run is not a result to copy into the docs or a pull request. [`docs/quickstart.md`](docs/quickstart.md) names the fields those scripts print and leaves the numeric loss, overlap, and pixel share unquoted.

## Dataset access, contact, and license

The images in this repository are the sample pairs recorded in [`dataset/DATASET_CARD.md`](dataset/DATASET_CARD.md). The larger collection named in [`dataset/README.md`](dataset/README.md) is not in this tree. Contact, a request form or URL, the license for the photographs and annotation masks, and any data-use agreement are a TODO for the maintainer. The blanks are in `dataset/DATASET_CARD.md` under "Requesting the full set". Leave them blank.

The root [`LICENSE`](LICENSE) file is the MIT License for the software and associated documentation files. The dataset card records that this text does not say the grant covers the photographs or the annotation masks.
