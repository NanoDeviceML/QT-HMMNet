# QT-HMMNet

QT-HMMNet predicts the on-state current for a material and an in-plane transport direction. This release provides ten pretrained models and **50 example records from 50 distinct materials**. Each material appears once. Transport is evaluated along *x* for 25 materials and along *y* for the other 25.

These examples demonstrate inference on a subset of the study inputs. They contain no reference current labels and are intended for checking that the software runs. Training, candidate selection and quantum-transport validation are outside the scope of this release.

## Download

1. Download and extract the [v1.2.0 source code](https://github.com/NanoDeviceML/QT-HMMNet/archive/refs/tags/v1.2.0.zip).
2. Download [QT-HMMNet-data-models-v1.2.0.zip](https://github.com/NanoDeviceML/QT-HMMNet/releases/download/v1.2.0/QT-HMMNet-data-models-v1.2.0.zip) from the [v1.2.0 release](https://github.com/NanoDeviceML/QT-HMMNet/releases/tag/v1.2.0).
3. Extract the archive into a clean copy of the source directory. The `data/` and `final/` folders must be directly beside `predict.py`.

```text
QT-HMMNet-1.2.0/
├── model.py
├── predict.py
├── requirements.txt
├── data/
│   ├── structure_feature.csv
│   ├── merged_file_x_y.csv
│   └── dos.json
└── final/
    ├── model1.pkl
    ├── ...
    └── model10.pkl
```

SHA-256 of the example data and model archive

```text
5e2fc392c6eef278664be16f0c079bd9f5ab72c41ee09202a112744f75eeaffd
```

## Run inference

Use a clean Python 3.11 environment. From the directory containing `predict.py`, run

```bash
python -m pip install -r requirements.txt
python predict.py --device cpu
```

The examples were tested on Windows with Python 3.11.18, PyTorch 2.0.1 (CPU), NumPy 1.26.4, pandas 2.2.3 and scikit-learn 1.7.0. A GPU is optional. Run `python predict.py --help` for additional options.

## Inputs

| File | Records | Contents |
| --- | ---: | --- |
| `structure_feature.csv` | 50 | 37 structural descriptors per material |
| `merged_file_x_y.csv` | 50 | 26 electronic and transport descriptors per material–direction pair |
| `dos.json` | 50 | Density-of-states data used to construct three profiles with 2,014 energy points each |

All three files use the same material identifiers. The directional prefix in `merged_file_x_y.csv` specifies the transport direction. The script reads the ten checkpoints in numerical order.

## Expected output

The script writes `outputs/predict_all.csv` with **50 data rows and 11 columns**. All ten models contribute one prediction for each example.

| Column | Interpretation |
| --- | --- |
| `name` | Material identifier prefixed with `x_` or `y_` for the transport direction |
| `1` to `10` | Individual predictions from the correspondingly numbered checkpoints on the base-10 logarithmic scale |

For a model output $z = \log_{10}[I_{\mathrm{on}}/(0.1\,\mu\mathrm{A}/\mu\mathrm{m})]$, the corresponding current in µA/µm is $10^{z-1}$. To keep a previous output file, specify a different path with `--output outputs/another_run.csv`.

## Data source

The example inputs are processed descriptors for materials from the [Computational 2D Materials Database (C2DB)](https://c2db.fysik.dtu.dk/). See the [C2DB documentation and references](https://2dhub.org/c2db/c2db.html) for the original data sources. The database lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for its content. This attribution refers to the source database only.
