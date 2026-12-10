# MolOODNet

MolOODNet combines an attention-based molecular graph encoder with representation calibration learning (RCL) for molecular property prediction under structural distribution shifts. During training, labeled source molecules supervise property prediction, while unlabeled target molecules guide the calibration of source–target representation statistics through joint angular and scale constraints. The framework supports regression and binary classification.

## Input format

Source training data (`source.csv`) and validation data (`valid.csv`) require `smiles` and `Label` columns:

```csv
smiles,Label
CCO,0.5
CC(=O)O,1.2
```

Unlabeled target data (`target.csv`) and prediction data (`test.csv`) require only `smiles`:

```csv
smiles
CCO
CC(=O)O
```

For binary classification, labels must be `0` or `1`.

## Training

Use Python 3.10 or 3.11:

```bash
pip install -r requirements.txt
python train.py --source source.csv --target target.csv --valid valid.csv --output model.pt
```

Regression is the default. Add `--task classification` for binary classification. The best model selected by validation loss is saved to `model.pt`. See `python train.py --help` for more options.

## Prediction

```bash
python predict.py --checkpoint model.pt --input test.csv --output predictions.csv
```

The output retains the input columns and adds `prediction`: the predicted value for regression or the probability of class `1` for classification.
