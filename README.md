# Continuum

Change tracking between two photographs of the same damage site, such as a crack, a skin lesion, corrosion or rot.

Two images of one site, taken at different times, are aligned, and 10 image measures are computed for each of them. The change in those measures is reported as a structured report and summarised as a deterioration index. A Random Forest trained on the 42 resulting features then classifies each pair as stable or deteriorating.

## Measures

| # | Measure | Method |
|---|---|---|
| 1 | Edge density and distribution | Canny edges |
| 2 | Edge colour profile | Colours along edge pixels |
| 3 | Fractal dimension of the damage region | Box counting |
| 4 | Damage area | Adaptive threshold mask |
| 5 | Colour shift | Per-channel and HSV histograms |
| 6 | Texture entropy | Local binary patterns |
| 7 | Contrast and gradient energy | Sobel gradients |
| 8 | Network topology | Branch points in the damage skeleton |
| 9 | Dark region spread | Shadows, voids and gaps |
| 10 | Structural symmetry loss | Symmetry of the damage mask |

Each measure is weighted differently for each domain: `crack`, `skin`, `corrosion`, `rot` and `general`.

## Usage

Compare 2 images and write a report figure:

```bash
python continuum.py before.jpg after.jpg --domain crack --output report.png
```

Train the Random Forest on a CSV of image pairs; `--predict` also writes predictions for every pair to `predictions.csv`:

```bash
python pipeline.py --csv dataset.csv --predict
```

Training writes the model to `rf_model.joblib`. The model file is not stored in the repository, because training rebuilds it.

Compare Continuum with SSIM, pixel difference, CLIP and ResNet-50 baselines on synthetic test pairs or on a CSV of real pairs (`--no-ml` skips CLIP and ResNet-50):

```bash
python generate_test_images.py --output test_images
python evaluate.py test_images/test_cases.csv
python evaluate.py dataset.csv --no-ml
```

## Data

The skin experiments use longitudinal dermoscopic images: consecutive visits of the same lesion form a before-and-after pair. `prepare_dataset.py` builds the pair list from the dataset's spreadsheets and labels a pair as deteriorating when the lesion's diagnosis is malignant or pre-malignant. The images themselves are not included. The paths in `dataset.csv` point to a local copy and need to be rebuilt with `prepare_dataset.py` on another machine.

## Requirements

Python 3.10 or later, with `numpy`, `opencv-python`, `scipy`, `scikit-image`, `scikit-learn`, `pandas`, `matplotlib` and `joblib`. The CLIP and ResNet-50 baselines also need `torch`, `torchvision` and `transformers`.

## Contributors

Avik Mitra and Aditya Sreekumar Achary.
