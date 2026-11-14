# COIL-20 sparse-view object classification (IE4476)

Dimensionality reduction for classification, studied on a sparse-view protocol:
each object is learned from a few evenly spaced viewpoints and must be recognised
from all the viewpoints that were never seen.

- Dataset: COIL-20 (processed), 20 objects x 72 views, down-sampled to 32x32 (d = 1024).
- Split: m training views per object (m = 3 ... 36), random start angle per object;
  every other view is a test image. 20 random splits per m.
- Dimensionality reduction: PCA, PCA+LDA (Fisherface), eigenfeature regularisation
  and extraction (ERE; Jiang, Mandal and Kot, TPAMI 2008).
- Classifiers: nearest neighbour (Euclidean), minimum Mahalanobis distance.
- All parameters, including the dimensionality of each method (leave-one-view-out
  cross-validation), come from training data only.

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Download and extract COIL-20 into `data/` |
| `coil20.py` | Image loading and the sparse-view split |
| `subspace.py` | PCA, LDA, ERE |
| `classifiers.py` | NN and minimum Mahalanobis distance classifiers over a grid of dimensions |
| `run_experiments.py` | Runs all trials, writes `results/runs/<time>_<tag>/` |
| `make_figures.py` | Figures and tables in `results/report_assets/` |
| `check_implementation.py` | Sanity checks against independent computations |

## Reproduce

```bash
pip install -r requirements.txt
python download_data.py
python check_implementation.py
python run_experiments.py --tag main
python run_experiments.py --tag random --protocol random
python run_experiments.py --tag size16 --size 16 --views 4 8 18
python run_experiments.py --tag size64 --size 64 --views 4 8 18
python run_experiments.py --tag size128 --size 128 --views 4 8 18
python make_figures.py
```

The seed is fixed (`--seed 4476`), so repeated runs give the same splits.
