# Sparse-view object recognition on COIL-20

**How much does dimensionality reduction help when an object has only been seen from a few angles?**

A robot stores a handful of views of each object and must recognise it from every
other viewpoint. This project measures how PCA, PCA+LDA (Fisherface) and
eigenfeature regularisation (ERE) change recognition accuracy in that setting, as
a function of the number of retained dimensions and of the number of training views.

<p align="center">
  <img src="docs/figures/fig1_dataset_protocol.png" width="760" alt="The 20 COIL-20 objects and an example split with four training views">
</p>
<p align="center"><em>The 20 COIL-20 objects (top) and an example split: four training views 90° apart, every other view is a test image.</em></p>

An independent numerical linear algebra study of linear subspace dimensionality
reduction under sparse viewpoint supervision. Everything is implemented from
scratch with NumPy and SciPy and checked against scikit-learn.

## Key results

Test accuracy (%), mean over 20 random splits, 32×32 images (1024 dimensions).
Except for the fixed rule p = n−c, the dimensionality of each method is chosen
by cross-validation inside the training set (n training images, c = 20 classes).

| Training views per object | Raw pixels + NN | PCA + Mahalanobis | PCA+LDA, p = n−c | PCA+LDA, p by CV | ERE |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 3 (120° apart) | 83.00 | 83.04 | 53.79 | 83.29 | **87.08** |
| 4 (90°) | 81.91 | 82.74 | 53.89 | 82.22 | **82.89** |
| 6 (60°) | 87.72 | 90.14 | 57.82 | **91.45** | 90.51 |
| 8 (45°) | 90.93 | 93.34 | 60.22 | **95.43** | 93.41 |
| 12 (30°) | 95.05 | 95.72 | 66.32 | **97.96** | 96.21 |
| 18 (20°) | 98.33 | 96.87 | 73.84 | **99.60** | 97.61 |
| 36 (10°) | **100.00** | 98.59 | 68.72 | 99.97 | 99.35 |

- **Standard Fisherface is worse than no reduction at all.** Keeping all n−c
  principal components before LDA gives 54–75%. Choosing that number from the
  training data lifts it to the best method for 6–24 views.
- **The best PCA dimension before LDA is small and barely depends on the
  training size**: the test curves peak at p = 15–17 whether there are 60 or 720
  training images.
- **Regularising the eigenspectrum repairs LDA without discarding anything**, and
  ERE is the best method with only three views.
- **Reduction helps most between stored views.** With eight views, at 20° from
  the nearest training view, accuracy goes from 82.4% (raw pixels) to 92.2%
  (PCA+LDA); at 5° both are above 99.7%.
- **Three views beat four** for raw-pixel matching (83.0% against 81.9%), because
  several objects look alike after a half turn.
- **Ablations.** Changing the image resolution from 16×16 to 128×128 moves the
  cross-validated methods by less than 2.2 points. Randomly chosen training
  views are generally worse than evenly spaced ones (PCA+LDA at eight views:
  93.3% against 95.4%).

## Accuracy against dimensionality

<p align="center">
  <img src="docs/figures/fig2_accuracy_vs_dimension.png" width="860" alt="Test accuracy against retained features for 4, 8 and 18 training views">
</p>

PCA + nearest neighbour levels off after about 20 features. The Mahalanobis
classifier peaks and then collapses as the number of features approaches n−c,
where the pooled covariance becomes nearly singular (8 views: 94.2% at 30
features, 60.2% at 140). Bands show one standard deviation over the 20 splits.

<p align="center">
  <img src="docs/figures/fig3_fisherface_vs_pca_dim.png" width="560" alt="PCA+LDA accuracy against the PCA dimension p">
</p>

PCA+LDA accuracy against the PCA dimension p that feeds LDA. Circles mark the
standard choice p = n−c; diamonds mark the median p chosen by cross-validation.

## Why the small eigenvalues hurt

<p align="center">
  <img src="docs/figures/fig5_within_class_eigenspectrum.png" width="820" alt="Within-class eigenspectrum and the regularised spectrum used by ERE">
</p>

LDA and the Mahalanobis distance weight each direction by the reciprocal of its
within-class eigenvalue. With four views per object the eigenvalues span a factor
of about 1,500 before reaching the rank limit, so the smallest, least reliable
ones dominate the metric. ERE replaces the tail of the spectrum by a fitted model
and gives the null space a constant, instead of throwing those directions away.

<p align="center">
  <img src="docs/figures/fig7_basis_images.png" width="760" alt="Mean image and leading basis images of PCA, LDA and ERE">
</p>
<p align="center"><em>Mean image and the first six basis images of each method (eight training views).</em></p>

## Effect of viewpoint coverage

<p align="center">
  <img src="docs/figures/fig4_accuracy_vs_training_views.png" width="860" alt="Accuracy against the number of training views per object">
</p>

Once every unseen view has a neighbour 5° away (36 views), raw-pixel matching is
perfect and reduction has nothing left to add. A class-mean classifier falls
behind nearest neighbour there, since one mean summarises a whole ring of views.

<p align="center">
  <img src="docs/figures/fig6_accuracy_vs_view_gap.png" width="860" alt="Accuracy against the angle to the nearest training view">
</p>

Accuracy grouped by the angle between a test view and the nearest training view
of the same object. With three views the curves rise again near 60°: those test
views are about 180° from another training view.

<p align="center">
  <img src="docs/figures/fig10_symmetry_3_vs_4_views.png" width="560" alt="Per-object accuracy difference between 3 and 4 views against half-turn symmetry">
</p>

Each point is one object. Objects that look similar after a half turn (left)
gain from three views 120° apart over four views 90° apart; across the 20
objects the correlation is r = −0.69.

## Method

| | |
|---|---|
| Dataset | COIL-20 (processed): 20 objects × 72 views at 5° steps, 128×128 grey-level, block-averaged to 32×32 |
| Split | m evenly spaced training views per object with a random start angle, m ∈ {3, 4, 6, 8, 12, 18, 24, 36}; all other views are test images; 20 random splits per m |
| Reduction | PCA; PCA+LDA (Fisherface); eigenfeature regularisation and extraction (ERE) |
| Classifiers | Nearest neighbour (Euclidean); minimum Mahalanobis distance to the class mean with pooled within-class covariance |
| Model selection | Leave-one-view-out cross-validation inside the training set. Test images are used only to compute accuracy |
| Ablations | Image resolution 16×16 to 128×128; randomly chosen instead of evenly spaced training views |

Implementation checks (`check_implementation.py`): LDA and the Mahalanobis
classifier give the same predictions as scikit-learn; nearest neighbour on all
principal components equals nearest neighbour on raw pixels; ERE computed in the
PCA subspace matches ERE in the full image space to 5 × 10⁻¹⁵.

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

The main run takes about five minutes on a 24-core machine. The seed is fixed
(`--seed 4476`), so repeated runs give the same splits. Results are written to
`results/runs/<time>_<tag>/` and figures and tables to `results/report_assets/`.

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Download and extract COIL-20 into `data/` |
| `coil20.py` | Image loading and the sparse-view split |
| `subspace.py` | PCA, LDA, ERE |
| `classifiers.py` | Nearest neighbour and minimum Mahalanobis distance over a grid of dimensions |
| `run_experiments.py` | Runs all trials with cross-validated model selection |
| `make_figures.py` | Figures and tables |
| `check_implementation.py` | Sanity checks against independent computations |

## References

1. S. A. Nene, S. K. Nayar and H. Murase, "Columbia Object Image Library (COIL-20)," Tech. Rep. CUCS-005-96, Columbia University, 1996.
2. X. Jiang, "Linear subspace learning-based dimensionality reduction," *IEEE Signal Processing Magazine*, 28(2), 16–26, 2011.
3. X. Jiang, B. Mandal and A. Kot, "Eigenfeature regularization and extraction in face recognition," *IEEE TPAMI*, 30(3), 383–394, 2008.
4. X. Jiang, "Asymmetric principal component and discriminant analyses for pattern classification," *IEEE TPAMI*, 31(5), 931–937, 2009.
5. P. N. Belhumeur, J. P. Hespanha and D. J. Kriegman, "Eigenfaces vs. Fisherfaces: recognition using class specific linear projection," *IEEE TPAMI*, 19(7), 711–720, 1997.
