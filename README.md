# Handwritten Digit Recognition and Image Reconstruction Using PCA

![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-PCA-F7931E?logo=scikitlearn&logoColor=white)

A focused machine learning project that uses **one dataset** to investigate Principal Component Analysis (PCA), from its geometric and mathematical foundations to image reconstruction and handwritten digit recognition. The objective is to understand what PCA learns, which information it removes, and whether a reduced representation can preserve recognition performance.

## Problem statement

An 8×8 grayscale handwritten digit has 64 pixel features. Many of those features vary together. Can a smaller collection of linear combinations preserve the main structure of the images, reconstruct recognizable digits and maintain classifier performance? We investigate this question through a single reproducible notebook rather than unrelated examples or a deployment application.

## Key results

| Experiment | Result |
|---|---:|
| Two standardized principal components | 21.70% training variance |
| Two uniformly normalized principal components | 28.50% training variance |
| Components needed for 95% variance | 28 of 64 (95.01% retained) |
| Best PCA classifier selected by training CV | KNN, 40 components |
| Held-out accuracy, best PCA classifier | 98.33% |
| Held-out accuracy, best baseline | 98.33% |
| Feature reduction for best PCA classifier | 37.50% |

These are actual outputs of the included notebook. PCA did not outperform the baseline in this experiment: KNN without PCA had the highest training cross-validation macro-F1. The selected reduced model matched its held-out accuracy while using fewer features. Accuracy and explained variance are not interchangeable. Results are dataset- and split-specific.

![Original and reconstructed digit images](outputs/12_reconstruction.png)

## Dataset

The sole dataset is the scikit-learn 1,797-sample subset of **UCI Optical Recognition of Handwritten Digits**, included locally as `data/digits.csv`. It is not MNIST or the entire UCI dataset.

| Property | Value |
|---|---|
| Samples | 1,797 |
| Image resolution | 8×8 grayscale |
| Input features | 64 pixel intensities |
| Pixel intensity | Integer 0–16 |
| Target | Digit class 0–9 |
| Training samples | 1,437 |
| Held-out test samples | 360 |
| Split | 80/20, stratified, random seed 42 |

Columns `pixel_0_0` through `pixel_7_7` are flattened in row-major order. `target` is excluded from every PCA fit. Labels are used for stratified splitting, coloring visualizations and supervised evaluation. Data provenance, attribution and the original dataset description are in `data/`. Even the two-dimensional geometry demonstration uses two real pixel features from this dataset.

![Training digit examples](outputs/01_digit_samples.png)

## Installation and execution

1. Extract or clone this repository and open its root folder in VS Code or Jupyter.
2. Create an optional virtual environment using `python -m venv .venv`.
3. Activate the environment:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`
4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Open `PCA_Digit_Recognition.ipynb`, select the installed environment's Python kernel and click **Restart Kernel and Run All Cells**. Alternatively, launch Jupyter from the project root using `jupyter notebook` and open the notebook there.

Python 3.11–3.13 is recommended; tested on Python 3.13.5, NumPy 2.3.5 and scikit-learn 1.8.0. A CPU is sufficient. Installing dependencies may need internet access, but the notebook requires no dataset downloads, API keys, or remote services. Run from the project root so the relative path `data/digits.csv` resolves. Inline outputs are already included; executing the notebook regenerates the figures and CSV reports in `outputs/`.

## Notebook walkthrough

| Section | What you learn | Main implementation |
|---|---|---|
| 1. Data and EDA | Pixel space, feature variance, labels, training split | `read_csv`, `train_test_split`, pixel maps |
| 2. Geometry | Covariance, direction of maximum variance, orthogonality, perpendicular projection, regression distinction | Two actual pixel columns, 2D PCA, inverse transform |
| 3. Lecture workflow | Standardization, learning components, changing dimensions, 2D/3D plots | `StandardScaler`, `PCA.fit`, `PCA.transform` |
| 3.1 Interpretation | Direction coefficients versus scores and Pearson correlations | `components_`, heatmaps, top absolute weights |
| 4. Scaling | Why unit variance changes the objective; fixed pixel normalization | Compare standardized, raw and normalized PCA |
| 5. From scratch | Covariance eigendecomposition, sorting, matrix projection, SVD | `np.linalg.eigh`, `np.linalg.svd`, assertions |
| 6. Visualization | Scores and principal directions as images | 2D scatter, signed eigenimages |
| 7. Explained variance | Scree plot, cumulative variance, automatic component count | `explained_variance_ratio_`, `n_components` |
| 8. Reconstruction | Lost variance, inverse transformation, error identity, compression accounting | `inverse_transform`, MSE, RMSE |
| 9. Recognition | Baseline versus PCA, cross-validation, data leakage, metrics | `Pipeline`, `LogisticRegression`, `KNeighborsClassifier` |
| 10–11. Conclusions | Actual results, limitations, revision and lecture alignment | Computed findings and exercises |

## Mathematical foundations

Let X be an n×d feature matrix, μ its training column means and Xc = X − μ. The sample covariance matrix is C = XcᵀXc/(n − 1). PCA maximizes wᵀCw subject to wᵀw = 1, producing the eigenvalue equation Cw = λw. Eigenvectors determine directions; eigenvalues quantify projected variance. Choose the k largest eigenvalues and their corresponding eigenvectors as columns of W (d×k).

- Projection: Z = XcW (n×k). These are component **scores**.
- Orthogonality: WᵀW = I. The fitted score covariance is diagonal; uncorrelated does not necessarily mean independent.
- Explained variance ratio: λj / sum of all eigenvalues.
- Reconstruction: X̂ = ZWᵀ + μ. Dropping components removes information in their directions.
- Training squared reconstruction error: (n − 1) × sum of discarded eigenvalues.
- SVD: Xc = UΣVᵀ, with λj = σj²/(n − 1). The rows of Vᵀ are principal directions.

PCA is unsupervised feature extraction, not feature selection or a classifier. Its regression analogy is geometric, not an equivalence: PCA minimizes perpendicular reconstruction errors; ordinary regression minimizes target prediction errors. Factor analysis is a related but distinct latent-variable technique.

![PCA geometry on real pixel columns](outputs/03_geometry.png)

### Important API reference

| Method or attribute | Meaning |
|---|---|
| `StandardScaler.fit(X)` | Learn training means and population variances |
| `StandardScaler.transform(X)` | Reuse training scaling parameters |
| `PCA(n_components=2)` | Request two new component directions |
| `fit(X)` | Learn component axes, mean and variance statistics |
| `transform(X)` | Project samples into learned component coordinates |
| `fit_transform(X)` | Fit and project in one call |
| `components_` | Rows of direction coefficients, k×d |
| `explained_variance_` | Sample variance of retained components |
| `explained_variance_ratio_` | Fraction of total variance retained per component |
| `n_components_` | Number actually retained |
| `singular_values_` | Singular values for retained directions |
| `mean_` | Mean of PCA's fitted input |
| `inverse_transform(Z)` | Approximate reconstruction in original input space |

The notebook verifies standardization, orthogonality, diagonal covariance, projection algebra, manual/Scikit-learn subspace agreement, SVD eigenvalue equivalence and reconstruction error identities. Eigenvector signs are arbitrary, so comparing signed vectors directly can be misleading. Heatmaps of `components_` contain coefficients rather than direct correlations. The notebook computes both; constant pixels have undefined Pearson correlations.

![Component weight heatmap](outputs/06_component_weights.png)

## Experimental design

The same stratified training/test split is used throughout. The initial standardization demonstrates the lecture workflow; the subsequent reconstruction and classification use division by 16 because all pixels share units. Fixed normalization preserves relative pixel variances, whereas per-pixel standardization changes the variance objective. The notebook compares the two explicitly; it does not mix their scores or directions.

For recognition, compare Logistic Regression and 5-neighbor KNN using no PCA, 2, 5, 10, 20, 30, 40 components, and an automatically selected 95% variance representation. Each of 16 candidates runs five stratified training folds (80 fits). Learned transformations live inside a pipeline, avoiding validation leakage. Rank configurations by mean macro-F1, then accuracy and candidate order for ties. Select the best PCA candidate and best baseline using CV, refit them on the full training set and report held-out results. Classifier hyperparameters are fixed to isolate the dimensionality experiment.

### Explained variance

| Target retained variance | Required components | Actual retained variance |
|---|---:|---:|
| 90% | 21 | 90.34% |
| 95% | 28 | 95.01% |
| 99% | 41 | 99.02% |

![Scree and cumulative variance plots](outputs/11_explained_variance.png)

### Image reconstruction

Reconstruct images with 1, 2, 5, 10, 20, 30, 40 and 64 components. Increasing retained components cannot increase squared reconstruction error for a fixed orthogonal basis. The 20-component representation retains 89.45% of training variance and uses 68.75% fewer features; retaining all 64 directions reconstructs training pixels to floating-point precision. MSE is computed before display clipping. Storage accounting includes scores, the shared basis and mean; feature-count reduction alone does not establish actual file compression.

![Reconstruction error](outputs/13_reconstruction_error.png)

### Recognition results

| Selected model | Features | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| KNN with PCA | 40 | 98.33% | 0.9830 |
| KNN without PCA | 64 | 98.33% | 0.9830 |

The PCA configuration retained 98.83% of training variance. The overall CV winner was KNN without PCA (mean macro-F1 0.9875). The best PCA candidate and baseline tied on the test set; no test scores were used to select them. The notebook reports per-class precision/recall/F1, confusion matrix and misclassified examples for the overall CV winner. Cross-validation timings include preprocessing and scoring overhead; measured times depend on hardware.

![CV comparison](outputs/14_cv_comparison.png)

## Repository structure

```text
PCA-Handwritten-Digit-Recognition/
├── PCA_Digit_Recognition.ipynb   # Executed notebook: 14 code cells
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── digits.csv                # Sole dataset
│   ├── digits_description.txt
│   └── README.md                 # Attribution and schema
└── outputs/
    ├── 01_digit_samples.png … 16_misclassified.png
    ├── variance_thresholds.csv
    ├── reconstruction_metrics.csv
    ├── cross_validation_results.csv
    ├── heldout_results.csv
    ├── classification_report.csv
    └── findings.md
```

The 16 figures and five numerical CSV reports are included as reproducible example outputs. The `.gitignore` excludes environments, caches, notebook checkpoints, local secrets and editor artifacts; it intentionally retains data and outputs so the notebook and README work after cloning. To publish, create an empty GitHub repository named `PCA-Handwritten-Digit-Recognition`, then run `git init`, `git add .`, `git commit -m "Add PCA digit recognition and reconstruction project"`, `git branch -M main`, `git remote add origin https://github.com/YOUR_USERNAME/PCA-Handwritten-Digit-Recognition.git`, and `git push -u origin main`. Replace the username before running the remote command.

## Lecture alignment and additional material

Both supplied lectures were reviewed. The theory lecture covers unsupervised transformations, feature-space dimensions, orthogonal components, ranked variance, uncorrelated scores and interpretation. The Python lecture covers StandardScaler, fit/transform, two-component shape reduction, scatter coloring, component heatmaps and suggests three-component visualization and classification. All these concepts are demonstrated using digits instead of the lecture's original dataset. The notebook explicitly distinguishes component coefficients from correlations and explains why two complete components account for 100% of variance in a two-feature problem. Covariance derivation, from-scratch implementation, SVD, quantitative reconstruction, and leakage-safe classification are added learning material beyond the lectures.

## Limitations and extensions

PCA is linear and sensitive to preprocessing and outliers. Low-variance directions can still be predictive; directions may be difficult to interpret. The dataset is small and low-resolution, and a random stratified split does not guarantee writer independence. These results are not evidence of performance on MNIST or arbitrary real-world handwriting. Reconstruction uses training images to demonstrate the theoretical error relationship and is not a production image codec. Try other component counts, different pixel pairs, standardization inside a CV pipeline or SVM. Use a fresh test set if making model choices after examining the reported test results.

## References and dataset attribution

- Supplied lectures: *Principal Component Analysis* and *PCA with Python* (concepts adapted, not verbatim text).
- [An Introduction to Statistical Learning](https://www.statlearning.com/) — unsupervised learning chapter.
- [Scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).
- [Scikit-learn handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, [DOI: 10.24432/C50P49](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local CSV is a reformatted export of the scikit-learn subset; see `data/README.md` for details. Dataset licensing is separate from licensing of project code.
