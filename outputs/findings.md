### Experiment findings
- Two standardized digit PCs retain **21.70%**; two normalized digit PCs retain **28.50%**.
- Digits: **28** PCs retain at least 95% of training variance; 20 retain **89.45%**.
- All mathematical assertions passed: orthogonality, diagonal score covariance, NumPy/scikit-learn agreement, SVD and reconstruction error identity.
- Overall CV winner: **KNN / No PCA** (macro-F1 0.9875).
- Best PCA candidate: **KNN / 40**, **40** features, held-out accuracy **98.33%**, macro-F1 **0.9830**.
- Best no-PCA baseline: **KNN**, held-out accuracy **98.33%**, macro-F1 **0.9830**.
- PCA candidate feature reduction: **37.50%**; accuracy difference versus baseline **+0.00 percentage points**.
