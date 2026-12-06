# Dataset provenance and schema

This local CSV was exported from scikit-learn 1.8.0 bundled digits dataset. No remote download is needed when running the notebook. The original dataset description supplied by scikit-learn is included in this directory. The UCI source dataset page identifies CC BY 4.0 as their license: https://creativecommons.org/licenses/by/4.0/. Retain attribution when redistributing the CSV.

## digits.csv

- Original: E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits* [Dataset], UCI Machine Learning Repository, DOI https://doi.org/10.24432/C50P49.
- Source page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- Distribution: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- Contains the 1,797-sample subset bundled with scikit-learn, not the entire UCI dataset or MNIST.
- 64 input columns `pixel_0_0` to `pixel_7_7`, in row-major order, represent 8×8 image intensities (integer 0–16). The final column `target` is the integer digit (0–9).
- Changes: flattened image representation as a CSV, integer pixel storage, descriptive column names, appended target. No rows were removed from the scikit-learn subset.
