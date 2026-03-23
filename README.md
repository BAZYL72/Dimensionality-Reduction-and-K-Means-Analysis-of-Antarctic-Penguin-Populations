# Unsupervised Species Identification in the Palmer Penguins Dataset

## Objective

This project applies unsupervised machine learning techniques to the Palmer Penguins dataset with the goal of identifying distinct penguin groupings in the absence of species labels. The dataset, collected at Palmer Station, Antarctica, contains morphological measurements and sex information for 332 individual penguins. Using dimensionality reduction and clustering, the analysis attempts to recover biologically meaningful structure from unlabeled observational data.

## Methodology

### Data Preprocessing

The raw dataset consists of four continuous numerical features (`culmen_length_mm`, `culmen_depth_mm`, `flipper_length_mm`, `body_mass_g`) and one categorical feature (`sex`). Preprocessing was carried out in two steps:

1. **Missing value removal**: Rows containing null values were dropped using `DataFrame.dropna()`. The cleaned dataset contains 332 complete records.

2. **One-Hot Encoding**: The categorical `sex` column was transformed into a binary numeric representation using `pandas.get_dummies()` with `drop_first=True` to avoid multicollinearity. This produces a single binary column encoding sex.

3. **Feature Scaling**: All features were standardized to zero mean and unit variance using `sklearn.preprocessing.StandardScaler`. This step is necessary to prevent features with larger numeric ranges (e.g., `body_mass_g`) from dominating the distance calculations in downstream steps.

### Dimensionality Reduction via PCA

Principal Component Analysis (PCA) was applied to the scaled feature matrix to reduce dimensionality while retaining the most informative variance structure.

The initial PCA was run with `n_components=None` to compute the full set of explained variance ratios across all components. A threshold of 0.1 (10% explained variance) was then used to select the number of components to retain:

```python
n_components = sum(pca.explained_variance_ratio_ > 0.1)
```

A second PCA was then fit using the selected number of components, producing the reduced representation `penguins_PCA` used for clustering.

### Clustering via K-Means

K-Means clustering was applied to the PCA-reduced data. To determine an appropriate number of clusters, the elbow method was used: inertia (within-cluster sum of squares) was computed for values of `k` ranging from 1 to 9, and the resulting curve was inspected visually for an inflection point.

Based on this analysis, `k=4` was selected as the final number of clusters. The K-Means model was fit with `random_state=42` for reproducibility, and cluster labels were assigned back to the original dataframe for subsequent profiling.

## Key Findings

Cluster profiles were computed by grouping the labeled data and computing per-cluster means of the three primary morphological features. The resulting cluster centroids are summarized below:

| Cluster | Culmen Length (mm) | Culmen Depth (mm) | Flipper Length (mm) |
|--------:|-------------------:|------------------:|--------------------:|
| 0       | 44.07              | 19.10             | 194.67              |
| 1       | 45.56              | 14.24             | 212.71              |
| 2       | 39.95              | 17.60             | 189.04              |
| 3       | 49.47              | 15.72             | 221.54              |

Clusters 1 and 3 exhibit longer flippers and shallower culmen depths, consistent with the morphology of Gentoo penguins. Clusters 0 and 2 show shorter flippers and greater culmen depths, more closely aligned with the Adelie and Chinstrap species profiles. The separation into four clusters, rather than the three known species, may reflect sex-based morphological dimorphism within one or more species.

## Requirements

The following Python libraries are required to run this project:

- `pandas`
- `scikit-learn`
- `matplotlib`

Install all dependencies via pip:

```bash
pip install pandas scikit-learn matplotlib
```
