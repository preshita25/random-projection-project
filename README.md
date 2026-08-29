# Random Projection Classification

## Objective

Evaluate classification accuracy before and after applying Gaussian Random Projection.

## Technologies

- Python
- NumPy
- Scikit-learn
- Matplotlib

## Dataset

Scikit-learn Digits Dataset

## Workflow

1. Load dataset
2. Standardize features
3. Train KNN classifier
4. Measure baseline accuracy
5. Apply Gaussian Random Projection
6. Retrain classifier
7. Compare accuracy and training time

## Mathematical Foundation

Random Projection:

y = (1/√k) Rx

Based on the Johnson–Lindenstrauss Lemma, pairwise distances are approximately preserved after dimensionality reduction.

## Output

- Accuracy comparison
- Training time comparison
- Confusion matrices
- Bar chart visualization