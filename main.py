import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Load Dataset
digits = load_digits()

X = digits.data
y = digits.target

print("=" * 50)
print("DIGITS DATASET")
print("=" * 50)
print(f"Samples      : {X.shape[0]}")
print(f"Features     : {X.shape[1]}")
print(f"Classes      : {len(np.unique(y))}")


# 2.Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Standardization

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 4. Classification BEFORE Random Projection

knn_original = KNeighborsClassifier(n_neighbors=3)

start = time.time()
knn_original.fit(X_train_scaled, y_train)
pred_original = knn_original.predict(X_test_scaled)
time_original = time.time() - start

acc_original = accuracy_score(y_test, pred_original)


# 5. Random Projection

TARGET_DIM = 20

rp = GaussianRandomProjection(
    n_components=TARGET_DIM,
    random_state=42
)

X_train_rp = rp.fit_transform(X_train_scaled)
X_test_rp = rp.transform(X_test_scaled)


# 6. Classification AFTER Random Projection

knn_rp = KNeighborsClassifier(n_neighbors=3)

start = time.time()
knn_rp.fit(X_train_rp, y_train)
pred_rp = knn_rp.predict(X_test_rp)
time_rp = time.time() - start

acc_rp = accuracy_score(y_test, pred_rp)


# 7. Results

print("\nRESULTS")
print("-" * 50)

print(f"Original Dimensions : {X.shape[1]}")
print(f"Reduced Dimensions  : {TARGET_DIM}")

print(f"\nAccuracy Before RP : {acc_original:.4f}")
print(f"Accuracy After RP  : {acc_rp:.4f}")

print(f"\nTraining Time Before : {time_original:.6f} sec")
print(f"Training Time After  : {time_rp:.6f} sec")


# 8. Accuracy Bar Chart

plt.figure(figsize=(6,4))
plt.bar(
    ["Original", "Random Projection"],
    [acc_original, acc_rp]
)
plt.ylim(0.8,1.0)
plt.ylabel("Accuracy")
plt.title("Classification Accuracy Comparison")
plt.grid(axis="y", alpha=0.3)

for i, v in enumerate([acc_original, acc_rp]):
    plt.text(i, v+0.003, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.show()


# 9. Confusion Matrices

fig, ax = plt.subplots(1,2, figsize=(10,4))

ConfusionMatrixDisplay(
    confusion_matrix(y_test, pred_original)
).plot(ax=ax[0], colorbar=False)

ax[0].set_title("Original Features")

ConfusionMatrixDisplay(
    confusion_matrix(y_test, pred_rp)
).plot(ax=ax[1], colorbar=False)

ax[1].set_title("Random Projection")

plt.tight_layout()
plt.show()