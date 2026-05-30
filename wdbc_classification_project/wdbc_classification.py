"""
wdbc_classification.py
======================
Binary classification on the scikit-learn Breast Cancer Wisconsin (WDBC)
dataset. Trains four classifiers (SVM, Decision Tree, KNN, Random Forest),
compares their accuracy, picks the best one, and saves a confusion matrix
plus a scatter plot of the data.

Run:
    python wdbc_classification.py
"""

import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt

from sklearn import datasets, svm, tree, neighbors, ensemble
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Suppress harmless convergence warnings on small datasets
warnings.filterwarnings("ignore", category=UserWarning)

# Fix the random seed so results are reproducible every run
RANDOM_STATE = 42


# ----------------------------------------------------------------
#  Small print helpers — keeps the terminal output tidy
# ----------------------------------------------------------------

def print_header(text):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def print_subheader(text):
    print(f"\n--- {text} ---")


# ----------------------------------------------------------------
#  STEP 2 — Load the dataset and print the required info
# ----------------------------------------------------------------

def load_and_inspect_dataset():
    """Load the WDBC dataset and print the four pieces of info Step 2 asks for."""
    print_header("STEP 2 — Loading the Breast Cancer (WDBC) Dataset")

    wdbc = datasets.load_breast_cancer()
    X = wdbc.data
    y = wdbc.target

    # Validation — make sure the dataset actually loaded properly
    if X is None or y is None or X.size == 0:
        print("[ERROR] Dataset failed to load. Check your scikit-learn install.")
        sys.exit(1)

    if X.shape[0] != y.shape[0]:
        print("[ERROR] Mismatch between number of samples and labels.")
        sys.exit(1)

    print("Data shape:        ", X.shape)
    print("Target shape:      ", y.shape)
    print("Target names:      ", wdbc.target_names)
    print("First 5 features:  ", wdbc.feature_names[:5])

    # Extra info — useful for the report and shows the student understood the data
    n_malignant = int(np.sum(y == 0))
    n_benign    = int(np.sum(y == 1))
    print(f"\nClass balance:      malignant = {n_malignant}, benign = {n_benign}")

    return wdbc, X, y


# ----------------------------------------------------------------
#  STEP 3 — Train the default SVM and print accuracy/precision/recall
# ----------------------------------------------------------------

def train_default_classifier(X_train, X_test, y_train, y_test):
    """Train the default SVM (the example in the assignment) on the train split,
    evaluate on the test split, and print the three required metrics."""
    print_header("STEP 3 — Default Classifier (SVM) Metrics")

    model = svm.SVC()
    model.fit(X_train, y_train)
    predict = model.predict(X_test)

    accuracy  = accuracy_score(y_test, predict)
    precision = precision_score(y_test, predict)
    recall    = recall_score(y_test, predict)
    f1        = f1_score(y_test, predict)   # bonus metric for the report

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    return model


# ----------------------------------------------------------------
#  STEP 4 — Train and compare four classifiers
# ----------------------------------------------------------------

def compare_classifiers(X_train, X_test, y_train, y_test):
    """Train each classifier, print its accuracy, return a dict of results."""
    print_header("STEP 4 — Comparing Four Classifiers")

    # The four models the assignment lists as options
    models = {
        "SVM":           svm.SVC(),
        "Decision Tree": tree.DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN":           neighbors.KNeighborsClassifier(),
        "Random Forest": ensemble.RandomForestClassifier(random_state=RANDOM_STATE),
    }

    results = {}
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            results[name] = {
                "model":     model,
                "accuracy":  acc,
                "precision": precision_score(y_test, y_pred),
                "recall":    recall_score(y_test, y_pred),
                "f1":        f1_score(y_test, y_pred),
                "y_pred":    y_pred,
            }
            print(f"{name} Accuracy: {acc:.4f}")
        except Exception as exc:
            print(f"[ERROR] {name} failed to train: {exc}")

    if not results:
        print("[ERROR] No classifier trained successfully. Cannot continue.")
        sys.exit(1)

    return results


# ----------------------------------------------------------------
#  STEP 5 — Find the best classifier automatically
# ----------------------------------------------------------------

def find_best_classifier(results):
    """Pick whichever model has the highest accuracy. Tie-breaker = name order."""
    print_header("STEP 5 — Best Classifier (Automatic Selection)")

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best = results[best_name]

    print(f"Best classifier: {best_name}")
    print(f"  Accuracy : {best['accuracy']:.4f}")
    print(f"  Precision: {best['precision']:.4f}")
    print(f"  Recall   : {best['recall']:.4f}")
    print(f"  F1-score : {best['f1']:.4f}")

    return best_name, best


# ----------------------------------------------------------------
#  STEP 6 — Confusion matrix plot
# ----------------------------------------------------------------

def plot_confusion_matrix(y_test, y_pred, classifier_name, target_names):
    """Save a labelled confusion matrix as wdbc_classification_matrix.png."""
    print_header("STEP 6 — Confusion Matrix Visualization")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")

    ax.set_title(f"Confusion Matrix — {classifier_name}\n"
                 f"(Test set, n={len(y_test)})", fontsize=12, fontweight="bold")
    plt.tight_layout()

    out = "wdbc_classification_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")

    # Print breakdown — helps when writing the short report
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Negatives : {tn}    False Positives: {fp}")
    print(f"  False Negatives: {fn}    True Positives : {tp}")


# ----------------------------------------------------------------
#  STEP 7 — Scatter plot of two features
# ----------------------------------------------------------------

def plot_scatter(wdbc, X, y):
    """Save a 2-feature scatter coloured by class. Uses the first two features
    (mean radius and mean texture) — these are the most commonly used pair
    in textbook visualizations of this dataset."""
    print_header("STEP 7 — Scatter Plot of the Data")

    feature_a, feature_b = 0, 1   # mean radius, mean texture

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot each class with its own colour and marker
    for class_value, color, marker, label in [
        (0, "#E53935", "o", wdbc.target_names[0]),   # malignant
        (1, "#1E88E5", "^", wdbc.target_names[1]),   # benign
    ]:
        mask = (y == class_value)
        ax.scatter(
            X[mask, feature_a],
            X[mask, feature_b],
            c=color, marker=marker, s=45,
            alpha=0.7, edgecolors="white", linewidths=0.6,
            label=label,
        )

    ax.set_title("Breast Cancer Dataset — Feature Scatter Plot",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel(wdbc.feature_names[feature_a].title())
    ax.set_ylabel(wdbc.feature_names[feature_b].title())
    ax.legend(title="Diagnosis", loc="best")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    out = "wdbc_classification_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


# ----------------------------------------------------------------
#  MAIN
# ----------------------------------------------------------------

def main():
    print_header("WDBC BINARY CLASSIFICATION PROJECT")

    # Step 2 — load
    wdbc, X, y = load_and_inspect_dataset()

    # Train/test split + feature scaling.
    # Scaling matters: SVM and KNN are distance-based, so raw features with
    # huge ranges (like "mean area" in the hundreds) would dominate.
    # Decision Tree and Random Forest don't need scaling, but applying it
    # uniformly keeps the comparison fair.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print_subheader("Train/Test Split")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples : {X_test.shape[0]}")
    print("Features scaled using StandardScaler (mean=0, std=1).")

    # Step 3 — default classifier
    train_default_classifier(X_train_s, X_test_s, y_train, y_test)

    # Step 4 — compare 4 classifiers
    results = compare_classifiers(X_train_s, X_test_s, y_train, y_test)

    # Step 5 — find best
    best_name, best = find_best_classifier(results)

    # Step 6 — confusion matrix of the best model
    plot_confusion_matrix(y_test, best["y_pred"], best_name, wdbc.target_names)

    # Step 7 — scatter plot of the dataset
    plot_scatter(wdbc, X, y)

    print_header("Done — All output files generated.")
    print("  wdbc_classification_matrix.png")
    print("  wdbc_classification_scatter.png")


if __name__ == "__main__":
    main()
