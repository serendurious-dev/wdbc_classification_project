# WDBC Classification Project

## Project Title
Breast Cancer Wisconsin (WDBC) Binary Classification

## Project Purpose
The goal of this project is to build a small machine learning program that can look at the features of a breast tumor sample and predict whether it is **malignant** or **benign**. Since the answer is one of only two classes, this is a binary classification problem.

I trained and compared four different classifiers from scikit-learn to see which one works best for this dataset, then picked the best one automatically based on accuracy.

## Dataset Used
The built-in **Breast Cancer Wisconsin Diagnostic (WDBC)** dataset from scikit-learn.

- 569 samples
- 30 numeric features (mean radius, mean texture, mean perimeter, etc.)
- 2 target classes: `malignant` (0) and `benign` (1)
- Class balance: 212 malignant, 357 benign

Loaded with one line:
```python
from sklearn import datasets
wdbc = datasets.load_breast_cancer()
```

## How to Install Requirements
1. Make sure Python 3.9 or newer is installed.
2. Open a terminal in this project folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   ```

This installs scikit-learn, matplotlib, and numpy.

## How to Run the Code
From inside the `wdbc_classification_project` folder, run:

```bash
python wdbc_classification.py
```

The script will print all the required information to the terminal (data shape, target names, accuracy of each classifier, etc.) and save two PNG files to the same folder.

## Output Files
After running the script you should see these files in the folder:

| File | What it contains |
|---|---|
| `wdbc_classification.py` | The main source code |
| `wdbc_classification_matrix.png` | Confusion matrix of the best classifier |
| `wdbc_classification_scatter.png` | Scatter plot of two features coloured by class |
| `short_report.txt` | Answers to the report questions |
| `requirements.txt` | List of Python libraries needed |
| `README.md` | This file |
| `LICENSE` | MIT license for open-source sharing |

## Best Classifier Result
After comparing all four classifiers on the same 80/20 train-test split (with `random_state=42` for reproducibility), the best result was:

| Classifier | Accuracy |
|---|---|
| **SVM** | **0.9825** |
| KNN | 0.9561 |
| Random Forest | 0.9561 |
| Decision Tree | 0.9123 |

**Best classifier: SVM**
- Accuracy: 0.9825
- Precision: 0.9861
- Recall: 0.9861
- F1-score: 0.9861

Out of 114 test samples, the SVM model only made 2 mistakes (1 false positive and 1 false negative), which is a really good result for a small project like this.

## Notes
- I applied `StandardScaler` to the features before training because SVM and KNN are distance-based and very sensitive to feature scale. Decision trees don't strictly need this, but I applied it uniformly so the comparison stays fair.
- I used `stratify=y` in the train-test split to make sure both classes are represented in similar proportions in the test set.
- The random seed is fixed at 42, so the numbers above should be the same every time you run the code.
