Breast Cancer Diagnosis Prediction
A small machine learning project where I predict whether a breast tumour is malignant or benign using the Wisconsin Diagnostic Breast Cancer dataset. I did it to practice the full workflow: checking the data, exploring it with plots, training models and comparing them properly.
Dataset
569 samples, 30 numeric features (measurements of cell nuclei such as radius, texture, area, concavity)
212 malignant and 357 benign cases
No missing values or duplicates
Loaded directly from sklearn.datasets.load_breast_cancer (original source: UCI Machine Learning Repository). A CSV copy is in data/.
What I did
Checked data quality and class balance
EDA: histograms, boxplots and a correlation heatmap
Stratified 80/20 train-test split, with scaling done inside a pipeline to avoid data leakage
Trained Logistic Regression, KNN and Random Forest, with 5-fold cross-validation
Compared the models on the test set and looked at feature importance
Results (test set, 114 samples)
Model
Accuracy
Precision
Recall
F1
ROC-AUC
Logistic Regression
0.9825
0.9861
0.9861
0.9861
0.9954
KNN
0.9737
0.9600
1.0000
0.9796
0.9884
Random Forest
0.9474
0.9583
0.9583
0.9583
0.9937
Logistic Regression did best. The most important features were worst perimeter, worst area and worst concave points, which fits what the plots showed: malignant tumours are larger and have a more irregular shape.
The test set is small, so a couple of samples can change these numbers a lot.
Files
breast_cancer_analysis.ipynb: the full analysis with outputs
data/: dataset and model results (created when the notebook runs)
images/: saved plots (created when the notebook runs)
breast_cancer_analysis.py: same analysis as a plain Python script
Running it
git clone https://github.com/Tejhub24/breast-cancer-prediction.git
cd breast-cancer-prediction
pip install -r requirements.txt
jupyter notebook breast_cancer_analysis.ipynb
Things I want to try next
Hyperparameter tuning with GridSearchCV
SVM and Gradient Boosting
Look at the decision threshold, since missing a malignant case is worse than a false alarm
A small Streamlit app
This is only a learning project and should not be used for any medical decision.
Sai Bhuvan Tej | github.com/Tejhub24
"""
Breast Cancer Diagnosis Prediction
Sai Bhuvan Tej

Run:  python breast_cancer_analysis.py
Plots are saved in images/, data in data/.
"""


# # Breast Cancer Diagnosis Prediction
#
# Sai Bhuvan Tej
#
# In this notebook I explore the Wisconsin Diagnostic Breast Cancer dataset and train a few classification models to predict whether a tumour is malignant or benign from measurements of the cell nuclei.
#
# What I do here:
# 1. Check the data quality
# 2. Explore the data with plots
# 3. Train Logistic Regression, KNN and Random Forest
# 4. Compare them and see which features matter most
#
# The dataset comes with scikit-learn (originally from the UCI repository), so no download is needed.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)

sns.set_style("whitegrid")
SEED = 42

import os
os.makedirs("data", exist_ok=True)
print(os.makedirs("images", exist_ok=True))


# ## 1. Loading the data

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()

# in this dataset target 0 = malignant and 1 = benign
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
df.to_csv("data/breast_cancer.csv", index=False)
print(df.head())

print("Rows, columns:", df.shape)
df.info()


# There are 569 rows and 30 numeric features (mean, standard error and "worst" value of 10 measurements like radius, texture, area and concavity), plus the target.


# ## 2. Data quality checks

print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print()
print(df["diagnosis"].value_counts())


# No missing values or duplicates, so no cleaning was needed. The classes are a bit imbalanced (about 63% benign), so I will use a stratified split later to keep the same ratio in train and test.

print(df.drop(columns=["target"]).describe().T.head(10))


# ## 3. Exploratory Data Analysis

plt.figure(figsize=(5, 4))
ax = sns.countplot(data=df, x="diagnosis", hue="diagnosis", order=["Malignant", "Benign"],
                   palette=["#d9534f", "#5cb85c"], legend=False)
ax.bar_label(ax.containers[0])
plt.title("Class distribution")
plt.xlabel("")
plt.tight_layout()
plt.savefig("images/01_class_distribution.png", dpi=150)
plt.show()

cols = ["mean radius", "mean texture", "mean perimeter", "mean concavity", "mean concave points", "mean area"]

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flatten(), cols):
    sns.histplot(data=df, x=col, hue="diagnosis", kde=True, bins=30,
                 palette={"Malignant": "#d9534f", "Benign": "#5cb85c"}, ax=ax)
    ax.set_title(col)
plt.suptitle("Feature distributions by diagnosis", fontsize=14)
plt.tight_layout()
plt.savefig("images/02_feature_distributions.png", dpi=150)
plt.show()


# Malignant tumours generally have a larger radius, perimeter and area, and higher concavity. Mean texture overlaps a lot between the two classes, so it will probably not be very useful on its own.

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, ["mean radius", "mean area", "mean concavity", "mean smoothness"]):
    sns.boxplot(data=df, x="diagnosis", y=col, hue="diagnosis", order=["Malignant", "Benign"],
                palette=["#d9534f", "#5cb85c"], legend=False, ax=ax)
    ax.set_xlabel("")
plt.suptitle("Boxplots of a few features", fontsize=14)
plt.tight_layout()
plt.savefig("images/03_boxplots.png", dpi=150)
plt.show()


# There are some outliers, mostly large malignant tumours. I decided to keep them since they look like real values and not errors.

mean_cols = [c for c in df.columns if c.startswith("mean ")]

plt.figure(figsize=(10, 8))
sns.heatmap(df[mean_cols + ["target"]].corr(), cmap="coolwarm", center=0,
            annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Correlation heatmap (mean features)")
plt.tight_layout()
plt.savefig("images/04_correlation_heatmap.png", dpi=150)
plt.show()

corr_with_target = df.drop(columns=["diagnosis"]).corr()["target"].drop("target")
print(corr_with_target.sort_values(key=abs, ascending=False).head(8).round(3))


# Radius, perimeter and area are very highly correlated with each other (they all measure size), which makes sense. The features most related to the diagnosis are the "worst" and "mean" concave points and the perimeter / radius features. The correlation is negative because benign is coded as 1.


# ## 4. Building the models

X = df[data.feature_names]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

print("Train:", X_train.shape, " Test:", X_test.shape)


# I put the scaler inside a pipeline so it is fitted only on the training data in each fold. Random Forest does not need scaling.

models = {
    "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "KNN": Pipeline([("scaler", StandardScaler()),
                     ("model", KNeighborsClassifier(n_neighbors=7))]),
    "Random Forest": Pipeline([("model", RandomForestClassifier(n_estimators=300, random_state=SEED))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"{name:20s} CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")


# ## 5. Evaluation on the test set

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append([name,
                 accuracy_score(y_test, pred),
                 precision_score(y_test, pred),
                 recall_score(y_test, pred),
                 f1_score(y_test, pred),
                 roc_auc_score(y_test, prob)])

results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
results = results.set_index("Model").round(4)
results.to_csv("data/model_results.csv")
print(results)


# Logistic Regression gave the best F1 and accuracy. KNN had perfect recall (it did not miss any benign case) but lower precision. Random Forest was slightly behind, which I did not expect, but the dataset is small and the classes are almost linearly separable so a simple model works well.

best = models["Logistic Regression"]
print(classification_report(y_test, best.predict(X_test), target_names=["Malignant", "Benign"]))

ConfusionMatrixDisplay.from_estimator(best, X_test, y_test,
                                      display_labels=["Malignant", "Benign"], cmap="Blues")
plt.title("Confusion matrix - Logistic Regression")
plt.tight_layout()
plt.savefig("images/05_confusion_matrix.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(6, 5))
for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
ax.set_title("ROC curves")
plt.tight_layout()
plt.savefig("images/06_roc_curves.png", dpi=150)
plt.show()


# ## 6. Which features matter most?

rf = models["Random Forest"].named_steps["model"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

plt.figure(figsize=(7, 5))
sns.barplot(x=importances.values, y=importances.index, color="#337ab7")
plt.title("Top 10 feature importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("images/07_feature_importance.png", dpi=150)
plt.show()


# ## 7. Conclusion
#
# - Logistic Regression was the best model, with about 98% accuracy and a ROC-AUC of 0.995 on the test set.
# - The worst perimeter, worst area and worst concave points are the most important features. This matches what I saw in the EDA (malignant tumours are bigger and more irregular).
# - Only 2 out of 114 test samples were misclassified... but with a test set this small one or two samples change the numbers noticeably, so I would not claim the models are very different from each other.
#
# **Limitations / next steps**
# - Small dataset, so results may not hold on other data.
# - I did not tune hyperparameters. Next I want to try `GridSearchCV` and models like SVM and Gradient Boosting.
# - In a medical setting recall for the malignant class matters most, so I would also look at the decision threshold.
#
# *This is a learning project and not a medical tool.*
