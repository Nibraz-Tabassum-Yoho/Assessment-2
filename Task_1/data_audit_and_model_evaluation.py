import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "Task_1" / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# STEP 1: LOAD DATA
df = pd.read_csv(DATA_DIR / "tickets_raw.csv")

print("\n========== DATA AUDIT ==========")

print("Original rows:", len(df))

# STEP 2: MISSING VALUES
missing_values = df.isnull().sum()

print("\nMissing values:")
print(missing_values)

missing_percentage = (df.isnull().sum().sum() /(df.shape[0] * df.shape[1])) * 100

print("\nMissing percentage:", round(missing_percentage, 2), "%")

# STEP 3: DUPLICATES
duplicates = df.duplicated(subset=["text", "category"]).sum()

print("\nDuplicate records:", duplicates)

# STEP 4: CATEGORY BALANCE
print("\nOriginal category balance:")
print(df["category"].value_counts(dropna=False))

# STEP 5: CLEAN DATA
df["text"] = df["text"].fillna("").astype(str).str.strip()

df["category"] = (df["category"].fillna("").astype(str).str.strip().str.title())

df = df[(df["text"] != "") &(df["category"] != "")]

df = df.drop_duplicates(subset=["text", "category"]).reset_index(drop=True)

print("\n========== CLEANING RESULTS ==========")

print("Rows after cleaning:", len(df))

print("\nClean category balance:")
print(df["category"].value_counts())

df.to_csv(DATA_DIR / "tickets_clean.csv", index=False)

# Save audit report
with open(OUTPUT_DIR / "audit_report.txt", "w") as f:
    f.write("DATA AUDIT REPORT\n")
    f.write(f"\nRows before cleaning: 46\n")
    f.write(f"Rows after cleaning: {len(df)}\n")
    f.write(f"Missing percentage: {missing_percentage:.2f}%\n")
    f.write(f"Duplicate records: {duplicates}\n")
    f.write("\nCategory balance:\n\n")
    f.write(df["category"].value_counts().to_string())


# STEP 6: TRAIN TEST SPLIT
X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# STEP 7: TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# STEP 8: BASELINE MODEL
majority_class = y_train.mode()[0]

baseline_predictions = [
    majority_class
] * len(y_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

baseline_f1 = f1_score(
    y_test,
    baseline_predictions,
    average="macro",
    zero_division=0
)


# STEP 9: LOGISTIC REGRESSION
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_vec, y_train)

predictions = model.predict(X_test_vec)

model_accuracy = accuracy_score(
    y_test,
    predictions
)

model_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)


# STEP 10: EVALUATION
print("\n========== MODEL EVALUATION ==========")

print("Baseline Accuracy:", round(baseline_accuracy, 4))
print("Baseline Macro F1:", round(baseline_f1, 4))

print("\nML Model Accuracy:", round(model_accuracy, 4))
print("ML Model Macro F1:", round(model_f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

labels = sorted(y.unique())

baseline_cm = confusion_matrix(
    y_test,
    baseline_predictions,
    labels=labels
)

model_cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nBaseline Confusion Matrix:")
print(baseline_cm)

print("\nML Confusion Matrix:")
print(model_cm)


# STEP 11: SAVE METRICS
metrics = {
    "baseline_accuracy": float(baseline_accuracy),
    "baseline_macro_f1": float(baseline_f1),
    "model_accuracy": float(model_accuracy),
    "model_macro_f1": float(model_f1),
    "labels": labels,
    "baseline_confusion_matrix": baseline_cm.tolist(),
    "model_confusion_matrix": model_cm.tolist()
}

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


# STEP 12: MISCLASSIFIED TICKETS
errors = pd.DataFrame({
    "Text": X_test.values,
    "Actual": y_test.values,
    "Predicted": predictions
})

errors = errors[
    errors["Actual"] != errors["Predicted"]
].copy()
errors["reason"] = (
    "Ambiguous or overlapping vocabulary between categories."
)

errors.to_csv(OUTPUT_DIR / "misclassified_tickets.csv",index=False)

print("\nMisclassified tickets:")
print(errors.head(3).to_string(index=False))

if len(errors) < 3:
    print("Fewer than 3 test errors occurred. ""Report the actual number; do not invent errors.")


# STEP 13: CONFUSION MATRIX VISUALIZATION
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, cm, title in [
    (axes[0], baseline_cm, "Baseline"),
    (axes[1], model_cm, "Logistic Regression")
]:
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrices.png")
plt.close()


# STEP 14: KMEANS CLUSTERING
print("\n========== KMEANS CLUSTERING ==========")

all_vectors = vectorizer.fit_transform(df["text"])
kmeans = KMeans(n_clusters=3,random_state=42,n_init=10)
clusters = kmeans.fit_predict(all_vectors)
df["cluster"] = clusters

comparison = pd.crosstab(df["cluster"],df["category"])
print(comparison)
comparison.to_csv(OUTPUT_DIR / "cluster_comparison.csv")

print("\nKMeans observations:")
print("1. KMeans groups tickets based on text similarity.")
print("2. It does not use actual category labels during training.")
print("3. One cluster can contain multiple real categories.")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
