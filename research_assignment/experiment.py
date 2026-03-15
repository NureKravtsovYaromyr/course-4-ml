import time
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline

import os
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── 1. LOAD DATA ────────────────────────────────────────────────────────────
print("[1/10] Loading IMDb dataset...")
dataset = load_dataset("imdb")

rng = np.random.default_rng(42)

train_data = dataset["train"].shuffle(seed=42).select(range(5000))
test_data  = dataset["test"].shuffle(seed=42).select(range(1000))

train_texts  = train_data["text"]
train_labels = train_data["label"]   # 0=neg, 1=pos
test_texts   = test_data["text"]
test_labels  = np.array(test_data["label"])

print(f"    Train: {len(train_texts)} samples | Test: {len(test_texts)} samples")

results = []

# ─── 2. MODEL 1 — VADER ──────────────────────────────────────────────────────
print("[2/10] Running VADER...")
analyzer = SentimentIntensityAnalyzer()

t0 = time.time()
vader_preds = []
vader_scores = []
for text in test_texts:
    score = analyzer.polarity_scores(text)["compound"]
    vader_scores.append(score)
    vader_preds.append(1 if score >= 0.05 else 0)
vader_time = time.time() - t0

vader_acc = accuracy_score(test_labels, vader_preds)
vader_f1m = f1_score(test_labels, vader_preds, average='macro')
vader_f1w = f1_score(test_labels, vader_preds, average='weighted')
# normalise compound score to [0,1] for ROC-AUC
vader_proba = (np.array(vader_scores) + 1) / 2
vader_auc   = roc_auc_score(test_labels, vader_proba)

print(f"    Accuracy={vader_acc:.4f}  F1-macro={vader_f1m:.4f}  F1-weighted={vader_f1w:.4f}  AUC={vader_auc:.4f}  time={vader_time:.2f}s")
results.append({"name": "VADER", "accuracy": vader_acc, "f1_macro": vader_f1m,
                "f1_weighted": vader_f1w, "roc_auc": vader_auc, "time_sec": vader_time})

# ─── 3. MODEL 2 — TF-IDF + LR ────────────────────────────────────────────────
print("[3/10] Fitting TF-IDF vectorizer...")
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True)
X_train = vec.fit_transform(train_texts)
X_test  = vec.transform(test_texts)

print("[4/10] Training Logistic Regression...")
lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
lr.fit(X_train, train_labels)

print("[5/10] Running LR inference...")
t0 = time.time()
lr_preds  = lr.predict(X_test)
lr_proba  = lr.predict_proba(X_test)[:, 1]
lr_time   = time.time() - t0

lr_acc = accuracy_score(test_labels, lr_preds)
lr_f1m = f1_score(test_labels, lr_preds, average='macro')
lr_f1w = f1_score(test_labels, lr_preds, average='weighted')
lr_auc = roc_auc_score(test_labels, lr_proba)

print(f"    Accuracy={lr_acc:.4f}  F1-macro={lr_f1m:.4f}  F1-weighted={lr_f1w:.4f}  AUC={lr_auc:.4f}  time={lr_time:.4f}s")
results.append({"name": "TF-IDF+LR", "accuracy": lr_acc, "f1_macro": lr_f1m,
                "f1_weighted": lr_f1w, "roc_auc": lr_auc, "time_sec": lr_time})

# ─── 4. MODEL 3 — DistilBERT ─────────────────────────────────────────────────
print("[6/10] Loading DistilBERT pipeline (CPU)...")
bert_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1,
    batch_size=32,
    truncation=True,
    max_length=512,
)

print("[7/10] Running DistilBERT inference...")
t0 = time.time()
bert_raw   = bert_pipe(list(test_texts))
bert_time  = time.time() - t0

bert_preds  = [1 if r["label"] == "POSITIVE" else 0 for r in bert_raw]
bert_proba  = [r["score"] if r["label"] == "POSITIVE" else 1 - r["score"] for r in bert_raw]

bert_acc = accuracy_score(test_labels, bert_preds)
bert_f1m = f1_score(test_labels, bert_preds, average='macro')
bert_f1w = f1_score(test_labels, bert_preds, average='weighted')
bert_auc = roc_auc_score(test_labels, bert_proba)

print(f"    Accuracy={bert_acc:.4f}  F1-macro={bert_f1m:.4f}  F1-weighted={bert_f1w:.4f}  AUC={bert_auc:.4f}  time={bert_time:.2f}s")
results.append({"name": "DistilBERT", "accuracy": bert_acc, "f1_macro": bert_f1m,
                "f1_weighted": bert_f1w, "roc_auc": bert_auc, "time_sec": bert_time})

# ─── 5. FIGURES ──────────────────────────────────────────────────────────────
model_names = [r["name"] for r in results]
colors = ["#4C72B0", "#DD8452", "#55A868"]

# fig1 — grouped bar chart of metrics
print("[8/10] Saving figures...")
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ["accuracy", "f1_macro", "f1_weighted"]
metric_labels = ["Accuracy", "F1-macro", "F1-weighted"]
x = np.arange(len(model_names))
width = 0.25
for i, (m, ml) in enumerate(zip(metrics, metric_labels)):
    vals = [r[m] for r in results]
    bars = ax.bar(x + i * width, vals, width, label=ml, color=colors[i], edgecolor='white')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', va='bottom', fontsize=9)
ax.set_xticks(x + width)
ax.set_xticklabels(model_names)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.set_title("Sentiment Analysis — Model Comparison")
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_metrics.png", dpi=150)
plt.close()

# fig2 — inference time
fig, ax = plt.subplots(figsize=(7, 5))
times = [r["time_sec"] for r in results]
bars = ax.bar(model_names, times, color=colors, edgecolor='white')
for bar, val in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.2f}s", ha='center', va='bottom', fontsize=11)
ax.set_ylabel("Inference time (seconds)")
ax.set_title("Inference Time Comparison (1000 test samples)")
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_time.png", dpi=150)
plt.close()

# fig3 — confusion matrices
all_preds = [vader_preds, lr_preds, bert_preds]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, preds, name, color in zip(axes, all_preds, model_names, colors):
    cm = confusion_matrix(test_labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
    ax.set_title(f"{name}\nAcc={accuracy_score(test_labels, preds):.3f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
fig.suptitle("Confusion Matrices", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()

# fig4 — top 20 positive/negative words (LR coefficients)
feature_names = np.array(vec.get_feature_names_out())
coefs = lr.coef_[0]
top_pos_idx = np.argsort(coefs)[-20:][::-1]
top_neg_idx = np.argsort(coefs)[:20]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, idx, title, color in [
    (axes[0], top_pos_idx, "Top 20 Positive Words", "#2ecc71"),
    (axes[1], top_neg_idx, "Top 20 Negative Words", "#e74c3c"),
]:
    words = feature_names[idx]
    vals  = coefs[idx]
    ax.barh(range(len(words)), vals, color=color, edgecolor='white')
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.set_title(title)
    ax.set_xlabel("LR coefficient")
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
fig.suptitle("Logistic Regression — Most Informative Features", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_lr_words.png", dpi=150)
plt.close()

# ─── 6. SAVE RESULTS JSON ────────────────────────────────────────────────────
print("[9/10] Saving results.json...")
output = {
    "models": results,
    "true_labels": test_labels.tolist(),
    "predictions": {
        "VADER":      [int(p) for p in vader_preds],
        "TF-IDF+LR":  [int(p) for p in lr_preds],
        "DistilBERT": [int(p) for p in bert_preds],
    },
    "test_size":  1000,
    "train_size": 5000,
}
with open(f"{OUTPUT_DIR}/results.json", "w") as f:
    json.dump(output, f, indent=2)

# ─── 7. SUMMARY TABLE ────────────────────────────────────────────────────────
print("\n[10/10] ── SUMMARY ─────────────────────────────────────────────────")
header = f"{'Model':<14} {'Accuracy':>10} {'F1-macro':>10} {'F1-weighted':>12} {'ROC-AUC':>10} {'Time(s)':>10}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['name']:<14} {r['accuracy']:>10.4f} {r['f1_macro']:>10.4f} "
          f"{r['f1_weighted']:>12.4f} {r['roc_auc']:>10.4f} {r['time_sec']:>10.4f}")
print("─" * len(header))
print("\nFiles saved:")
for f in ["fig1_metrics.png", "fig2_time.png", "fig3_confusion_matrices.png",
          "fig4_lr_words.png", "results.json"]:
    print(f"  {OUTPUT_DIR}/{f}")
