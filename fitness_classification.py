"""
=============================================================================
QUESTION 3.1 — PREDICTING FITNESS FOR HIGH-INTENSITY TRAINING
Multilayer Perceptron (MLP) Classification Model
=============================================================================
Dataset : fitness_test.csv
Target  : target (1 = Fit, 0 = Not Fit)
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)


# =============================================================================
# BULLET 1: LOADING DATA 
# =============================================================================
print("=" * 60)
print("BULLET 1: LOADING DATA")
print("=" * 60)

df = pd.read_csv(
    r"C:\Users\JOHANN\Downloads\Project Datasets\fitness_test.csv",
    low_memory=False
)

print(f"\nDataset shape  : {df.shape}")
print(f"Columns        : {df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head().to_string()}")
print(f"\nData types:\n{df.dtypes.to_string()}")
print(f"\nMissing values:\n{df.isnull().sum().to_string()}")
print(f"\nTarget distribution:\n{df['target'].value_counts().to_string()}")
print("\n✔ Data loaded successfully!")


# =============================================================================
# BULLET 2: ENCODE CATEGORICAL COLUMNS 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 2: ENCODE CATEGORICAL COLUMNS")
print("=" * 60)

cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns found: {cat_cols}")

# Handle missing values before encoding
for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

for col in df.select_dtypes(include=['object']).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

# ── sex: Binary encoding (Male=1, Female=0) ──────────────────────
if 'sex' in df.columns:
    if df['sex'].dtype == object:
        df['sex'] = df['sex'].map({'Male': 1, 'Female': 0,
                                   'M': 1, 'F': 0}).fillna(0).astype(int)
        print("\n  'sex' → Binary encoded (Male=1, Female=0)")
    else:
        print(f"\n  'sex' → Already numeric ({df['sex'].unique()}), no encoding needed")

# ── thal: One-Hot Encoding (unordered categorical) ───────────────
if 'thal' in df.columns:
    if df['thal'].dtype == object:
        thal_dummies = pd.get_dummies(df['thal'], prefix='thal', drop_first=True)
        df = pd.concat([df.drop(columns=['thal']), thal_dummies], axis=1)
        print(f"  'thal' → One-Hot Encoded ({thal_dummies.shape[1]} new columns)")
    else:
        print(f"  'thal' → Already numeric, no encoding needed")

# ── cp: One-Hot Encoding (chest pain type — unordered) ───────────
if 'cp' in df.columns:
    if df['cp'].dtype == object:
        cp_dummies = pd.get_dummies(df['cp'], prefix='cp', drop_first=True)
        df = pd.concat([df.drop(columns=['cp']), cp_dummies], axis=1)
        print(f"  'cp'   → One-Hot Encoded ({cp_dummies.shape[1]} new columns)")
    else:
        print(f"  'cp'   → Already numeric, no encoding needed")

# ── restecg: One-Hot Encoding (resting ECG results) ──────────────
if 'restecg' in df.columns:
    if df['restecg'].dtype == object:
        restecg_dummies = pd.get_dummies(df['restecg'], prefix='restecg', drop_first=True)
        df = pd.concat([df.drop(columns=['restecg']), restecg_dummies], axis=1)
        print(f"  'restecg' → One-Hot Encoded ({restecg_dummies.shape[1]} new columns)")
    else:
        print(f"  'restecg' → Already numeric, no encoding needed")

# ── Any remaining object columns: One-Hot Encode ─────────────────
remaining_cat = df.select_dtypes(include=['object']).columns.tolist()
for col in remaining_cat:
    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
    df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
    print(f"  '{col}' → One-Hot Encoded ({dummies.shape[1]} new columns)")

print(f"\nDataset shape after encoding: {df.shape}")
print("\n✔ Encoding complete!")


# =============================================================================
# BULLET 3: PLOT TARGET CLASS DISTRIBUTION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 3: PLOTTING TARGET CLASS DISTRIBUTION")
print("=" * 60)

target_counts  = df['target'].value_counts().sort_index()
target_labels  = ['Not Fit (0)', 'Fit (1)']
target_colors  = ['#d62728', '#2ca02c']

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Target Class Distribution — Fitness for High-Intensity Training",
             fontsize=14, fontweight='bold')

# ── Bar chart ────────────────────────────────────────────────────
bars = axes[0].bar(target_labels, target_counts.values,
                   color=target_colors, edgecolor='white', width=0.5)
axes[0].set_xlabel("Class", fontsize=11)
axes[0].set_ylabel("Number of Individuals", fontsize=11)
axes[0].set_title("Class Count", fontsize=12, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars, target_counts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 2, str(val),
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

# ── Pie chart ────────────────────────────────────────────────────
axes[1].pie(target_counts.values, labels=target_labels,
            colors=target_colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11})
axes[1].set_title("Class Proportion", fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\target_distribution.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("✔ Target distribution plot saved as 'target_distribution.png'")


# =============================================================================
# BULLET 4: FEATURE SELECTION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 4: FEATURE SELECTION")
print("=" * 60)

target_col = 'target'
X_all = df.drop(columns=[target_col])
y     = df[target_col].values

# Pearson correlation with target (point-biserial for binary target)
correlations     = X_all.corrwith(pd.Series(y, name=target_col)).abs()
correlations     = correlations.sort_values(ascending=False)

print("\nAll features ranked by absolute correlation with 'target':")
print(correlations.round(4).to_string())

# Retain features with |r| > 0.05
selected_features = correlations[correlations > 0.05].index.tolist()

print(f"\n✔ Selected {len(selected_features)} features (|r| > 0.05):")
for i, feat in enumerate(selected_features, 1):
    print(f"   {i}. {feat:<30} |r| = {correlations[feat]:.4f}")

X = X_all[selected_features].values.astype(float)
print("\n✔ Feature selection complete!")


# =============================================================================
# BULLET 5: FEATURE STANDARDISATION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 5: FEATURE STANDARDISATION")
print("=" * 60)

# Manual Z-score standardisation (no sklearn StandardScaler)
# MLP is sensitive to feature scale — standardisation is essential
# for gradient-based weight updates to converge correctly.
X_mean = X.mean(axis=0)
X_std  = X.std(axis=0)
X_std[X_std == 0] = 1      # avoid division by zero

X_scaled = (X - X_mean) / X_std

print("\nZ-score standardisation applied from scratch:")
print(f"  Formula  : X_scaled = (X - mean) / std")
print(f"  Result   : All features centred at mean≈0, std≈1")
print(f"  Why      : MLP uses gradient descent — unscaled features")
print(f"             cause slow or unstable convergence")
print(f"\nFeature matrix shape: {X_scaled.shape}")
print("\n✔ Standardisation complete!")


# =============================================================================
# BULLET 6: SPLIT DATA INTO TRAIN AND TEST SETS 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 6: TRAIN / TEST SPLIT")
print("=" * 60)

np.random.seed(42)
n       = X_scaled.shape[0]
indices = np.random.permutation(n)
split   = int(0.8 * n)

train_idx = indices[:split]
test_idx  = indices[split:]

X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
y_train, y_test = y[train_idx],        y[test_idx]

print(f"\n  Total samples  : {n:,}")
print(f"  Training set   : {X_train.shape[0]:,} samples (80%)")
print(f"  Test set       : {X_test.shape[0]:,} samples (20%)")
print("\n✔ Train/test split complete!")


# =============================================================================
# BULLET 7: TRAIN MLP MODEL 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 7: TRAIN MLP MODEL")
print("=" * 60)

# Architecture:
# - 2 hidden layers: (64, 32) neurons
#   Layer 1 (64 neurons): learns complex combinations of health metrics
#   Layer 2 (32 neurons): refines those patterns before final classification
# - Activation: ReLU — avoids vanishing gradient, fast convergence
# - Solver: adam — adaptive learning rate, efficient for this dataset size
# - max_iter=500: enough iterations for convergence on this dataset

mlp_model = MLPClassifier(
    hidden_layer_sizes = (64, 32),
    activation         = 'relu',
    solver             = 'adam',
    max_iter           = 500,
    random_state       = 42,
    early_stopping     = True,     # stop if validation loss stops improving
    validation_fraction= 0.1,      # 10% of training set used for validation
    n_iter_no_change   = 20        # patience before early stopping
)

mlp_model.fit(X_train, y_train)

print(f"\nMLP Model Architecture:")
print(f"  Input layer        : {X_train.shape[1]} features")
print(f"  Hidden layer 1     : 64 neurons (ReLU)")
print(f"  Hidden layer 2     : 32 neurons (ReLU)")
print(f"  Output layer       : 1 neuron  (Sigmoid — binary classification)")
print(f"  Solver             : Adam (adaptive gradient descent)")
print(f"  Iterations ran     : {mlp_model.n_iter_}")
print(f"  Best val. loss     : {mlp_model.best_validation_score_:.4f}")
print("\n✔ MLP model trained successfully!")

# ── Plot training loss curve ──────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(9, 5))
ax2.plot(mlp_model.loss_curve_, color='royalblue', linewidth=2)
ax2.set_xlabel("Iteration", fontsize=11)
ax2.set_ylabel("Training Loss", fontsize=11)
ax2.set_title("MLP Training Loss Curve", fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\mlp_loss_curve.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("✔ MLP loss curve saved as 'mlp_loss_curve.png'")


# =============================================================================
# BULLET 8: EVALUATE MODEL — CONFUSION MATRIX & CLASSIFICATION REPORT 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 8: MODEL EVALUATION")
print("=" * 60)

y_pred       = mlp_model.predict(X_test)
y_pred_train = mlp_model.predict(X_train)

# ── Metrics ───────────────────────────────────────────────────────
train_acc = accuracy_score(y_train, y_pred_train)
test_acc  = accuracy_score(y_test,  y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test,    y_pred, zero_division=0)
f1        = f1_score(y_test,        y_pred, zero_division=0)
cm        = confusion_matrix(y_test, y_pred)

print(f"\n{'Metric':<30} {'Train':>10} {'Test':>10}")
print("-" * 52)
print(f"{'Accuracy':<30} {train_acc:>10.4f} {test_acc:>10.4f}")
print(f"{'Precision (Fit=1)':<30} {'—':>10} {precision:>10.4f}")
print(f"{'Recall (Fit=1)':<30} {'—':>10} {recall:>10.4f}")
print(f"{'F1-Score (Fit=1)':<30} {'—':>10} {f1:>10.4f}")

print(f"\nFull Classification Report:\n")
print(classification_report(y_test, y_pred,
      target_names=['Not Fit (0)', 'Fit (1)']))

print(f"""
Interpretation:
  • Accuracy of {test_acc:.4f}: the model correctly classifies
    {test_acc*100:.1f}% of individuals on the test set.
  • Precision of {precision:.4f}: of those predicted as Fit,
    {precision*100:.1f}% are truly fit for high-intensity training.
  • Recall of {recall:.4f}: the model correctly identifies
    {recall*100:.1f}% of all truly fit individuals.
  • F1-Score of {f1:.4f}: balanced measure combining precision
    and recall — useful when both false positives and false
    negatives carry clinical consequences.
""")

# ── Confusion Matrix Plot ─────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Not Fit (0)', 'Fit (1)'])
disp.plot(cmap='Blues', ax=ax3, colorbar=False)
ax3.set_title("Confusion Matrix — MLP Fitness Classifier",
              fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\mlp_confusion_matrix.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("✔ Confusion matrix saved as 'mlp_confusion_matrix.png'")

print("\n" + "=" * 60)
print("  ALL BULLET POINTS COMPLETE ✔")
print("=" * 60)


