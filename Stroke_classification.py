"""
=============================================================================
QUESTION 2 — PREDICTING STROKE RISK
Decision Tree Classification Model
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)


# =============================================================================
# LOAD DATASET
# =============================================================================
print("=" * 60)
print("LOADING DATASET...")
print("=" * 60)

df = pd.read_csv(
    r"C:\Users\JOHANN\Downloads\Project Datasets\stroke.csv",
    low_memory=False
)

print(f"\nDataset shape : {df.shape}")
print(f"Columns       : {df.columns.tolist()}")
print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")


# =============================================================================
# BULLET 1: HANDLE MISSING VALUES 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 1: HANDLE MISSING VALUES")
print("=" * 60)

print("\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Drop the 'id' column — unique identifier, not a predictor
df.drop(columns=['id'], inplace=True)
print("\n  'id' column dropped (unique identifier, not a predictor)")

# 'bmi' is the only column with missing values
# Fill with median — robust to the skewed distribution of BMI
df['bmi'].fillna(df['bmi'].median(), inplace=True)

print(f"\nTotal missing values after imputation: {df.isnull().sum().sum()}")
print("✔ Missing values handled!")


# =============================================================================
# BULLET 2: ENCODE CATEGORICAL VARIABLES 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 2: ENCODING CATEGORICAL VARIABLES")
print("=" * 60)

cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns found: {cat_cols}")

# ── Binary Encoding: gender ──────────────────────────────────────
# Male = 1, Female = 0
# 'Other' is extremely rare — mapped to 0 to avoid noise
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0, 'Other': 0}).fillna(0).astype(int)
print("\n  'gender'         → Binary encoded  (Male=1, Female=0)")

# ── Binary Encoding: ever_married ───────────────────────────────
df['ever_married'] = df['ever_married'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
print("  'ever_married'   → Binary encoded  (Yes=1, No=0)")

# ── Binary Encoding: Residence_type ─────────────────────────────
df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0}).fillna(0).astype(int)
print("  'Residence_type' → Binary encoded  (Urban=1, Rural=0)")

# ── Ordinal Encoding: work_type ─────────────────────────────────
# Already described in the question as numeric codes
work_map = {
    'Private': 0, 'Self-employed': 1,
    'Govt_job': 2, 'children': 3, 'Never_worked': 4
}
df['work_type'] = df['work_type'].map(work_map).fillna(0).astype(int)
print("  'work_type'      → Ordinal encoded (Private=0, Self-employed=1, Govt=2, Children=3, Never=4)")

# ── One-Hot Encoding: smoking_status ────────────────────────────
# Unordered categories — no natural numeric ranking exists
print(f"\n  'smoking_status' unique values: {df['smoking_status'].unique()}")
smoking_dummies = pd.get_dummies(df['smoking_status'], prefix='smoke', drop_first=True)
df = pd.concat([df.drop(columns=['smoking_status']), smoking_dummies], axis=1)
print(f"  'smoking_status' → One-Hot Encoded ({smoking_dummies.shape[1]} new columns added)")

print(f"\nDataset shape after encoding: {df.shape}")
print("✔ Encoding complete!")


# =============================================================================
# BULLET 3: SEPARATE X (PREDICTORS) AND y (TARGET) 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 3: SEPARATE PREDICTORS (X) AND TARGET (y)")
print("=" * 60)

target = 'stroke'
X = df.drop(columns=[target])
y = df[target].values

print(f"\nTarget variable   : '{target}'")
print(f"  Class 0 (No Stroke) : {(y == 0).sum():,} patients ({(y==0).mean()*100:.1f}%)")
print(f"  Class 1 (Stroke)    : {(y == 1).sum():,} patients ({(y==1).mean()*100:.1f}%)")
print(f"\nPredictor matrix X: {X.shape[0]:,} rows × {X.shape[1]} columns")
print(f"Predictor columns : {X.columns.tolist()}")
print("\n✔ X and y separated!")


# =============================================================================
# BULLET 4: FEATURE SELECTION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 4: FEATURE SELECTION")
print("=" * 60)

# ── Point-Biserial / Pearson Correlation with binary target ──────
correlations     = X.corrwith(pd.Series(y, name=target)).abs()
correlations     = correlations.sort_values(ascending=False)

print("\nAll features ranked by absolute correlation with 'stroke':")
print(correlations.round(4).to_string())

# Retain features with correlation > 0.02 (removes near-zero signal features)
selected_features = correlations[correlations > 0.02].index.tolist()

print(f"\n✔ Selected {len(selected_features)} features (|r| > 0.02):")
for i, feat in enumerate(selected_features, 1):
    print(f"   {i}. {feat:<30} |r| = {correlations[feat]:.4f}")

X = X[selected_features]
print("\n✔ Feature selection complete!")


# =============================================================================
# BULLET 5: FEATURE STANDARDISATION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 5: FEATURE STANDARDISATION")
print("=" * 60)

# Manual Z-score standardisation (no sklearn StandardScaler)
# Formula: X_scaled = (X - mean) / std
X_values = X.values.astype(float)
X_mean   = X_values.mean(axis=0)
X_std    = X_values.std(axis=0)
X_std[X_std == 0] = 1               # avoid division by zero

X_scaled = (X_values - X_mean) / X_std

print("\nStandardisation applied (Z-score, from scratch):")
print(f"  {'Feature':<30} {'Mean (before)':>15} {'Std (before)':>13}")
print("  " + "-" * 60)
for i, feat in enumerate(selected_features):
    print(f"  {feat:<30} {X_mean[i]:>15.4f} {X_std[i]:>13.4f}")

print(f"\nAfter scaling: feature means ≈ 0, std ≈ 1")
print("✔ Feature standardisation complete!")


# =============================================================================
# BULLET 6: TRAIN / TEST SPLIT 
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
print("✔ Train/test split complete!")


# =============================================================================
# BULLET 7: TRAIN DECISION TREE MODEL 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 7: TRAIN DECISION TREE MODEL")
print("=" * 60)

# max_depth=4 keeps the tree interpretable while avoiding overfitting
# class_weight='balanced' handles the class imbalance (few stroke cases)
# criterion='gini' measures node impurity — standard for classification
dt_model = DecisionTreeClassifier(
    max_depth     = 4,
    criterion     = 'gini',
    class_weight  = 'balanced',
    random_state  = 42
)

dt_model.fit(X_train, y_train)

print(f"\nDecision Tree trained successfully!")
print(f"  Criterion     : {dt_model.criterion}")
print(f"  Max depth     : {dt_model.max_depth}")
print(f"  Tree depth    : {dt_model.get_depth()}")
print(f"  No. of leaves : {dt_model.get_n_leaves()}")
print(f"  Class weight  : balanced (handles stroke class imbalance)")
print("✔ Model training complete!")


# =============================================================================
# BULLET 8: MODEL EVALUATION — CLASSIFICATION METRICS 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 8: MODEL EVALUATION")
print("=" * 60)

y_pred       = dt_model.predict(X_test)
y_pred_train = dt_model.predict(X_train)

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
print(f"{'Precision (Stroke=1)':<30} {'—':>10} {precision:>10.4f}")
print(f"{'Recall (Stroke=1)':<30} {'—':>10} {recall:>10.4f}")
print(f"{'F1-Score (Stroke=1)':<30} {'—':>10} {f1:>10.4f}")

print(f"\nConfusion Matrix:\n{cm}")
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

print(f"\nFull Classification Report:\n")
print(classification_report(y_test, y_pred,
      target_names=['No Stroke (0)', 'Stroke (1)']))

print(f"""
Interpretation:
  • Accuracy of {test_acc:.4f}: the model correctly classifies
    {test_acc*100:.1f}% of all test patients.
  • Recall of {recall:.4f}: the model correctly identifies {recall*100:.1f}%
    of actual stroke patients — critical in healthcare where missing
    a true stroke case (false negative) is dangerous.
  • Precision of {precision:.4f}: of patients flagged as stroke risk,
    {precision*100:.1f}% actually had a stroke.
  • F1-Score of {f1:.4f}: harmonic mean of precision and recall —
    a balanced measure useful given the class imbalance in the data.
  • class_weight='balanced' was used to prevent the model from
    ignoring the minority stroke class during training.
""")

# ── Confusion Matrix Plot ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Predicted: No Stroke', 'Predicted: Stroke'], fontsize=10)
ax.set_yticklabels(['Actual: No Stroke', 'Actual: Stroke'], fontsize=10)
ax.set_title("Confusion Matrix — Decision Tree", fontsize=12, fontweight='bold')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=14, color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()
print("✔ Confusion matrix saved as 'confusion_matrix.png'")


# =============================================================================
# BULLET 9: VISUALISE DECISION TREE USING MATPLOTLIB 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 9: DECISION TREE VISUALISATION")
print("=" * 60)

# Plot the decision tree using sklearn's built-in plot_tree + matplotlib
# This is fully self-contained — no external Graphviz installation needed
fig, ax = plt.subplots(figsize=(28, 10))
plot_tree(
    dt_model,
    feature_names = selected_features,
    class_names   = ['No Stroke', 'Stroke'],
    filled        = True,       # colour nodes by majority class
    rounded       = True,       # rounded box edges
    impurity      = True,       # show Gini impurity in each node
    fontsize      = 9,
    ax            = ax
)
ax.set_title("Decision Tree — Stroke Risk Prediction (max_depth=4)",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\decision_tree.png",
            dpi=150, bbox_inches='tight')
plt.show()

print("""
Decision Tree Structure Interpretation:
  • Each NODE shows:
      - The splitting feature and threshold used at that split
      - Gini impurity — 0.0 = pure node (all one class), 0.5 = most mixed
      - Samples — number of training patients reaching that node
      - Value — [No Stroke count, Stroke count] at that node
      - Class — the majority class predicted at that node

  • ROOT NODE (top): The first split uses the most informative feature
    (likely 'age' or 'avg_glucose_level') to divide patients into two
    broad risk groups.

  • LEAF NODES (bottom): Terminal nodes that make the final prediction.
    Blue shading = predicted No Stroke (majority class).
    Orange shading = predicted Stroke (minority class).

  • DEPTH of 4 was chosen deliberately:
      - Too shallow → underfitting (misses important patterns)
      - Too deep    → overfitting (memorises training data, poor generalisation)
      - Depth 4 gives an interpretable, balanced tree for clinical use.

  • The tree clearly shows which patient characteristics (e.g., older age,
    high glucose, hypertension) place a patient on the high-risk Stroke branch.
""")

print("✔ Decision tree saved as 'decision_tree.png'")
print("\n" + "=" * 60)
print("  ALL BULLET POINTS COMPLETE ✔")
print("=" * 60)
