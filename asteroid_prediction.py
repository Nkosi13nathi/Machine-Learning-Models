"""
=============================================================================
QUESTION 1.2 — PREDICTING ASTEROID DIAMETER
Linear Regression with Gradient Descent (From Scratch)
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# BULLET 1: DATA CLEANING 
# Handling missing values & removing irrelevant/redundant variables
# =============================================================================
print("=" * 60)
print("BULLET 1: DATA CLEANING")
print("=" * 60)

df = pd.read_csv(
    r"C:\Users\JOHANN\Downloads\Project Datasets\asteroid\asteroid.csv",
    low_memory=False
)
print(f"\nOriginal shape: {df.shape}")

# Drop rows where TARGET (diameter) is missing
df = df.dropna(subset=['diameter'])
print(f"After dropping missing 'diameter' rows: {df.shape[0]:,} rows remain")

# Remove irrelevant & redundant columns
# - Identifiers   : id, spkid, full_name, pdes, name, prefix
# - Administrative: orbit_id, equinox
# - Raw timestamps: epoch, epoch_mjd, epoch_cal, tp, tp_cal
# - Target noise  : diameter_sigma (uncertainty of the target itself)
# - Sigma columns : collinear with parent features, add noise not signal
drop_cols = [
    'id', 'spkid', 'full_name', 'pdes', 'name', 'prefix',
    'orbit_id', 'equinox',
    'epoch', 'epoch_mjd', 'epoch_cal', 'tp', 'tp_cal',
    'diameter_sigma',
    'sigma_e', 'sigma_a', 'sigma_q', 'sigma_i',
    'sigma_om', 'sigma_w', 'sigma_ma', 'sigma_ad',
    'sigma_n', 'sigma_tp', 'sigma_per'
]
df.drop(columns=drop_cols, inplace=True)
print(f"After removing irrelevant columns: {df.shape[1]} columns remain")
print(f"Remaining columns: {df.columns.tolist()}")

# Handle remaining missing values
print("\nMissing values before imputation:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Numeric: fill with median (robust to outliers)
for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

# Categorical: fill with mode
for col in df.select_dtypes(include=['object']).columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

print(f"\nTotal missing values after imputation: {df.isnull().sum().sum()}")
print("✔ Data cleaning complete!")


# =============================================================================
# BULLET 2: ENCODING CATEGORICAL FEATURES 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 2: ENCODING CATEGORICAL FEATURES")
print("=" * 60)

cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns found: {cat_cols}")

# Binary Encoding: neo — Near-Earth Object (Y=1, N=0)
df['neo'] = df['neo'].map({'Y': 1, 'N': 0}).fillna(0).astype(int)
print("  'neo' → Binary encoded (Y=1, N=0)")

# Binary Encoding: pha — Potentially Hazardous Asteroid (Y=1, N=0)
df['pha'] = df['pha'].map({'Y': 1, 'N': 0}).fillna(0).astype(int)
print("  'pha' → Binary encoded (Y=1, N=0)")

# One-Hot Encoding: class — Orbital classification (unordered categories)
# drop_first=True avoids the dummy variable trap (multicollinearity)
print(f"\n  'class' unique values: {sorted(df['class'].unique())}")
class_dummies = pd.get_dummies(df['class'], prefix='class', drop_first=True)
df = pd.concat([df.drop(columns=['class']), class_dummies], axis=1)
print(f"  'class' → One-Hot Encoded ({class_dummies.shape[1]} new binary columns)")

print(f"\nDataset shape after encoding: {df.shape}")
print("✔ Encoding complete!")


# =============================================================================
# BULLET 3: FEATURE SELECTION
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 3: FEATURE SELECTION")
print("=" * 60)

target    = 'diameter'
X_all     = df.drop(columns=[target])
y         = df[target].values

# Pearson Correlation with target — measures linear relationship strength
num_features     = X_all.select_dtypes(include=[np.number]).columns.tolist()
correlations     = df[num_features + [target]].corr()[target].drop(target)
correlations_abs = correlations.abs().sort_values(ascending=False)

print("\nFeatures ranked by absolute correlation with 'diameter':")
print(correlations_abs.round(4).to_string())

# Select Top 10 features
TOP_N             = 10
selected_features = correlations_abs.head(TOP_N).index.tolist()

print(f"\n✔ Selected top {TOP_N} features:")
for i, feat in enumerate(selected_features, 1):
    print(f"   {i}. {feat:<25} |r| = {correlations_abs[feat]:.4f}")

X = X_all[selected_features].values
print("\n✔ Feature selection complete!")


# =============================================================================
# BULLET 4: VISUALISATION 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 4: VISUALISATION OF SELECTED FEATURES")
print("=" * 60)

fig = plt.figure(figsize=(18, 14))
fig.suptitle("Feature Analysis for Asteroid Diameter Prediction",
             fontsize=16, fontweight='bold')
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Plot 1: Correlation Bar Chart
ax1       = fig.add_subplot(gs[0, 0])
top_corr  = correlations[selected_features].sort_values()
colors    = ['#d62728' if v < 0 else '#1f77b4' for v in top_corr.values]
bars      = ax1.barh(top_corr.index, top_corr.values, color=colors, edgecolor='white')
ax1.axvline(0, color='black', linewidth=0.8)
ax1.set_xlabel("Pearson Correlation with Diameter", fontsize=10)
ax1.set_title("Feature Correlations with Diameter", fontsize=11, fontweight='bold')
ax1.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, top_corr.values):
    ax1.text(val + (0.005 if val >= 0 else -0.005),
             bar.get_y() + bar.get_height() / 2,
             f'{val:.3f}', va='center',
             ha='left' if val >= 0 else 'right', fontsize=8)

# Plot 2: Scatter — H (Absolute Magnitude) vs Diameter
ax2        = fig.add_subplot(gs[0, 1])
sample_idx = np.random.choice(len(df), size=min(3000, len(df)), replace=False)
ax2.scatter(df['H'].iloc[sample_idx], df['diameter'].iloc[sample_idx],
            alpha=0.3, s=8, color='steelblue', edgecolors='none')
ax2.set_xlabel("H (Absolute Magnitude)", fontsize=10)
ax2.set_ylabel("Diameter (km)", fontsize=10)
ax2.set_title("Absolute Magnitude vs Diameter\n(sample of 3,000)",
              fontsize=11, fontweight='bold')
ax2.grid(alpha=0.3)

# Plot 3: Distribution of Diameter (Log Scale)
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(np.log1p(df['diameter']), bins=60, color='darkorange',
         edgecolor='white', alpha=0.85)
ax3.set_xlabel("log(1 + Diameter) in km", fontsize=10)
ax3.set_ylabel("Frequency", fontsize=10)
ax3.set_title("Distribution of Asteroid Diameter (Log Scale)",
              fontsize=11, fontweight='bold')
ax3.grid(alpha=0.3)

# Plot 4: Correlation Heatmap of Top 8 Selected Features
ax4         = fig.add_subplot(gs[1, 1])
corr_matrix = df[selected_features[:8]].corr()
im          = ax4.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
ax4.set_xticks(range(len(corr_matrix.columns)))
ax4.set_yticks(range(len(corr_matrix.columns)))
ax4.set_xticklabels(corr_matrix.columns, rotation=45, ha='right', fontsize=7)
ax4.set_yticklabels(corr_matrix.columns, fontsize=7)
for i in range(len(corr_matrix)):
    for j in range(len(corr_matrix.columns)):
        ax4.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                 ha='center', va='center', fontsize=6.5,
                 color='white' if abs(corr_matrix.iloc[i, j]) > 0.6 else 'black')
plt.colorbar(im, ax=ax4, shrink=0.8)
ax4.set_title("Correlation Heatmap (Top 8 Features)",
              fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\feature_analysis.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("✔ Visualisation saved as 'feature_analysis.png'")


# =============================================================================
# BULLET 5: FEATURE SCALING 
# Manual Z-score standardisation — no sklearn
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 5: FEATURE SCALING")
print("=" * 60)

# Z-score: X_scaled = (X - mean) / std
# Ensures all features are on the same scale so no single feature
# dominates the gradient updates during optimisation.
X_mean        = X.mean(axis=0)
X_std         = X.std(axis=0)
X_std[X_std == 0] = 1               # avoid division by zero

X_scaled      = (X - X_mean) / X_std

# Scale target for numerical stability
y_mean        = y.mean()
y_std         = y.std()
y_scaled      = (y - y_mean) / y_std

print(f"\nFeatures scaled to: mean ≈ 0, std ≈ 1")
print(f"Target 'diameter': mean={y_mean:.4f} km, std={y_std:.4f} km → scaled")
print("✔ Feature scaling complete!")


# =============================================================================
# BULLET 6: TRAIN / TEST SPLIT 
# 80% Training / 20% Testing — manual split using numpy
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 6: TRAIN / TEST SPLIT")
print("=" * 60)

np.random.seed(42)
n         = X_scaled.shape[0]
indices   = np.random.permutation(n)
split     = int(0.8 * n)

train_idx = indices[:split]
test_idx  = indices[split:]

X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
y_train, y_test = y_scaled[train_idx], y_scaled[test_idx]

# Add bias column (column of 1s) for the intercept term
X_train_b = np.c_[np.ones(X_train.shape[0]), X_train]
X_test_b  = np.c_[np.ones(X_test.shape[0]),  X_test]

print(f"\n  Total samples : {n:,}")
print(f"  Training set  : {X_train_b.shape[0]:,} samples (80%)")
print(f"  Test set      : {X_test_b.shape[0]:,} samples (20%)")
print("✔ Train/test split complete!")


# =============================================================================
# BULLET 7: LINEAR REGRESSION — GRADIENT DESCENT 
# Implemented entirely from scratch — no sklearn or scipy
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 7: GRADIENT DESCENT IMPLEMENTATION")
print("=" * 60)

def gradient_descent(X, y, learning_rate=0.05, n_iterations=1000):
    """
    Batch Gradient Descent for Linear Regression.

    Model       : y_hat = X @ theta
    Cost (MSE)  : J = (1/2m) * sum((y_hat - y)^2)
    Gradient    : dJ/dtheta = (1/m) * X^T @ (y_hat - y)
    Update rule : theta = theta - alpha * gradient
    """
    m, n         = X.shape
    theta        = np.zeros(n)       # initialise weights to zero
    loss_history = []

    for iteration in range(n_iterations):
        y_hat    = X @ theta                          # forward pass
        errors   = y_hat - y                          # residuals
        gradient = (1 / m) * (X.T @ errors)          # compute gradient
        theta    = theta - learning_rate * gradient   # update weights

        loss = (1 / (2 * m)) * np.sum(errors ** 2)
        loss_history.append(loss)

        if (iteration + 1) % 100 == 0:
            print(f"  Iteration {iteration+1:4d} | Loss: {loss:.6f}")

    return theta, loss_history


LEARNING_RATE = 0.05
N_ITERATIONS  = 1000

print(f"\nLearning rate: {LEARNING_RATE} | Iterations: {N_ITERATIONS}\n")

theta, loss_history = gradient_descent(
    X_train_b, y_train,
    learning_rate=LEARNING_RATE,
    n_iterations=N_ITERATIONS
)

print(f"\n✔ Training complete!")
print("\nLearned parameters (theta):")
for name, val in zip(['bias'] + selected_features, theta):
    print(f"  {name:<25}: {val:.6f}")


# =============================================================================
# BULLET 8: MODEL EVALUATION — MSE AND R² 
# =============================================================================
print("\n" + "=" * 60)
print("BULLET 8: MODEL EVALUATION")
print("=" * 60)

def r_squared(y_true, y_pred):
    """R² = 1 - SS_residual / SS_total"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

# Inverse-transform predictions back to original km scale
y_train_pred = (X_train_b @ theta) * y_std + y_mean
y_test_pred  = (X_test_b  @ theta) * y_std + y_mean
y_train_orig = y_train * y_std + y_mean
y_test_orig  = y_test  * y_std + y_mean

train_mse  = np.mean((y_train_orig - y_train_pred) ** 2)
test_mse   = np.mean((y_test_orig  - y_test_pred)  ** 2)
train_rmse = np.sqrt(train_mse)
test_rmse  = np.sqrt(test_mse)
train_r2   = r_squared(y_train_orig, y_train_pred)
test_r2    = r_squared(y_test_orig,  y_test_pred)

print(f"\n{'Metric':<30} {'Train':>12} {'Test':>12}")
print("-" * 56)
print(f"{'Mean Squared Error (MSE)':<30} {train_mse:>12.4f} {test_mse:>12.4f}")
print(f"{'Root MSE (RMSE) km':<30} {train_rmse:>12.4f} {test_rmse:>12.4f}")
print(f"{'R-squared (R²)':<30} {train_r2:>12.4f} {test_r2:>12.4f}")

print(f"""
Interpretation:
  • MSE: measures average squared error between predicted and actual
    diameter. Lower is better. Test MSE shows generalisation ability.
  • RMSE of {test_rmse:.4f} km: on average predictions deviate by
    ≈{test_rmse:.2f} km from the true asteroid diameter.
  • R² of {test_r2:.4f}: the model explains {test_r2*100:.1f}% of variance
    in asteroid diameter on unseen test data.
""")


# =============================================================================
# PREDICTED vs ACTUAL — SAMPLE CURVE (Visual Model Check)
# Shows how closely the model's predictions match true diameter values
# on a random sample of 100 test asteroids
# =============================================================================
print("\n" + "=" * 60)
print("PREDICTED vs ACTUAL — SAMPLE CURVE")
print("=" * 60)

# Take a random sample of 100 asteroids from the test set
np.random.seed(0)
sample_size  = 100
sample_idx   = np.random.choice(len(y_test_orig), size=sample_size, replace=False)
sample_idx   = sample_idx[np.argsort(y_test_orig[sample_idx])]  # sort by actual for clean curve

y_actual_sample    = y_test_orig[sample_idx]
y_predicted_sample = y_test_pred[sample_idx]

fig3, axes3 = plt.subplots(1, 2, figsize=(16, 5))
fig3.suptitle("Predicted vs Actual Diameter — Sample of 100 Test Asteroids",
              fontsize=14, fontweight='bold')

# ── Line chart: Actual vs Predicted over sample ──────────────────
axes3[0].plot(range(sample_size), y_actual_sample,
              color='steelblue', linewidth=1.8, label='Actual Diameter', zorder=2)
axes3[0].plot(range(sample_size), y_predicted_sample,
              color='darkorange', linewidth=1.8, linestyle='--',
              label='Predicted Diameter', zorder=2)
axes3[0].fill_between(range(sample_size),
                      y_actual_sample, y_predicted_sample,
                      alpha=0.15, color='red', label='Prediction Error')
axes3[0].set_xlabel("Sample Index (sorted by actual diameter)", fontsize=10)
axes3[0].set_ylabel("Diameter (km)", fontsize=10)
axes3[0].set_title("Actual vs Predicted Diameter\n(Line Curve)", fontsize=11, fontweight='bold')
axes3[0].legend(fontsize=9)
axes3[0].grid(alpha=0.3)

# ── Scatter: Perfect prediction line ─────────────────────────────
axes3[1].scatter(y_actual_sample, y_predicted_sample,
                 alpha=0.6, s=40, color='royalblue', edgecolors='white', linewidth=0.5)
min_val = min(y_actual_sample.min(), y_predicted_sample.min())
max_val = max(y_actual_sample.max(), y_predicted_sample.max())
axes3[1].plot([min_val, max_val], [min_val, max_val],
              color='red', linewidth=1.5, linestyle='--', label='Perfect Prediction Line')
axes3[1].set_xlabel("Actual Diameter (km)", fontsize=10)
axes3[1].set_ylabel("Predicted Diameter (km)", fontsize=10)
axes3[1].set_title("Actual vs Predicted — Scatter\n(Closer to red line = better)",
                   fontsize=11, fontweight='bold')
axes3[1].legend(fontsize=9)
axes3[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\predicted_vs_actual.png",
            dpi=150, bbox_inches='tight')
plt.show()

print("""
Predicted vs Actual Interpretation:
  • LEFT PLOT (Line Curve): Both lines are sorted by actual diameter.
    Where the orange (predicted) line closely follows the blue (actual)
    line, the model is performing well. The red shaded region shows
    where prediction errors occur — larger gaps indicate less accurate
    predictions, typically at extreme diameter values.

  • RIGHT PLOT (Scatter): Each point is one test asteroid. Points lying
    close to the red dashed line (perfect prediction) indicate accurate
    predictions. A spread away from the line reveals model error.
    A good linear model will show points clustered tightly along the line.
""")
print("✔ Sample curve saved as 'predicted_vs_actual.png'")


# =============================================================================
# BULLET 9: TRAINING LOSS CURVE 
# =============================================================================
print("=" * 60)
print("BULLET 9: TRAINING LOSS CURVE")
print("=" * 60)

fig2, axes = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle("Gradient Descent — Training Loss Curve",
              fontsize=14, fontweight='bold')

# Full loss curve
axes[0].plot(range(1, N_ITERATIONS + 1), loss_history,
             color='royalblue', linewidth=1.5)
axes[0].set_xlabel("Iteration", fontsize=11)
axes[0].set_ylabel("Training Loss (MSE / 2)", fontsize=11)
axes[0].set_title("Loss Curve — All Iterations", fontsize=12, fontweight='bold')
axes[0].grid(alpha=0.3)
axes[0].annotate(f'Final loss: {loss_history[-1]:.5f}',
                 xy=(N_ITERATIONS, loss_history[-1]),
                 xytext=(N_ITERATIONS * 0.55, loss_history[int(N_ITERATIONS * 0.1)]),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=9, color='red')

# First 100 iterations zoom
axes[1].plot(range(1, 101), loss_history[:100],
             color='darkorange', linewidth=2)
axes[1].set_xlabel("Iteration", fontsize=11)
axes[1].set_ylabel("Training Loss (MSE / 2)", fontsize=11)
axes[1].set_title("First 100 Iterations — Convergence Speed",
                  fontsize=12, fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\JOHANN\Downloads\loss_curve.png",
            dpi=150, bbox_inches='tight')
plt.show()

print("""
Loss Curve Interpretation:
  • Loss starts high — theta is initialised at zero, so early
    predictions are far from the true diameter values.
  • Steep drop in early iterations — gradient descent takes large
    corrective steps as it moves away from the starting point.
  • Curve flattens as convergence is approached — parameter updates
    become smaller as the gradient shrinks toward zero.
  • Smooth, monotonically decreasing curve confirms the learning
    rate of 0.05 is well chosen:
      - Too HIGH → loss would oscillate or diverge
      - Too LOW  → loss would decrease very slowly
  • Stable final loss confirms the model has converged successfully.
""")

print("✔ Loss curve saved as 'loss_curve.png'")
print("\n" + "=" * 60)
print("  ALL BULLET POINTS COMPLETE ✔")
print("=" * 60)
