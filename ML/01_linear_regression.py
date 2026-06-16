"""
ML Journey - 01: Linear Regression (Complete Guide)
====================================================
Dataset: Used Cars (CarDekho) — predicting selling_price

Covers:
  1. Simple & Multiple Linear Regression
  2. Feature Scaling (StandardScaler)
  3. Polynomial Regression (overfitting demo)
  4. Ridge & Lasso Regularization
  5. Model Evaluation (R², RMSE, residual plots)
  6. Cross-Validation

Interview-ready: every section maps to a real interview question.
Run each section in a Jupyter notebook cell.
"""

# ── CELL 1: Setup ─────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
df = pd.read_csv('../data/cars_clean.csv')
print(f"Shape: {df.shape}")
df.head()


# CELL 2: Feature Selection 
# WHY: Not all columns help predict price.
# Interview Q: "How do you select features for regression?"
# Answer: Domain knowledge + correlation + remove multicollinear features

# Numeric features only (we'll handle categorical later)
features = ['km_driven', 'mileage', 'engine', 'max_power',
            'seats', 'car_age', 'km_per_year', 'owner_rank']
target = 'selling_price'

X = df[features]
y = df[target]

# Quick correlation check — which features matter most?
correlations = X.corrwith(y).abs().sort_values(ascending=False)
print("Feature correlations with price:")
print(correlations)
print(f"\nBest predictor: {correlations.index[0]} (r={correlations.iloc[0]:.3f})")


# ── CELL 3: Train-Test Split ──────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")


# Simple Linear Regression (1 feature) 
# WHY: Start simple. Understand what the line looks like.
# Using the BEST single predictor from correlation analysis.

best_feature = correlations.index[0]  # likely max_power
lr_simple = LinearRegression()
lr_simple.fit(X_train[[best_feature]], y_train)

y_pred_simple = lr_simple.predict(X_test[[best_feature]])
r2_simple = r2_score(y_test, y_pred_simple)
rmse_simple = np.sqrt(mean_squared_error(y_test, y_pred_simple))

print(f"Simple LR ({best_feature} only)")
print(f"  R² = {r2_simple:.4f}")
print(f"  RMSE = ₹{rmse_simple:,.0f}")
print(f"  Coefficient: {lr_simple.coef_[0]:.2f}")
print(f"  Intercept: {lr_simple.intercept_:,.0f}")

# PLOT: The regression line
# This is the "practical model plot" — shows what the model learned
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_test[best_feature], y_test, alpha=0.3, s=10, label='Actual')
sorted_idx = X_test[best_feature].argsort()
ax.plot(X_test[best_feature].iloc[sorted_idx],
        y_pred_simple[sorted_idx], color='red', linewidth=2, label='Prediction')
ax.set_xlabel(best_feature)
ax.set_ylabel('Price (₹)')
ax.set_title(f'Simple LR: Price vs {best_feature} (R²={r2_simple:.3f})')
ax.legend()
plt.tight_layout()
plt.savefig('../plots/01_simple_lr.png', dpi=100)
plt.show()


# Multiple Linear Regression (all features) 
# WHY: More features = more information = better predictions
# Interview Q: "What happens when you add more features?"

lr_multi = LinearRegression()
lr_multi.fit(X_train, y_train)

y_pred_multi = lr_multi.predict(X_test)
r2_multi = r2_score(y_test, y_pred_multi)
rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))

print(f"Multiple LR ({len(features)} features)")
print(f"  R² = {r2_multi:.4f}  (was {r2_simple:.4f} with 1 feature)")
print(f"  RMSE = ₹{rmse_multi:,.0f}")

# Which features matter? (coefficients after scaling tell you)
print(f"\nCoefficients:")
for feat, coef in sorted(zip(features, lr_multi.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"  {feat:<15} {coef:>12,.2f}")


# CELL 6: Feature Scaling 
# WHY: Features have wildly different scales.
#   engine: 600-5000 CC
#   seats: 2-14
#   Without scaling, engine DOMINATES just because its numbers are bigger.
#
# Interview Q: "When do you need feature scaling?"
# Answer: Always for regularized models (Ridge/Lasso), distance-based (KNN/SVM).
#         Not needed for tree-based models (Random Forest, XGBoost).
#
# StandardScaler: mean=0, std=1 (z-score)
# This is STANDARDIZATION, not normalization (0-1 range).

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on TRAIN only
X_test_scaled = scaler.transform(X_test)         # transform test with TRAIN's params

# IMPORTANT: fit_transform on TRAIN, transform on TEST
# This prevents DATA LEAKAGE (test data shouldn't influence scaling)

lr_scaled = LinearRegression()
lr_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = lr_scaled.predict(X_test_scaled)

r2_scaled = r2_score(y_test, y_pred_scaled)
print(f"Scaled LR: R² = {r2_scaled:.4f} (unscaled was {r2_multi:.4f})")
print("Note: R² is the SAME! Scaling doesn't change LR performance.")
print("But NOW coefficients are COMPARABLE (same scale):")
for feat, coef in sorted(zip(features, lr_scaled.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"  {feat:<15} {coef:>12,.2f}  {'← most important' if abs(coef) == max(abs(lr_scaled.coef_)) else ''}")


# Polynomial Regression 
# WHY: Real relationships aren't always straight lines.
#   Price doesn't drop linearly with age — it drops fast early, then flattens.
#
# Interview Q: "What is polynomial regression? When does it overfit?"
# Answer: Adds x², x³, x*y terms. Overfits when degree is too high.

# Demo with 1 feature to visualize clearly
X_age_train = X_train[['car_age']].values
X_age_test = X_test[['car_age']].values

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for i, degree in enumerate([1, 3, 10]):
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=degree)),
        ('lr', LinearRegression())
    ])
    pipe.fit(X_age_train, y_train)
    
    # Score
    train_r2 = pipe.score(X_age_train, y_train)
    test_r2 = pipe.score(X_age_test, y_test)
    
    # Plot
    X_plot = np.linspace(X_age_test.min(), X_age_test.max(), 100).reshape(-1, 1)
    y_plot = pipe.predict(X_plot)
    
    axes[i].scatter(X_age_test, y_test, alpha=0.2, s=10)
    axes[i].plot(X_plot, y_plot, color='red', linewidth=2)
    axes[i].set_title(f'Degree {degree}\nTrain R²={train_r2:.3f}, Test R²={test_r2:.3f}')
    axes[i].set_xlabel('Car Age')
    axes[i].set_ylabel('Price')
    axes[i].set_ylim(0, y_test.quantile(0.95))
    
    # Flag overfit
    if train_r2 - test_r2 > 0.1:
        axes[i].set_title(axes[i].get_title() + '\n⚠️ OVERFITTING', color='red')

plt.suptitle('Polynomial Regression: Underfit → Good Fit → Overfit', fontsize=13)
plt.tight_layout()
plt.savefig('../plots/01_polynomial_overfit.png', dpi=100)
plt.show()

print("""
KEY INSIGHT:
  Degree 1: UNDERFIT (too simple, can't capture the curve)
  Degree 3: GOOD FIT (captures the trend, generalizes well)
  Degree 10: OVERFIT (memorizes training noise, fails on test)
  
  How to detect: Train R² >> Test R² = OVERFITTING
""")


# Ridge Regression (L2 Regularization) 
# WHY: Prevents overfitting by PENALIZING large coefficients.
# Interview Q: "What's the difference between Ridge and Lasso?"
# Answer: Ridge shrinks coefficients toward zero (but never TO zero).
#         Lasso can set coefficients exactly to zero (feature selection).
#
# Ridge loss = MSE + α * Σ(coef²)
# α (alpha) controls regularization strength.

alphas = [0.01, 0.1, 1, 10, 100, 1000]
ridge_scores = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)
    train_r2 = ridge.score(X_train_scaled, y_train)
    test_r2 = ridge.score(X_test_scaled, y_test)
    ridge_scores.append({'alpha': alpha, 'train_r2': train_r2, 'test_r2': test_r2})
    
results_df = pd.DataFrame(ridge_scores)
print("Ridge Regression — effect of alpha:")
print(results_df.to_string(index=False))

# PLOT: Alpha vs R²
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(results_df['alpha'], results_df['train_r2'], 'o-', label='Train R²')
ax.plot(results_df['alpha'], results_df['test_r2'], 's-', label='Test R²')
ax.set_xscale('log')
ax.set_xlabel('Alpha (regularization strength)')
ax.set_ylabel('R²')
ax.set_title('Ridge: How alpha controls overfitting')
ax.legend()
plt.tight_layout()
plt.savefig('../plots/01_ridge_alpha.png', dpi=100)
plt.show()


# ── CELL 9: Lasso Regression (L1 Regularization) ─────────
# Lasso loss = MSE + α * Σ|coef|
# KEY DIFFERENCE: Lasso drives unimportant coefficients to EXACTLY 0
# → Built-in feature selection!

lasso = Lasso(alpha=10)
lasso.fit(X_train_scaled, y_train)
lasso_r2 = lasso.score(X_test_scaled, y_test)

print(f"Lasso R² (alpha=10): {lasso_r2:.4f}")
print(f"\nLasso coefficients (zero = feature eliminated):")
for feat, coef in zip(features, lasso.coef_):
    status = "🔴 DROPPED" if coef == 0 else ""
    print(f"  {feat:<15} {coef:>10,.2f}  {status}")

# Note: Elastic Net = Ridge + Lasso combined. Rarely needed in practice.
# It uses both L1 and L2 penalties. Just know it exists.


# Model Evaluation : The Right Way 
# Interview Q: "How do you evaluate a regression model?"
# Answer: R², RMSE, MAE, residual plots, cross-validation

# Use the best model so far (Multiple LR)
y_pred = lr_multi.predict(X_test)

print("=== EVALUATION METRICS ===")
print(f"R² Score:  {r2_score(y_test, y_pred):.4f}")
print(f"RMSE:      ₹{np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")
print(f"MAE:       ₹{mean_absolute_error(y_test, y_pred):,.0f}")

# Cross-validation (more reliable than single train/test split)
cv_scores = cross_val_score(LinearRegression(), X, y, cv=5, scoring='r2')
print(f"\n5-Fold CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Folds: {[f'{s:.4f}' for s in cv_scores]}")


# ── CELL 11: Diagnostic Plots ─────────────────────────────
# These plots tell you IF your model has problems.

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. Actual vs Predicted (should be on the diagonal)
axes[0].scatter(y_test, y_pred, alpha=0.3, s=10)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', linewidth=2, label='Perfect prediction')
axes[0].set_xlabel('Actual Price')
axes[0].set_ylabel('Predicted Price')
axes[0].set_title('Actual vs Predicted')
axes[0].legend()

# 2. Residual Plot (should be random around 0)
# If you see a pattern → model is missing something
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.3, s=10)
axes[1].axhline(y=0, color='r', linestyle='--')
axes[1].set_xlabel('Predicted Price')
axes[1].set_ylabel('Residual (Actual - Predicted)')
axes[1].set_title('Residuals (should be random around 0)')

# 3. Residual Distribution (should be normal-ish)
axes[2].hist(residuals, bins=50, edgecolor='black')
axes[2].axvline(x=0, color='r', linestyle='--')
axes[2].set_xlabel('Residual')
axes[2].set_ylabel('Count')
axes[2].set_title('Residual Distribution')

plt.tight_layout()
plt.savefig('../plots/01_diagnostics.png', dpi=100)
plt.show()

print("""
HOW TO READ THESE:
  Plot 1: Points near the red line = good predictions
  Plot 2: Random scatter = model is fine
          Pattern/funnel = model needs improvement (try log transform, more features)
  Plot 3: Bell-shaped around 0 = residuals are normal (good)
""")


# ── CELL 12: Summary ─────────────────────────────────────
print("""
╔══════════════════════════════════════════════════════╗
║            LINEAR REGRESSION CHEATSHEET              ║
╠══════════════════════════════════════════════════════╣
║                                                      ║
║  Simple LR:     y = mx + b  (1 feature)              ║
║  Multiple LR:   y = w₁x₁ + w₂x₂ + ... + b           ║
║  Polynomial:    adds x², x³ terms (can overfit!)      ║
║                                                      ║
║  Ridge (L2):    penalizes large weights (shrinks)     ║
║  Lasso (L1):    penalizes + drops useless features    ║
║  Elastic Net:   Ridge + Lasso combined                ║
║                                                      ║
║  ALWAYS scale features for Ridge/Lasso                ║
║  ALWAYS use cross-validation, not single split        ║
║  ALWAYS check residual plots                          ║
║                                                      ║
║  Metrics: R² (higher=better), RMSE (lower=better)    ║
╚══════════════════════════════════════════════════════╝
""")
