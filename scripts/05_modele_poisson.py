"""
Script 4 : Modélisation - Régression de Poisson
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
import os
import pickle

warnings.filterwarnings('ignore')

# Création des dossiers
os.makedirs('../sorties/tableaux', exist_ok=True)
os.makedirs('../sorties/modele', exist_ok=True)

# Chargement
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

print("=" * 80)
print("MODÉLISATION : RÉGRESSION DE POISSON")
print("=" * 80)

# ============================================================================
# 1. PRÉPARATION DES DONNÉES
# ============================================================================
print("\n1. PRÉPARATION DES DONNÉES")
print("-" * 50)

# Sélection des variables
X = df[['budget_usd', 'duration_days', 'category']].copy()
y = df['num_applicants']

print(f"Variables explicatives : {list(X.columns)}")
print(f"Variable cible : num_applicants")
print(f"Taille : {len(df)} observations")

# One-hot encoding pour category
X = pd.get_dummies(X, columns=['category'], drop_first=True)

# Conversion en float
for col in X.columns:
    X[col] = X[col].astype(float)

print(f"Après encodage : {X.shape[1]} variables")

# Ajout de la constante
X = sm.add_constant(X)

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train : {len(X_train)} (80%)")
print(f"Test  : {len(X_test)} (20%)")

# ============================================================================
# 2. MODÈLE DE POISSON
# ============================================================================
print("\n2. ESTIMATION DU MODÈLE")
print("-" * 50)

model = sm.GLM(y_train, X_train, family=sm.families.Poisson()).fit()

print("\n" + "=" * 80)
print("RÉSULTATS DU MODÈLE")
print("=" * 80)
print(model.summary())

# ============================================================================
# 3. COEFFICIENTS ET INTERPRÉTATION
# ============================================================================
print("\n3. INTERPRÉTATION DES COEFFICIENTS")
print("-" * 50)

coeffs = model.params
pvalues = model.pvalues

print("\n{:<25} {:>12} {:>12} {:>12} {:>12}".format(
    "Variable", "Coef", "exp(coef)", "p-value", "Signif"
))
print("-" * 75)

for var in coeffs.index:
    coef = coeffs[var]
    pval = pvalues[var]
    exp_coef = np.exp(coef)
    
    if pval < 0.001:
        sig = "***"
    elif pval < 0.01:
        sig = "**"
    elif pval < 0.05:
        sig = "*"
    else:
        sig = "ns"
    
    print("{:<25} {:>12.6f} {:>12.4f} {:>12.6f} {:>12}".format(
        var, coef, exp_coef, pval, sig
    ))

# ============================================================================
# 4. PRÉDICTIONS ET ÉVALUATION
# ============================================================================
print("\n4. ÉVALUATION DU MODÈLE")
print("-" * 50)

# Prédictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Métriques
mae_train = mean_absolute_error(y_train, y_pred_train)
mse_train = mean_squared_error(y_train, y_pred_train)
rmse_train = np.sqrt(mse_train)
r2_train = 1 - np.sum((y_train - y_pred_train)**2) / np.sum((y_train - y_train.mean())**2)

mae_test = mean_absolute_error(y_test, y_pred_test)
mse_test = mean_squared_error(y_test, y_pred_test)
rmse_test = np.sqrt(mse_test)
r2_test = 1 - np.sum((y_test - y_pred_test)**2) / np.sum((y_test - y_test.mean())**2)

print("\n📊 Performance sur l'entraînement :")
print(f"   MAE  : {mae_train:.4f}")
print(f"   RMSE : {rmse_train:.4f}")
print(f"   R²   : {r2_train:.4f}")

print("\n📊 Performance sur le test :")
print(f"   MAE  : {mae_test:.4f}")
print(f"   RMSE : {rmse_test:.4f}")
print(f"   R²   : {r2_test:.4f}")

# Comparaison avec modèle naïf
y_pred_naive = [y_train.mean()] * len(y_test)
mae_naive = mean_absolute_error(y_test, y_pred_naive)

print(f"\n📊 Comparaison avec modèle naïf (moyenne = {y_train.mean():.3f}) :")
print(f"   MAE modèle Poisson : {mae_test:.4f}")
print(f"   MAE modèle naïf    : {mae_naive:.4f}")
print(f"   Différence         : {mae_test - mae_naive:+.4f}")

if mae_test < mae_naive:
    print("   ✅ Le modèle Poisson est meilleur")
else:
    print("   ⚠️ Le modèle Poisson n'est pas meilleur qu'une simple moyenne")

# ============================================================================
# 5. TEST DE SURDISPERSION
# ============================================================================
print("\n5. TEST DE SURDISPERSION")
print("-" * 50)

# Résidus de Pearson
y_pred_safe = np.maximum(y_pred_test, 0.001)
pearson_resid = (y_test - y_pred_safe) / np.sqrt(y_pred_safe)
dispersion = np.sum(pearson_resid**2) / (len(y_test) - X_test.shape[1])

print(f"Rapport de dispersion : {dispersion:.4f}")

if dispersion > 1.2:
    print("⚠️ Surdispersion détectée → Binomiale Négative recommandée")
elif dispersion < 0.8:
    print("⚠️ Sous-dispersion détectée")
else:
    print("✅ Pas de problème de dispersion")

# ============================================================================
# 6. SAUVEGARDE
# ============================================================================
print("\n6. SAUVEGARDE DES RÉSULTATS")
print("-" * 50)

# Coefficients
coeff_df = pd.DataFrame({
    'Variable': coeffs.index,
    'Coefficient': coeffs.values,
    'exp_coefficient': np.exp(coeffs.values),
    'p_value': pvalues.values
})
coeff_df.to_csv('../sorties/tableaux/coefficients_modele.csv', index=False)
print("✅ coefficients_modele.csv")

# Métriques
metrics_df = pd.DataFrame({
    'Set': ['Train', 'Test'],
    'MAE': [mae_train, mae_test],
    'RMSE': [rmse_train, rmse_test],
    'R2': [r2_train, r2_test]
})
metrics_df.to_csv('../sorties/tableaux/metrics_modele.csv', index=False)
print("✅ metrics_modele.csv")

# Modèle
with open('../sorties/modele/modele_poisson.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✅ modele_poisson.pkl")

print("\n" + "=" * 80)
print("MODÉLISATION TERMINÉE")
print("=" * 80)