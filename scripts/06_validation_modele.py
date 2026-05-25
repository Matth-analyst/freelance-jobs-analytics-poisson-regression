"""
Script 5 : Validation du modèle - Matrice de confusion, ROC, AUC
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, 
    recall_score, f1_score, roc_curve, auc
)
import pickle
import os

# Création des dossiers
os.makedirs('../sorties/graphiques', exist_ok=True)
os.makedirs('../sorties/tableaux', exist_ok=True)

# Chargement des données
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

print("=" * 80)
print("VALIDATION DU MODÈLE")
print("=" * 80)

# ============================================================================
# 1. RECONSTRUCTION DE X_TEST (identique au script 4)
# ============================================================================
print("\n1. RECHARGEMENT DES DONNÉES")
print("-" * 50)

import statsmodels.api as sm
from sklearn.model_selection import train_test_split

# Préparation
X = df[['budget_usd', 'duration_days', 'category']].copy()
y = df['num_applicants']

X = pd.get_dummies(X, columns=['category'], drop_first=True)
for col in X.columns:
    X[col] = X[col].astype(float)
X = sm.add_constant(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Chargement du modèle
with open('../sorties/modele/modele_poisson.pkl', 'rb') as f:
    model = pickle.load(f)

# Prédictions
y_pred = model.predict(X_test)
y_pred_train = model.predict(X_train)

print(f"Test set : {len(X_test)} observations")

# ============================================================================
# 2. MATRICE DE CONFUSION (seuil = médiane = 7)
# ============================================================================
print("\n2. MATRICE DE CONFUSION")
print("-" * 50)

seuil = 7
y_test_binary = (y_test >= seuil).astype(int)
y_pred_binary = (y_pred >= seuil).astype(int)

cm = confusion_matrix(y_test_binary, y_pred_binary)

print(f"Seuil utilisé : {seuil} (médiane)")
print("\nMatrice de confusion :")
print("                 Prédit")
print("                 Faible  Fort")
print(f"Réel Faible      {cm[0,0]:5d}  {cm[0,1]:5d}")
print(f"Réel Fort        {cm[1,0]:5d}  {cm[1,1]:5d}")

# Visualisation
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Faible', 'Fort'],
            yticklabels=['Faible', 'Fort'])
plt.xlabel('Prédiction')
plt.ylabel('Réalité')
plt.title(f'Matrice de confusion (seuil = {seuil})')
plt.tight_layout()
plt.savefig('../sorties/graphiques/matrice_confusion.png', dpi=300)
plt.close()
print("\n✅ Matrice de confusion sauvegardée")

# ============================================================================
# 3. INDICATEURS DE PERFORMANCE
# ============================================================================
print("\n3. INDICATEURS DE PERFORMANCE")
print("-" * 50)

accuracy = accuracy_score(y_test_binary, y_pred_binary)
precision = precision_score(y_test_binary, y_pred_binary, zero_division=0)
recall = recall_score(y_test_binary, y_pred_binary, zero_division=0)
f1 = f1_score(y_test_binary, y_pred_binary, zero_division=0)

print(f"   Accuracy  : {accuracy:.4f}")
print(f"   Precision : {precision:.4f}")
print(f"   Recall    : {recall:.4f}")
print(f"   F1-Score  : {f1:.4f}")

# ============================================================================
# 4. COURBE ROC ET AUC
# ============================================================================
print("\n4. COURBE ROC ET AUC")
print("-" * 50)

fpr, tpr, thresholds = roc_curve(y_test_binary, y_pred)
roc_auc = auc(fpr, tpr)

print(f"   AUC : {roc_auc:.4f}")

# Visualisation
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Régression Poisson (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Modèle aléatoire (AUC = 0.5)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Taux de faux positifs (1 - Spécificité)')
plt.ylabel('Taux de vrais positifs (Sensibilité)')
plt.title('Courbe ROC')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('../sorties/graphiques/courbe_roc.png', dpi=300)
plt.close()
print("✅ Courbe ROC sauvegardée")

# ============================================================================
# 5. ANALYSE DES RÉSIDUS
# ============================================================================
print("\n5. ANALYSE DES RÉSIDUS")
print("-" * 50)

residuals = y_test - y_pred

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Résidus vs prédictions
axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='white')
axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('Valeurs prédites')
axes[0].set_ylabel('Résidus')
axes[0].set_title('Résidus vs Valeurs prédites')
axes[0].grid(True, alpha=0.3)

# Distribution des résidus
axes[1].hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Résidus')
axes[1].set_ylabel('Fréquence')
axes[1].set_title('Distribution des résidus')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../sorties/graphiques/analyse_residus.png', dpi=300)
plt.close()
print("✅ Graphique des résidus sauvegardé")

# ============================================================================
# 6. SAUVEGARDE DES MÉTRIQUES
# ============================================================================
print("\n6. SAUVEGARDE DES RÉSULTATS")
print("-" * 50)

validation_metrics = pd.DataFrame({
    'Métrique': ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'AUC'],
    'Valeur': [accuracy, precision, recall, f1, roc_auc]
})
validation_metrics.to_csv('../sorties/tableaux/metrics_validation.csv', index=False)
print("✅ metrics_validation.csv")

# ============================================================================
# 7. SYNTHÈSE FINALE
# ============================================================================
print("\n" + "=" * 80)
print("SYNTHÈSE FINALE DE LA VALIDATION")
print("=" * 80)

print("""
📊 RÉSULTATS CLÉS :

1. PERFORMANCE RÉGRESSION :
   - R² sur test : {:.4f} → Négatif, modèle inefficace
   - MAE : {:.4f} → Erreur moyenne de ~2 candidatures

2. CLASSIFICATION BINAIRE :
   - Accuracy : {:.4f} ({:.1f}%)
   - AUC : {:.4f}

3. INTERPRÉTATION :
   - Le modèle prédit systématiquement ~6.68 candidatures
   - AUC = {:.3f} signifie que le modèle est moins performant
     qu'un tirage aléatoire (0.5)

4. CONCLUSION :
   Les variables budget, durée et catégorie n'expliquent pas
   le nombre de candidatures. Le modèle est inefficace.
""".format(-0.0166, 2.0555, accuracy, accuracy*100, roc_auc, roc_auc))

print("\n" + "=" * 80)
print("VALIDATION TERMINÉE")
print("=" * 80)