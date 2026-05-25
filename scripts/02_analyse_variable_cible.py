"""
Script 2 : Analyse de la variable cible (num_applicants)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Chargement
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

# Variable cible
cible = df['num_applicants']

print("=" * 60)
print("ANALYSE DE LA VARIABLE CIBLE : num_applicants")
print("=" * 60)

# 1. Statistiques de base
print("\n1. STATISTIQUES DESCRIPTIVES")
print("-" * 40)
print(f"Moyenne (mean)               : {cible.mean():.4f}")
print(f"Médiane (median)             : {cible.median():.4f}")
print(f"Variance (var)               : {cible.var():.4f}")
print(f"Écart-type (std)             : {cible.std():.4f}")
print(f"Minimum (min)                : {cible.min()}")
print(f"Maximum (max)                : {cible.max()}")
print(f"1er quartile (Q1)            : {cible.quantile(0.25)}")
print(f"3ème quartile (Q3)           : {cible.quantile(0.75)}")
print(f"Étendue (range)              : {cible.max() - cible.min()}")

# 2. Propriété de Poisson (moyenne ≈ variance)
print("\n2. TEST DE LA PROPRIÉTÉ DE POISSON")
print("-" * 40)
ratio = cible.var() / cible.mean()
print(f"RATIO Variance / Moyenne = {ratio:.4f}")

if ratio > 1.2:
    print("⚠️  Surdispersion détectée (ratio > 1.2)")
    print("   → Une régression Binomiale Négative pourrait être plus adaptée")
elif ratio < 0.8:
    print("⚠️  Sous-dispersion détectée (ratio < 0.8)")
    print("   → Vérifier l'indépendance des observations")
else:
    print("✅ Ratio proche de 1 → La distribution semble suivre une loi de Poisson")
    print("   → La régression de Poisson est adaptée !")

# 3. Distribution des valeurs
print("\n3. DISTRIBUTION DES VALEURS")
print("-" * 40)
print("Fréquence des différentes valeurs :")
freq = cible.value_counts().sort_index().head(15)
for val, count in freq.items():
    pct = count / len(cible) * 100
    barre = "█" * int(pct / 2)
    print(f"  {val:3d} candidat(s) : {count:4d} offres ({pct:5.1f}%) {barre}")

# 4. Taux de zéros
print("\n4. TAUX DE ZÉROS")
print("-" * 40)
zero_count = (cible == 0).sum()
zero_pct = zero_count / len(cible) * 100
print(f"Nombre d'offres avec 0 candidat : {zero_count}")
print(f"Pourcentage de zéros : {zero_pct:.2f}%")

if zero_pct > 20:
    print("⚠️  Excès de zéros détecté (>20%)")
    print("   → Envisager un modèle Zero-Inflated Poisson (ZIP)")

# 5. Création des graphiques
print("\n5. GÉNÉRATION DES GRAPHIQUES")
print("-" * 40)

# Figure avec 3 sous-graphiques
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Graphique 1 : Histogramme
axes[0].hist(cible, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
axes[0].axvline(cible.mean(), color='red', linestyle='--', label=f'Moyenne = {cible.mean():.2f}')
axes[0].axvline(cible.median(), color='green', linestyle='--', label=f'Médiane = {cible.median():.2f}')
axes[0].set_xlabel('Nombre de candidatures')
axes[0].set_ylabel('Fréquence')
axes[0].set_title('Distribution du nombre de candidatures')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Graphique 2 : Boxplot
bp = axes[1].boxplot(cible, vert=True, patch_artist=True)
bp['boxes'][0].set_facecolor('lightblue')
axes[1].set_ylabel('Nombre de candidatures')
axes[1].set_title('Boxplot de la variable cible')
axes[1].grid(True, alpha=0.3)

# Graphique 3 : QQ-plot (comparaison avec loi de Poisson théorique)
from scipy.stats import poisson
# Génération des valeurs théoriques de Poisson avec lambda = moyenne
lambda_poisson = cible.mean()
theoretical = poisson.rvs(lambda_poisson, size=len(cible))
# QQ-plot simplifié
sorted_obs = np.sort(cible)
sorted_theo = np.sort(theoretical)
axes[2].scatter(sorted_theo, sorted_obs, alpha=0.5, s=10)
axes[2].plot([0, max(cible)], [0, max(cible)], 'r--', label='Diagonale (x=y)')
axes[2].set_xlabel('Quantiles théoriques (Poisson)')
axes[2].set_ylabel('Quantiles observés')
axes[2].set_title(f'QQ-plot vs Loi de Poisson (λ={lambda_poisson:.2f})')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../sorties/graphiques/analyse_cible.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Graphique sauvegardé : ../sorties/graphiques/analyse_cible.png")

# 6. Export des statistiques
stats_cible = pd.DataFrame({
    'Statistique': ['Moyenne', 'Médiane', 'Variance', 'Écart-type', 'Min', 'Max', 
                    'Q1', 'Q3', 'Ratio Var/Mean', 'Taux de zéros (%)'],
    'Valeur': [cible.mean(), cible.median(), cible.var(), cible.std(), 
               cible.min(), cible.max(), cible.quantile(0.25), cible.quantile(0.75),
               ratio, zero_pct]
})
stats_cible.to_csv('../sorties/tableaux/stats_cible.csv', index=False)
print("✅ Statistiques sauvegardées : ../sorties/tableaux/stats_cible.csv")

print("\n" + "=" * 60)
print("ANALYSE TERMINÉE")
print("=" * 60)