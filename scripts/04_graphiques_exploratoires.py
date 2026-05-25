"""
Script 3 : Graphiques exploratoires
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Création des dossiers de sortie si nécessaire
os.makedirs('../sorties/graphiques', exist_ok=True)

# Chargement des données
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

print("=" * 60)
print("GRAPHIOUES EXPLORATOIRES")
print("=" * 60)

# Style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ============================================================================
# GRAPHIQUE 1 : Histogramme de la variable cible
# ============================================================================
print("\n1. Création de l'histogramme de num_applicants...")

plt.figure(figsize=(10, 6))
sns.histplot(df['num_applicants'], bins=15, kde=True, color='steelblue', edgecolor='black')
plt.axvline(df['num_applicants'].mean(), color='red', linestyle='--', label=f'Moyenne = {df["num_applicants"].mean():.2f}')
plt.axvline(df['num_applicants'].median(), color='green', linestyle='--', label=f'Médiane = {df["num_applicants"].median():.2f}')
plt.xlabel('Nombre de candidatures')
plt.ylabel('Fréquence')
plt.title('Distribution du nombre de candidatures')
plt.legend()
plt.tight_layout()
plt.savefig('../sorties/graphiques/histogramme_cible.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : histogramme_cible.png")

# ============================================================================
# GRAPHIQUE 2 : Boxplot budget vs candidatures
# ============================================================================
print("\n2. Création du boxplot budget vs candidatures...")

# Création de catégories de budget pour le boxplot
df['budget_cat'] = pd.cut(df['budget_usd'], bins=5)

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='budget_cat', y='num_applicants', palette='Blues')
plt.xlabel('Budget (USD) - par tranches')
plt.ylabel('Nombre de candidatures')
plt.title('Relation entre le budget et le nombre de candidatures')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('../sorties/graphiques/boxplot_budget.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : boxplot_budget.png")

# ============================================================================
# GRAPHIQUE 3 : Boxplot durée vs candidatures
# ============================================================================
print("\n3. Création du boxplot durée vs candidatures...")

df['duree_cat'] = pd.cut(df['duration_days'], bins=5)

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='duree_cat', y='num_applicants', palette='Greens')
plt.xlabel('Durée (jours) - par tranches')
plt.ylabel('Nombre de candidatures')
plt.title('Relation entre la durée et le nombre de candidatures')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('../sorties/graphiques/boxplot_duree.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : boxplot_duree.png")

# ============================================================================
# GRAPHIQUE 4 : Barplot des catégories
# ============================================================================
print("\n4. Création du barplot par catégorie...")

# Calcul des moyennes par catégorie
moyennes_cat = df.groupby('category')['num_applicants'].mean().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
bars = plt.bar(moyennes_cat.index, moyennes_cat.values, color='coral', edgecolor='black')
plt.xlabel('Catégorie')
plt.ylabel('Nombre moyen de candidatures')
plt.title('Nombre moyen de candidatures par catégorie')
plt.xticks(rotation=45, ha='right')

# Ajout des valeurs sur les barres
for bar, val in zip(bars, moyennes_cat.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
             f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('../sorties/graphiques/barplot_categories.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : barplot_categories.png")

# ============================================================================
# GRAPHIQUE 5 : Scatter plot budget vs candidatures
# ============================================================================
print("\n5. Création du scatter plot budget vs candidatures...")

plt.figure(figsize=(10, 6))
plt.scatter(df['budget_usd'], df['num_applicants'], alpha=0.5, c='steelblue', edgecolors='white')

# Ligne de tendance
z = np.polyfit(df['budget_usd'], df['num_applicants'], 1)
p = np.poly1d(z)
plt.plot(df['budget_usd'].sort_values(), p(df['budget_usd'].sort_values()), 
         'r--', linewidth=2, label=f'Tendance (pente = {z[0]:.4f})')

plt.xlabel('Budget (USD)')
plt.ylabel('Nombre de candidatures')
plt.title('Relation Budget vs Nombre de candidatures')
plt.legend()
plt.tight_layout()
plt.savefig('../sorties/graphiques/scatter_budget.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : scatter_budget.png")

# ============================================================================
# GRAPHIQUE 6 : Scatter plot durée vs candidatures
# ============================================================================
print("\n6. Création du scatter plot durée vs candidatures...")

plt.figure(figsize=(10, 6))
plt.scatter(df['duration_days'], df['num_applicants'], alpha=0.5, c='seagreen', edgecolors='white')

# Ligne de tendance
z2 = np.polyfit(df['duration_days'], df['num_applicants'], 1)
p2 = np.poly1d(z2)
plt.plot(df['duration_days'].sort_values(), p2(df['duration_days'].sort_values()), 
         'r--', linewidth=2, label=f'Tendance (pente = {z2[0]:.4f})')

plt.xlabel('Durée (jours)')
plt.ylabel('Nombre de candidatures')
plt.title('Relation Durée vs Nombre de candidatures')
plt.legend()
plt.tight_layout()
plt.savefig('../sorties/graphiques/scatter_duree.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : scatter_duree.png")

# ============================================================================
# GRAPHIQUE 7 : Matrice de corrélation
# ============================================================================
print("\n7. Création de la matrice de corrélation...")

plt.figure(figsize=(8, 6))
corr_matrix = df[['budget_usd', 'duration_days', 'num_applicants']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f', square=True)
plt.title('Matrice de corrélation des variables numériques')
plt.tight_layout()
plt.savefig('../sorties/graphiques/matrice_correlation.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : matrice_correlation.png")

# ============================================================================
# GRAPHIQUE 8 : Violin plot par catégorie
# ============================================================================
print("\n8. Création du violin plot par catégorie...")

plt.figure(figsize=(14, 7))
sns.violinplot(data=df, x='category', y='num_applicants', palette='Set3')
plt.xlabel('Catégorie')
plt.ylabel('Nombre de candidatures')
plt.title('Distribution du nombre de candidatures par catégorie')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('../sorties/graphiques/violin_categories.png', dpi=300)
plt.close()
print("   ✅ Sauvegardé : violin_categories.png")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("RÉCAPITULATIF DES GRAPHIQUES GÉNÉRÉS")
print("=" * 60)
print("""
📁 Dossier : ../sorties/graphiques/

1. histogramme_cible.png      - Distribution de la variable cible
2. boxplot_budget.png          - Budget vs Candidatures
3. boxplot_duree.png           - Durée vs Candidatures
4. barplot_categories.png      - Moyennes par catégorie
5. scatter_budget.png          - Nuage de points Budget
6. scatter_duree.png           - Nuage de points Durée
7. matrice_correlation.png     - Corrélations numériques
8. violin_categories.png       - Distribution par catégorie
""")

print("\n✅ Script 3 terminé avec succès !")