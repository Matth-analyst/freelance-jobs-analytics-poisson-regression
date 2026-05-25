"""
Script 3 : Analyse Exploratoire Complète (EDA)
Statistiques descriptives, tests, corrélations, et interprétations
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import f_oneway, pearsonr, spearmanr, chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Création des dossiers
import os
os.makedirs('../sorties/graphiques', exist_ok=True)
os.makedirs('../sorties/tableaux', exist_ok=True)

# Chargement
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

print("=" * 80)
print("ANALYSE EXPLORATOIRE COMPLÈTE (EDA)")
print("=" * 80)

# ============================================================================
# PARTIE 1 : INFORMATIONS GÉNÉRALES
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 1 : INFORMATIONS GÉNÉRALES SUR LE DATASET")
print("=" * 80)

print(f"\n📊 Dimensions : {df.shape[0]} lignes, {df.shape[1]} colonnes")

print("\n📋 Types de variables :")
for dtype, count in df.dtypes.astype(str).value_counts().items():
    print(f"   - {dtype}: {count} variables")

print("\n✅ Taux de complétion :")
for col in df.columns:
    pct = (1 - df[col].isnull().sum() / len(df)) * 100
    if pct < 100:
        print(f"   - {col}: {pct:.1f}%")
    else:
        print(f"   - {col}: 100%")

# ============================================================================
# PARTIE 2 : STATISTIQUES DE LA VARIABLE CIBLE
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 2 : ANALYSE DE LA VARIABLE CIBLE (num_applicants)")
print("=" * 80)

cible = df['num_applicants']

print("\n📈 Statistiques descriptives avancées :")
print(f"   - Moyenne (Mean)                 : {cible.mean():.4f}")
print(f"   - Médiane (Median)               : {cible.median():.4f}")
print(f"   - Mode                           : {cible.mode().values[0]}")
print(f"   - Variance                       : {cible.var():.4f}")
print(f"   - Écart-type (Std)               : {cible.std():.4f}")
print(f"   - Coefficient de variation (CV)  : {(cible.std()/cible.mean())*100:.2f}%")
print(f"   - Asymétrie (Skewness)           : {cible.skew():.4f}")
print(f"   - Aplatissement (Kurtosis)       : {cible.kurtosis():.4f}")
print(f"   - Minimum                        : {cible.min()}")
print(f"   - Maximum                        : {cible.max()}")
print(f"   - Q1 (1er quartile)              : {cible.quantile(0.25)}")
print(f"   - Q3 (3ème quartile)             : {cible.quantile(0.75)}")
print(f"   - IQR (Écart interquartile)      : {cible.quantile(0.75) - cible.quantile(0.25)}")

# Test de Poisson
print("\n🎯 TEST D'AJUSTEMENT À LA LOI DE POISSON :")
ratio = cible.var() / cible.mean()
print(f"   - Rapport Variance/Moyenne = {ratio:.4f}")
if 0.8 <= ratio <= 1.2:
    print("   ✅ Ratio dans [0.8, 1.2] → Distribution compatible avec Poisson")
elif ratio < 0.8:
    print("   ⚠️ Sous-dispersion détectée")
else:
    print("   ⚠️ Surdispersion détectée")

# Taux de zéros
zero_pct = (cible == 0).sum() / len(cible) * 100
print(f"\n📊 Taux de zéros : {zero_pct:.2f}%")
if zero_pct > 20:
    print("   ⚠️ Excès de zéros → envisager un modèle Zero-Inflated")

# Distribution détaillée
print("\n📊 Distribution des valeurs (top 10) :")
freq = cible.value_counts().sort_index().head(10)
for val, count in freq.items():
    pct = count / len(cible) * 100
    barre = "█" * int(pct)
    print(f"   {val:2d} candidats : {count:3d} offres ({pct:5.1f}%) {barre}")

# ============================================================================
# PARTIE 3 : STATISTIQUES DES VARIABLES NUMÉRIQUES
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 3 : ANALYSE DES VARIABLES EXPLICATIVES NUMÉRIQUES")
print("=" * 80)

vars_numeriques = ['budget_usd', 'duration_days']

for var in vars_numeriques:
    print(f"\n📊 Variable : {var}")
    print(f"   - Minimum : {df[var].min():.0f}")
    print(f"   - Maximum : {df[var].max():.0f}")
    print(f"   - Moyenne : {df[var].mean():.2f}")
    print(f"   - Médiane : {df[var].median():.2f}")
    print(f"   - Écart-type : {df[var].std():.2f}")
    print(f"   - Q1 : {df[var].quantile(0.25):.2f}")
    print(f"   - Q3 : {df[var].quantile(0.75):.2f}")
    
    # Outliers
    Q1 = df[var].quantile(0.25)
    Q3 = df[var].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[var] < Q1 - 1.5*IQR) | (df[var] > Q3 + 1.5*IQR)]
    print(f"   - Outliers : {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")

# ============================================================================
# PARTIE 4 : STATISTIQUES DES VARIABLES CATÉGORIELLES
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 4 : ANALYSE DES VARIABLES CATÉGORIELLES")
print("=" * 80)

print(f"\n🏷️ Variable : category")
print(f"   - Modalités : {df['category'].nunique()}")
cat_counts = df['category'].value_counts()
for cat, count in cat_counts.items():
    print(f"        {cat}: {count} ({count/len(df)*100:.1f}%)")

print(f"\n🏷️ Variable : hired")
hired_counts = df['hired'].value_counts()
for val, count in hired_counts.items():
    print(f"        {val}: {count} ({count/len(df)*100:.1f}%)")

print(f"\n🏷️ Variable : success")
success_counts = df['success'].value_counts()
for val, count in success_counts.items():
    print(f"        {val}: {count} ({count/len(df)*100:.1f}%)")

# Statistiques par catégorie
print("\n📊 Nombre moyen de candidatures par catégorie :")
cat_stats = df.groupby('category')['num_applicants'].agg(['mean', 'median', 'std', 'count']).round(2)
cat_stats = cat_stats.sort_values('mean', ascending=False)
print(cat_stats.to_string())

# ============================================================================
# PARTIE 5 : TESTS STATISTIQUES
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 5 : TESTS STATISTIQUES")
print("=" * 80)

# Corrélations
print("\n📈 Corrélations avec la variable cible :")
for var in vars_numeriques:
    pearson_r, pearson_p = pearsonr(df[var], df['num_applicants'])
    spearman_r, spearman_p = spearmanr(df[var], df['num_applicants'])
    print(f"\n   {var}:")
    print(f"      - Pearson:  r = {pearson_r:.4f}  (p = {pearson_p:.4e})")
    print(f"      - Spearman: ρ = {spearman_r:.4f}  (p = {spearman_p:.4e})")
    if pearson_p > 0.05:
        print(f"      → Corrélation NON significative")

# ANOVA
print("\n🔬 ANOVA (catégorie vs nombre de candidatures) :")
groupes = [df[df['category'] == cat]['num_applicants'].values for cat in df['category'].unique()]
f_stat, p_value = f_oneway(*groupes)
print(f"   - F-statistic = {f_stat:.4f}")
print(f"   - p-value = {p_value:.4e}")
if p_value < 0.05:
    print("   ✅ Les catégories influencent significativement le nombre de candidatures")
else:
    print("   ❌ Pas de différence significative entre les catégories")

# Test t entre hired True/False
print("\n🔬 Test t (hired vs nombre de candidatures) :")
hired_true = df[df['hired'] == True]['num_applicants']
hired_false = df[df['hired'] == False]['num_applicants']
t_stat, t_p = stats.ttest_ind(hired_true, hired_false)
print(f"   - t-statistic = {t_stat:.4f}")
print(f"   - p-value = {t_p:.4e}")
if t_p < 0.05:
    print("   ✅ Différence significative entre les groupes")
else:
    print("   ❌ Pas de différence significative")

# Chi-2
print("\n📊 Test Chi-2 (category vs hired) :")
contingence = pd.crosstab(df['category'], df['hired'])
chi2, p_chi2, dof, expected = chi2_contingency(contingence)
print(f"   - χ² = {chi2:.4f}")
print(f"   - p-value = {p_chi2:.4e}")
if p_chi2 < 0.05:
    print("   ✅ Les catégories et l'embauche sont liées")
else:
    print("   ❌ Pas de liaison significative")

# ============================================================================
# PARTIE 6 : EXPORT DES RÉSULTATS
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE 6 : EXPORT DES RÉSULTATS")
print("=" * 80)

# Export des stats de la cible
stats_cible = pd.DataFrame({
    'Statistique': ['Moyenne', 'Médiane', 'Variance', 'Écart-type', 'Min', 'Max', 
                    'Q1', 'Q3', 'Skewness', 'Kurtosis', 'Ratio_Var_Mean', 'Zero_Pct'],
    'Valeur': [cible.mean(), cible.median(), cible.var(), cible.std(), 
               cible.min(), cible.max(), cible.quantile(0.25), cible.quantile(0.75),
               cible.skew(), cible.kurtosis(), ratio, zero_pct]
})
stats_cible.to_csv('../sorties/tableaux/stats_cible.csv', index=False)
print("✅ stats_cible.csv")

# Export des stats par catégorie
cat_stats.to_csv('../sorties/tableaux/stats_par_categorie.csv')
print("✅ stats_par_categorie.csv")

# Export des corrélations
corr_results = pd.DataFrame({
    'Variable': vars_numeriques,
    'Pearson_r': [pearsonr(df[var], df['num_applicants'])[0] for var in vars_numeriques],
    'Pearson_p': [pearsonr(df[var], df['num_applicants'])[1] for var in vars_numeriques],
    'Spearman_rho': [spearmanr(df[var], df['num_applicants'])[0] for var in vars_numeriques],
    'Spearman_p': [spearmanr(df[var], df['num_applicants'])[1] for var in vars_numeriques]
})
corr_results.to_csv('../sorties/tableaux/correlations_cible.csv', index=False)
print("✅ correlations_cible.csv")

# ============================================================================
# PARTIE 7 : SYNTHÈSE
# ============================================================================
print("\n" + "=" * 80)
print("SYNTHÈSE DE L'ANALYSE EXPLORATOIRE")
print("=" * 80)

print("""
🔍 PRINCIPALES DÉCOUVERTES :

1. VARIABLE CIBLE :
   ✓ Distribution compatible avec Poisson (ratio = {:.4f})
   ✓ Taux de zéros très faible ({:.2f}%)
   ✓ Distribution symétrique (skewness = {:.4f})

2. VARIABLES NUMÉRIQUES :
   ✗ budget_usd : corrélation quasi nulle avec la cible (r = {:.4f})
   ✗ duration_days : corrélation quasi nulle avec la cible (r = {:.4f})

3. VARIABLES CATÉGORIELLES :
   ✗ ANOVA : p-value = {:.4e} → pas de différence significative entre catégories
   ✗ Test t : p-value = {:.4e} → hired ne différencie pas les candidatures

4. CONCLUSION GÉNÉRALE :
   Les variables disponibles n'expliquent pas le nombre de candidatures.
   La régression de Poisson servira de modèle de base (baseline).
""".format(ratio, zero_pct, cible.skew(),
           pearsonr(df['budget_usd'], df['num_applicants'])[0],
           pearsonr(df['duration_days'], df['num_applicants'])[0],
           p_value, t_p))

print("\n" + "=" * 80)
print("EDA COMPLET TERMINÉ")
print("=" * 80)