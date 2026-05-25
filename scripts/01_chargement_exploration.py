import pandas as pd
import numpy as np

# 1. Chargement
df = pd.read_csv('../data/synthetic_freelance_jobs.csv')

# 2. Aperçu général
print("Shape:", df.shape)
print("\nColonnes:", df.columns.tolist())
print("\nPremières lignes:\n", df.head())
print("\nInfos:\n", df.info())

# 3. Statistiques descriptives
stats_desc = df.describe()
stats_desc.to_csv('../sorties/tableaux/stats_desc.csv')

# 4. Valeurs manquantes
print("\nValeurs manquantes:\n", df.isnull().sum())