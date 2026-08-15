import pandas as pd

# Charger le fichier CSV
df = pd.read_csv("iris.csv")

# ===== AFFICHER LES COLONNES =====
print("=== Colonnes disponibles ===")
print(df.columns.tolist())
print("\n")

# ===== SÉLECTIONNER UNE COLONNE =====
print("=== 1. Sélectionner une colonne ===")
print(df["Sepal.Length"])  # Notez le point !
print("\n")
# ===== SÉLECTIONNER PLUSIEURS COLONNE =====
print("=== 2. Sélectionner plusieurs colonnes ===")
print(df[["Sepal.Length", "Species"]])  # Plusieurs colonnes
print("\n")

# ===== SÉLECTIONNER DES LIGNES =====
print("=== 4. 1ère ligne (par position) ===")
print(df.iloc[0])  # 1ère ligne (index 0)
print("\n")

# ===== SÉLECTIONNER DES LIGNES DE 0 A 2=====
print("=== 5. Lignes 0 à 2 ===")
print(df.iloc[0:3])  # Lignes 0, 1, 2
print("\n")
# ===== SÉLECTIONNER  1ère ligne (par index)=====
print("=== 6.  1ère ligne (par index) ===")
print(df.loc[0])  # 1ère ligne
print("\n")

# ===== SÉLECTIONNER AVEC CONDITIONS SIMPLE =====
print("=== 8. Condition simple  ===")
print(df[df["Sepal.Length"] > 6])
print("\n")
# ===== SÉLECTIONNER AVEC CONDITIONS =====
print("=== 9. Condition - Species == 'setosa' ===")
print(df[df["Species"] == "setosa"])
print("\n")
# ===== SÉLECTIONNER AVEC CONDITIONS MULTIPLE =====
print("=== 10. Conditions multiples ===")
print(df[(df["Sepal.Length"] > 6) & (df["Sepal.Width"] > 3)])
import pandas as pd

# Charger le fichier CSV
df = pd.read_csv("iris.csv")

# ===== AJOUTER UNE COLONNE =====
print("=== 1. Ajouter une colonne avec des valeurs ===")

# On crée une nouvelle colonne "Sepal.Area" = Longueur × Largeur
df["Sepal.Area"] = df["Sepal.Length"] * df["Sepal.Width"]

# df[["col1", "col2", "col3"]] = sélectionne plusieurs colonnes (2 crochets)
# .head() = affiche les 5 premières lignes uniquement
print(df[["Sepal.Length", "Sepal.Width", "Sepal.Area"]].head())
print("\n")


# ===== AJOUTER UNE COLONNE CONDITIONNELLE =====
print("=== 2. Ajouter une colonne booléenne (condition) ===")

# On crée une colonne "Grande.Fleur" qui est Vrai si Sepal.Length > 5.5
# Le résultat sera True ou False pour chaque ligne
df["Grande.Fleur"] = df["Sepal.Length"] > 5.5