#there are 2 types of encoding 
#1. Label Encoding
#2. One-Hot Encoding
#after it we do normalisation then standardisation of the data


#==========================================================
# PROJET MACHINE LEARNING 
#PREDECTION DE L ACHAT D UNE VOITURE
#==========================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

#=========================================================
#etape 1 : chargement de la base des donnees
#=========================================================

df = pd.read_csv("clients_voitures_sale.csv")
#=========================================================
#etape 2 : exploration des donnees
#=========================================================

print("\n=== apercu du dataset ===")
#afficher les 5 premieres lignes du dataset
print(df.head())

print("\n=== 5 dernieres lignes du dataset ===")
print(df.tail())

print("\n=== dimension du dataset ===")
print(df.shape)

print("\n=== colonnes")
print(df.columns)

print("\n=== informations")
print(df.info())
#info() affiche le type de chaque colonne, le nombre de valeurs non nulles et la mémoire utilisée par le DataFrame.

print("\n=== STATISTIQUES DESCRIPTIVES ===")
print(df.describe())


print("\n === fin de l analyses")
print("\n=== valeurs manquantes ===")
print(df.isnull().sum())
#true => valeur manquante | false => valeur non manquante
#sum() permet de compter le nombre de valeurs manquantes pour chaque colonne du DataFrame.
print("\n=== DOUBLONS ===")
print(df.duplicated().sum())

print("\n=== VALEURS UNIQUES :SEXE ===")
print(df["Sexe"].unique())

print("\n=== VALEURS UNIQUES :Ville ===")
print(df["Ville"].unique())

print("\n=== VALEURS UNIQUES :Marie ===")
print(df["Marie"].unique())

#compter le nombre de valeurs uniques pour chaque colonne du DataFrame.
print("\n=== reparation des Sexes")
print(df["Sexe"].value_counts(dropna=False))

print("\n=== reparation des Villes ===")
print(df["Ville"].value_counts(dropna=False))

print("\n=== reparation des Mariages ===")
print(df["Marie"].value_counts(dropna=False))

print("\n=== ages inferieurs a 18 ans ===")
print(df[df["Age"] < 18])

print("\n=== ages superieurs a 100 ans ===")
print(df[df["Age"] > 100])

print("\n=== SALAIRES NEGATIFS ===")
print(df[df["Salaire"] < 0])

#fin de l audit 
print("\n=== FIN DE L AUDIT DE BASES ===")

#NETTOYAGE DES DONNEES
print("\n=== NETTOYAGE DES DONNEES ===")

#1 supression des espaces
print("\n=== supression des espaces ===")
#colonnes contenant du texte
colonnes = ["Sexe", "Ville", "Marie", "Achat"]
# parcourir les colonnes 
for colonne in colonnes:
    #supprimer les espaces au debut et a la fin de chaque valeur
    df[colonne] = df[colonne].str.strip()

print("\n=== espaces suprimes")
#verification 
print(df["Ville"].unique())

#UNIFORMISATION DES ECRITURES
print("\n===UNIFORMISATION")
#TOUT LES VALEURS DEVIENNENT SOIT "Homme" SOIT "Femme"
df["Sexe"] = df["Sexe"].str.capitalize()

df["Ville"] = df["Ville"].str.title()
# we use title() to capitalize the first letter of each word in the string, and lowercase the rest of the letters.

#Marie
df["Marie"] = df["Marie"].str.capitalize()

#achat 
df["Achat"] = df["Achat"].str.capitalize()
print("\n=== Uniformisation terminee.")
#verificaation
print(df["Sexe"].unique())
print(df["Achat"].unique())


print("\n=== corrction des villes ===")
df["Ville"] = df["Ville"].replace({
    "Constantine" : "Constantine",
    "Constatine" : "Constantine",
    "Constantiine" : "Constantine",

    "Oran" : "Oran",
    "Orann" : "Oran",

    "Alger" : "Alger",
    "Algre" : "Alger",

    "Annaba" : "Annaba",
    "Annabaa" : "Annaba",

    "Tlemcen" : "Tlemcen",

    "setif" : "Setif",
    "Setiff" : "Setif",


})
print(df["Ville"].unique())

#valeur manquantes
print("\n=== VALEURS MANQUANTES ===")
print(df.isnull().sum())
#remplacer l age manquant par la moyenne de la colonne Age
df["Age"] = df["Age"].fillna(df["Age"].mean())
#remplacer le salaire manquant par la moyenne
df["Salaire"] = df["Salaire"].fillna(df["Salaire"].mean())

df["Ville"] = df["Ville"].fillna(df["Ville"].mode()[0]) # remplir les valeurs manquantes par la valeur la plus frequente
#apres le traitement
print(df.isnull().sum())

#valeur aberrantes
print("\n=== AGES ===")
#supression les ages impossibles
df = df[(df["Age"] >= 18) & (df["Age"] <= 100)]
print("nombre de lignes:", len(df))

print("\n=== SALAIRES ===")
#suppression les salaires NEGATIFS
df = df[df["Salaire"] >= 0]
print("nombre de lignes:", len(df))

# supression des doublons
print("\n===SUPRESSION DES DOUBLONS ===")
# nombre de lignes avant la suppression des doublons
print("nombre de lignes avant la suppression des doublons:", len(df))
print("nombre de doublons:", df.duplicated().sum())
# supression des doublons
df = df.drop_duplicates()
print("nombre de lignes après la suppression des doublons:", len(df))
print("doublants apres supprestion:", df.duplicated().sum())

#reindexation des ids
print("\n=== REINDEXATION DES IDS ===")
df = df.reset_index(drop=True)
#recreer les ids 1 a 4 
df["ID  "] = range(1, len(df) + 1)
print(f"IDS reindexes de 1 a {len(df)}")
#caggle est un site web qui propose des competitions de machine learning, des datasets et des kernels pour les data scientists. Il permet aux utilisateurs de collaborer, de partager leurs travaux et d'apprendre de nouvelles techniques en data science.

#=========================================================
#visualisation des donnees
#=========================================================
print("\n=== VISUALISATION DES DONNEES ===")
achat = df["Achat"].value_counts()
#creer une figure de taille 6*4
plt.figure(figsize=(6, 4))
# creeer une graphique a barres
plt.bar(achat.index, achat.values)
#ajouter un titre et 
plt.title("Nombre de clients ayant achete ou non une voiture")
plt.xlabel("Achat")
plt.ylabel("Nombre de clients")
#afficher le graphique
plt.show()

#DISTRIBUTION DES AGES
plt.figure(figsize=(7, 4))
plt.hist(df["Age"], bins=10, edgecolor="black")

plt.title("Distribution des ages des clients")
plt.xlabel("Age")
plt.ylabel("Nombre de clients")
plt.show()

#RELATION ENTRE L AGE ET LE SALAIRE
plt.figure(figsize=(7, 5))
plt.scatter(df["Age"], df["Salaire"], alpha=0.5)
plt.title("Relation entre l'age et le salaire des clients")
plt.xlabel("Age")
plt.ylabel("Salaire (DA)")
plt.show()

print("\n=== FIN DE LA VISUALISATION DES DONNEES ===")

#preparation des donnees
print("\n=== ENCODAGE DES DONNEES ===")

label_encoder = LabelEncoder()
#encoder les colonnes categorique
colonnes = ["Sexe", "Ville", "Marie", "Achat"]
#encodage des colonnes
for colonne in colonnes:
    df[colonne] = label_encoder.fit_transform(df[colonne])
print("\n=== RESULTAT DE L ENCODAGE ===")
print(df.head())