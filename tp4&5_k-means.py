#k-means est un regroupement non supervisé qui permet de regrouper des données en fonction de leurs caractéristiques.
import pandas as pd
from sklearn.cluster import KMeans
#creation du data frame 
data = {
    "Animal": [
        "Chien", "Chien", "Chien",
        "Poule", "Poule", "Poule",
        "Vache", "Vache", "Vache"
    ],

    "Pattes": [
        4, 4, 4,
        2, 2, 2,
        4, 4, 4
    ],

    "Poids (kg)": [
        30, 35, 25,
        2, 3, 4,
        450, 500, 480
    ]
}
#transformation du dictionnaire en DataFrame
df = pd.DataFrame(data)
print("=== DONNEES ===")
print(df)
print("\nNOMS DES ANIMAUX :", len(df))
print("colonnes :", list(df.columns))

#==============================================
#preparation des donnes
#==============================================


#x represente les caracteristiques des animaux (pattes et poids)
X = df[["Pattes", "Poids (kg)"]]
print("\n=== CARACTERISTIQUES ===")
print(X)

#==============================================
#creation du modele
#===============================================
modele = KMeans(n_clusters=3, random_state=42)
#==============================================
#entrainement du modele
#==============================================
#fit() lance l algorithme
modele.fit(X)

#==============================================
#evaluation du modele
#==============================================

#ON UTILISE ICI L INTERIA (WCSS) .
print("\n=== EVALUATION ===")

print("Inertia (WCSS) :", modele.inertia_)

#==============================================
#PREDICTION D UN NOUVELLE ANIMAL
#==============================================

nouvelle_animal = [[4, 28]]  # Un animal avec 4 pattes et un poids de 40 kg
#predict() cherche le centroide
#le plus proche du nouvelle animal
cluster = modele.predict(nouvelle_animal)

print("\n=== NOUVEL ANIMAL ===")
print("pattes :", nouvelle_animal[0][0])
print("poids (kg) :", nouvelle_animal[0][1], "kg")
print("CLUSTER TROUVE :", cluster[0])
