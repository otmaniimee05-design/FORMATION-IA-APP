# la regression logistique est une technique de classification qui permet de prédire la probabilité qu'une observation appartienne à une classe particulière. Contrairement à la régression linéaire, qui prédit une valeur continue, la régression logistique prédit une valeur binaire (0 ou 1).
# il y a 3 etapes principales dans la regression logistique :
# 1. calculer Z 
# Z = b0 + b1 * x1 + b2 * x2 + ... + bn * xn | x est la variable independante et b est le coefficient de regression 
# les b sont apris et les x sont les variables d entree
# 2. calculer la fonction sigmoide
# sigmoide(Z) or p = 1 / (1 + e^(-Z)) | p=> 0.5 => classe 1 | p<0.5 => classe 0 . LE SEUIL (threshold) est 0.5 par defaut mais peut etre modifie en fonction du probleme.
# 3. calculer la fonction de cout 
#=========================================================
#IMPORTATION DES LIBRAIRIES
#==========================================================

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

#========================================================
#lecture des fichiers csv
#========================================================

#lire les fichiers csv contenantles donnees des patients
data = pd.read_csv("patients_cancer_test(1).csv")

#========================================================
#apercu des donnees
#========================================================

print("\n=== apercu du dataset ===")
print(data.info())

print("\n=== description du dataset ===")
print(data.describe())

#========================================================
#SEPARATION DES VARIABLES 
#========================================================
x = data[['Sexe', 'Age', 'IMC', 'Fumeur']]
# 0 => non malade | 1 => malade
y = data['Cancer']
#afficher le nombre de patients malades et non malades
print("\n=== nombre de patients malades et non malades ===")
print(f"\nx contient {x.shape[0]} patients et {x.shape[1]} characteristiques")
#afficher le nombre total de patients dans la variable cible y
print(f"y contient {y.shape[0]} patients")
#========================================================
#division du donnes (TRAIN / VALIDATION / TEST)
#========================================================
x_train, x_temp, y_train, y_temp = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=42
)

x_validation, x_test, y_validation, y_test = train_test_split(
    x_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

#======================================================
#verification des tailles 
#======================================================

print(" NOMBRE DE PATIENT ")
print(f"train  : {len(x_train)} patient ({len(x_train)/len(data)*100:.0f}% des donnes)")
print(f"validation : {len(x_validation)} patient ({len(x_validation)/len(data)*100:.0f}% des donnes)")
print(f"test : {len(x_test)} patient ({len(x_test)/len(data)*100:.0f}% des donnes)")


#CREATION DU MODELE
modele= LogisticRegression()

#entrainement DU MODELE
modele.fit(x_train, y_train)

#VALIDATION DU MODELE 

prediction_validation = modele.predict(x_validation)

#calculer la precision sur les donnees de validation

prediction_validation =modele.predict(x_validation)

accuracy_validation = accuracy_score(y_validation, prediction_validation)
print(f"{accuracy_validation:.4f}({accuracy_validation*100:.2f}%)")
# EVALUATION SUR LES TESTES 
prediction_test = modele.predict(x_test)
accuracy_test = accuracy_score(y_test, prediction_test)
print("/n===== ACCURACY TEST====")
print(f"{accuracy_test:.4f}({accuracy_test*100:.2f}%)")
# prediction pour un nouveu patient 
# creation dun nouveau patient avec ses caracteristique 
nouveau_patient = [[1, 60, 32, 1]]

#classe predite
classe = modele.predict(nouveau_patient)
print("/n==== classe predite ====")
print(f"classe : {classe[0]}(0 = non malade, 1 = malade)")
print("\n === MATRICE DE CONFUSION ===")
cm = confusion_matrix(y_test, prediction_test)
#afficher la matrice
print(cm)
print("\n INTERPRETATION :")
print("VN = vrais negatifs : non malade predit non malade")
print("FP = faux positifs : non malade predit non malade")
print("fN = faux negatives : malade predit non malade ")
print("VP = vrais positifs : malade predit malade")

print("\nDisposition de matrice :")
print("[[VN FP]]")
print("[[FN VP]]")
