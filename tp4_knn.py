# on utilise le KNN pour la classification et la regression.
#pour cslculer la distance entre les points on utilise la distance euclidienne.
#distance euclidienne = sqrt(sum((x1 - x2)^2))
#normalisation des données = (x - min(x)) / (max(x) - min(x))
from xml.parsers.expat import model

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np
#creer les données d'entrainement et de test
data = {
    "Taille (cm)": [150, 160, 170, 180, 155, 165, 175, 185, 145, 190, 158, 168, 178, 188, 152, 162, 172, 182, 148, 192],
    "Poids (kg)": [50, 55, 65, 75, 52, 60, 70, 80, 48, 85, 54, 62, 72, 82, 51, 58, 68, 78, 49, 88],
    "Catégorie": ["Petit", "Petit", "Moyen", "Grand", "Petit", "Moyen", "Grand", "Grand", "Petit", "Grand",
                  "Petit", "Moyen", "Grand", "Grand", "Petit", "Moyen", "Grand", "Grand", "Petit", "Grand"]
}
#creer un dataframe pandas
df = pd.DataFrame(data)
print("MES DONNEES D'ENTRAINEMENT : ")
print(df)
print("\n Informations sur les colonnes : ")
print(f"nombre de lignes  : {len(df)}")
print(f"colonnes : {list(df.columns)}")
print(f"\n categories : \n{df['Catégorie'].value_counts()}")
#_________________________________________________________
#preparation de variables d'entrainement et de test
#_________________________________________________________
# x=taille et poids sont les caractéristiques 
x=df[["Taille (cm)", "Poids (kg)"]]
#y=la catégorie
y=df["Catégorie"]
print(f"\n x : {x.shape} ") #20 personnes, 2 caractéristiques
print(f"\n y : {y.shape} ") #20 personnes
#division des données en ensembles d'entrainement et de test
x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.3, random_state=42)
#deuxieme division : 50% pour le test et 50% pour la validation
x_test, x_validation, y_test, y_validation = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)
#verification des tailles des ensembles
print(f"\n === divisions des données ===")
print(f"Ensemble d'entraînement : {x_train.shape[0]} personnes")
print(f"Ensemble de validation : {x_validation.shape[0]} personnes")
print(f"Ensemble de test : {x_test.shape[0]} personnes") 
#__________________________________________________________
#creation du modele KNN
#__________________________________________________________
modele = KNeighborsClassifier(n_neighbors=3) #k=3
#entrainement du modele
modele.fit(x_train, y_train)
#__________________________________________________________
#validation du modele
#__________________________________________________________
y_pred_validation = modele.predict(x_validation)
#calcul de la precision sur la validation
#accuracy_score fonction qui calcule le pourcentage de bonnes predictions
#compare les vrai catégories avec les catégories prédites
validation_accuracy = accuracy_score(y_validation, y_pred_validation)
print(f"\n === validation du modele ===")
print(f"Précision sur l'ensemble de validation : {validation_accuracy*100:.2f}%")
print(f"soit {validation_accuracy*100}% de bonnes predictions")

# test of model
y_test_pred = modele.predict(x_test)
test_accuracy = accuracy_score(y_test, y_test_pred)
#__________-__________________________________________________________
#prediction d'une nouvelle personne
#__________________________________________________________
#creer une nouvelle perssone
nouvelle_perssone = [[175, 72]] #taille=165cm, poids=60kg
categorie = modele.predict(nouvelle_perssone)
print(f"\n === prediction d'une nouvelle personne ===")
print(f"Nouvelle personne : Taille = {nouvelle_perssone[0][0]} cm, Poids = {nouvelle_perssone[0][1]} kg")
print(f"Catégorie prédite : {categorie[0]}")    
print("\n " + "-"*40 )
#prediction pour 2 nouvelles personnes
nouvelles_personnes = [[160, 55], [185, 80]] 
categories = modele.predict(nouvelles_personnes)
print(f"\n === prediction pour 2 nouvelles personnes ===")
for i, personne in enumerate(nouvelles_personnes):
    print(f"Nouvelle personne {i+1} : Taille = {personne[0]} cm, Poids = {personne[1]} kg")
    print(f"Catégorie prédite : {categories[i]}")
    print("\n " + "-"*40 )