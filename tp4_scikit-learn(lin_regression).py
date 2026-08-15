#sklearn = sckit-learn = library for machine learning in python. It provides simple and efficient tools for data mining and data analysis. It is built on NumPy, SciPy, and matplotlib.
#python -m pip install U scikit-learn we use this command to install scikit-learn library
import pandas as pd #pour manipuler les données sous forme de tableaux (dataframes)
from sklearn.linear_model import LinearRegression #pour creer un modèle de regression lineaire
from sklearn.model_selection import train_test_split #pour diviser les données en ensembles d'entraînement et de test
from sklearn.metrics import mean_squared_error, r2_score #mse pour le calculer l'erreur quadratique moyenne et r2 pour le coefficient de determination
import numpy as np 
df =pd.read_csv("maisons_regression.csv",sep=";") #on charge le fichier csv dans un dataframe
#affiche les premieres lignes pour verifier que le fichier a été chargé correctement
print(df.head()) 
#afficher les dernieres lighnes 
print(df.tail())
#afficher les nombre de lignes et de colonnes du dataframe
print(df.shape)
#afficher les colonnes du dataframe
print(df.columns)
#afficher les information sur les colonnes du dataframev(type de données, nombre de valeurs non nulles, etc.#)
print(df.info())
x=df[["Surface (m²)"]] #on selectionne les colonnes "surface" et "nb_pieces" comme variables independantes 
y=df["Prix (euro)"] #on selectionne la colonne "prix" comme variable dependante
# 1 crochet pour selectionner une seule colonne et 2 crochets pour selectionner plusieurs colonnes
# verification des dimensions de x et y
print(x.shape)
print(y.shape)
x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.30, random_state=42) #random_state=42 pour que les résultats soient reproductibles
#deuxieme division : 50% pour le test et 50% pour la validation
x_test, x_validation, y_test, y_validation = train_test_split(x_temp, y_temp, test_size=0.50, random_state=42)
#verification des tailles des ensembles d'entrainement, de test et de validation
print("train :" , x_train.shape) 
print("validation :" , x_validation.shape)
print("test :" , x_test.shape)
# creation du modele de regression lineaire
model = LinearRegression() 
#entrainement du modele sur les données d'entrainement
model.fit(x_train, y_train) 
#prediction sur les données de test
y_validation_pred = model.predict(x_validation)
#calcul de l'erreur quadratique moyenne et du coefficient de determination
validation_mse = mean_squared_error(y_validation, y_validation_pred)
y_test_pred = model.predict(x_test)
mse = mean_squared_error(y_test, y_test_pred)

print("Validation MSE:", validation_mse)
#calcul de R²
# R² = 1 = modele parfait
r2 = r2_score(y_test, y_test_pred)
print("R²:", r2)
#affichage des resultats 
print("mse :", mse)
print("r2 :", r2)
nouvelle_maisson = [[155]]
#prediction du prix de la nouvelle maison
prix_estime = model.predict(nouvelle_maisson)
print("Prix estime pour une maison de 155 m² :", prix_estime[0],"euros")
