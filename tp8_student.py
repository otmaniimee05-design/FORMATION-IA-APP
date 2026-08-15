import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
# importing tensorflow and keras
import tensorflow as tf
import keras 
from keras import layers 
#fixer l aleatoire pour avoir les memes resultats 
tf.random.set_seed(42)
np.random.seed(42)

#verifier les versions de tf and keras
print("Tensorflow version:", tf.__version__)
print("Keras version:", keras.__version__)
#Charger les donnees 
#================================================
df = pd.read_csv("etudiants.csv", sep=",")
#variable d entree x et variable de sortie y
X = df[["Heures d'étude", 'Absences', 'Note précédente']]
y = df["Réussite"]
print ("nombre detudiants :", len(df))
print ("repartition des etudiants selon la réussite :\n", df["Réussite"].value_counts().to_dict())
#================================================
#SEPARATION 70% TRAIN 15% VALIDATION 15% TEST
x_train, x_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)
x_test_scaled = scaler.transform(x_test)
#================================================
#CONSTRUIRE LE MLP avec keras
model = keras.Sequential([
    layers.Dense(10, activation='relu', input_shape=(3,)),
    layers.Dense(5, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
#================================================
#COMPILER LE MODELE
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# afficher le resume du modele
model.summary()
#================================================
#ENTRAINER LE MODELE
history = model.fit(x_train_scaled, y_train, epochs=50, batch_size=16, validation_data=(x_val_scaled, y_val))
# epochs : nombre de fois que le modele va voir les donnees d entrainement
# batch_size : nombre d exemples que le modele va voir avant de mettre a jour les poids
#valisation_data : donnees de validation pour evaluer le modele a chaque epoch

#================================================
#VALIDATION DU MODELE
validation_data = (x_val_scaled, y_val),
test_loss, test_acc = model.evaluate(x_test_scaled, y_test, verbose=0)
#verbose=0 : pas d affichage
#afficher la precision du modele sur les donnees de test
print(f"\n Accuracy - test: {test_acc:.2f}")
#afficher la valeur de la perte sur les donnees de test
print(f"Loss - test: {test_loss:.4f}")

y_test_proba = model.predict(x_test_scaled, verbose=0)

#transformer les probabilites en classes (0 ou 1) avec un seuil de 0.5
y_test_pred = (y_test_proba > 0.5).astype(int).flatten()
#afficher le rapport de classification
print("\nClassification Report:\n")
print(classification_report(y_test, y_test_pred, target_names=["Echec", "Reussite"]))
#================================================
#creer les donnees de test pour un nouvel etudiant
nouveau = np.array([[10, 2, 14]])
nouveau_scaled = scaler.transform(nouveau)
#calculer la probabilite de reussite pour le nouvel etudiant
probabilite = model.predict(nouveau_scaled, verbose=0)[0][0]
#transformer la probabilite en classe (0 ou 1) avec un seuil de 0.5
prediction =  1 if probabilite > 0.5 else 0

print(f"\n prediction pour le nouvel etudiant :")
#afficher la prediction finale (reussite ou echec) pour le nouvel etudiant
print(" ->(Reussite)" if prediction == 1 else " ->(Echec)")

