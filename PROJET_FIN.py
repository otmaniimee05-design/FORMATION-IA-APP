import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Importing tensorflow and keras
import tensorflow as tf
import keras 
from keras import layers 
from tensorflow.keras.preprocessing import image

# Fixer l'aléatoire pour avoir les mêmes résultats 
tf.random.set_seed(42)
np.random.seed(42)

# Vérifier les versions de tf et keras
print("Tensorflow version:", tf.__version__)
print("Keras version:", keras.__version__)

# =================================================
# Charger un petit jeu de données compact (CIFAR-10 : Chats vs Chiens)
# =================================================
(X_train_full, y_train_full), (X_test_full, y_test_full) = tf.keras.datasets.cifar10.load_data()

# Filtrer uniquement les classes 3 (Chat) et 5 (Chien)
train_filter = np.isin(y_train_full, [3, 5]).flatten()
test_filter = np.isin(y_test_full, [3, 5]).flatten()

X_train, y_train = X_train_full[train_filter], y_train_full[train_filter]
X_test, y_test = X_test_full[test_filter], y_test_full[test_filter]

# Garder un petit échantillon rapide (2000 images d'entraînement, 400 de test)
X_train, y_train = X_train[:2000], y_train[:2000]
X_test, y_test = X_test[:400], y_test[:400]

# Remapper les étiquettes : 3 (Chat) -> 0, 5 (Chien) -> 1
y_train = np.where(y_train == 5, 1, 0)
y_test = np.where(y_test == 5, 1, 0)

print("Nombre d'images d'entraînement :", len(X_train))
print("Nombre d'images de test :", len(X_test))

# =================================================
# Prétraitement et Normalisation
# =================================================
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# =================================================
# CONSTRUIRE LE CNN avec Keras
# =================================================
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D(2, 2),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Sigmoid pour classification binaire (0: Chat, 1: Chien)
])

# =================================================
# COMPILER LE MODELE
# =================================================
model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# Afficher le résumé du modèle
model.summary()

# =================================================
# ENTRAINER LE MODELE
# =================================================
EPOCHS = 10
BATCH_SIZE = 32

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)
# epochs : nombre de fois que le modèle voit les données d'entraînement
# batch_size : nombre d'exemples vus avant de mettre à jour les poids
# validation_split : proportion des données pour l'évaluation à chaque epoch

# =================================================
# VALIDATION DU MODELE
# =================================================
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nAccuracy - Test: {test_acc:.2f}")
print(f"Loss - Test: {test_loss:.4f}")

y_test_proba = model.predict(X_test, verbose=0)
y_test_pred = (y_test_proba > 0.5).astype(int).flatten()

print("\nClassification Report:\n")
print(classification_report(y_test, y_test_pred, target_names=["Chat", "Chien"]))

# =================================================
# TEST SUR UNE NOUVELLE IMAGE LOCALE
# =================================================
image_path = input("\nEntrez le chemin de votre image locale (ex: chat.jpg) : ")

try:
    img = image.load_img(image_path, target_size=(32, 32))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = x / 255.0  # Normalisation
    
    probabilite = model.predict(x, verbose=0)[0][0]
    
    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    
    print(f"Probabilité Chien : {probabilite * 100:.2f}%")
    print(" -> (Chien 🐶)" if probabilite > 0.5 else " -> (Chat 🐱)")
except Exception as e:
    print(f"Erreur lors du chargement de l'image : {e}")