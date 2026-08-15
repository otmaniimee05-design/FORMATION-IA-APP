import tensorflow as tf
#creation dun tensor scalaire 
x = tf.constant(5)
print(x)
#creation dun vecteur 1D
y = tf.constant([1, 2, 3, 4, 5])
print(y)
print("rang :", tf.rank(y).numpy())
#creation dun tensor 2D
z = tf.constant([[1, 2, 3],
                  [4, 5, 6]])
print(z)
print("rang :", tf.rank(z).numpy())
#creation dun tensor 3D
w = tf.constant([[[1, 2, 3],
                   [4, 5, 6]],
                  [[7, 8, 9],
                   [10, 11, 12]]])
print(w)
print("rang :", tf.rank(w).numpy())
#creation dune matrice de 3x4 remplie de zeros
v = tf.zeros((3, 4))
print(v)
a = tf.constant(10)
print(a)
#creation d une variable initialisee a 10
var = tf.Variable(10)
print("valeur initiale :", var.numpy())
#modification en place de la valeur 
var.assign(20)
print("valeur modifiee :", var.numpy())
