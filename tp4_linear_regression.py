#moindre carre . on utilise pour calculer les coefficients a et b de la regression lineaire 
# y = a * x + b
# a = (n * sum(x*y) - sum(x) * sum(y)) / (n * sum(x^2) - (sum(x))^2)
# b = (sum(y) - a * sum(x)) / n
#mse = (1/n) * sum((y - (a*x + b))^2)