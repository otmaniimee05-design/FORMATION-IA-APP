import matplotlib.pyplot as plt
x = [1 , 2 , 3 , 4 ]
y = [10 , 20 , 25 , 30 ]
plt.plot(x , y)
 #ajouter un titre 
plt.title("Mon premier graphique")
 #ajouter un label pour l'axe x
plt.xlabel("Axe x")
 #ajouter un label pour l'axe y
plt.ylabel("Axe y")
plt.show()
#histogramme / bar .

#size personalisation
plt.figure(figsize=(8, 6))
#color personalisation
plt.bar(x, y, color='orange')
#hexadecimal color code
plt.bar(x, y, color='#FF5733')
#title personalisation
plt.title("Mon histogramme", fontsize=16, color='blue')
