import matplotlib.pyplot as plt
student = ["imed" , "karim" , "moha" , "alise" , "ahmed"]
notes = [10, 15, 19 , 3, 4]
plt.figure(figsize=(12, 7))
plt.bar(student , notes , color ={ '#FF5733', '#33FF57', '#3357FF', '#F3FF33', '#FF33A8'})
plt.title("Notes des étudiants", fontsize=20, fontweight='bold', color='navy')
plt.xlabel("Étudiants", fontsize=14 , color='darkblue')
plt.ylabel("Notes", fontsize=14 , color='darkblue')
plt.ylim (0 ,20) 
plt.grid(True , alpha=0.3 , linestyle='--' )
plt.tight_layout()
plt.show()
#mse for errors
#knn for classification and regression
