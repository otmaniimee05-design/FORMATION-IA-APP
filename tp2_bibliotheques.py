import tp3_numpy as np 
liste = [1, 2, 3, 4, 5]
array = np.array(liste)
print (array) # [1 2 3 4 5]
arr2 = np.zeros((5)) 
print(arr2) # [0. 0. 0. 0. 0.]
arr3 =np.ones((3))
print(arr3) # [1. 1. 1.]
arr4 = np.arange (0, 10, 2)
print (arr4) # [0 2 4 6 8]
arr5 = np.linspace (0, 1, 5)
print (arr5) # [0.   0.25 0.5  0.75 1.  ]
arr = np.array([1 , 2, 3 , 4, 5])
print (arr + 10) # [11 12 13 14 15]
print (np.sqrt(arr)) # [1.         1.41421356 1.73205081 2.         2.23606798]
print (np.mean(arr)) # 3.0 المعدل
print (np.sum(arr)) # 15
print (np.max(arr)) # 5
print (np.min(arr)) # 1
print (arr.shape) # (5,)
#array 2D
arr2D = np.array([[1, 2, 3], [4, 5, 6]])
print (arr2D.shape) # (2, 3) 
#transforming arr 1d to arr 2d
arr1D = np.array([1, 2, 3, 4, 5, 6])
arr2D = arr1D.reshape((2, 3))
print (arr2D) # [[1 2 3]
                #  [4 5 6]]
                