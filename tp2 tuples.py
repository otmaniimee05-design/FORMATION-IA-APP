tuples=(1 , 2 , 3)
fruits = ("pomme" , "banane" , "orange")
print (fruits[0]) #pomme
#m1 
for fruit in fruits :
    print (fruit) 
#m2 
for i in range (len(fruits)) :
    print (f"position {i} : {fruits[i]}")


#function we use it in tuples
print (fruits.count ("pomme")) #1
print (fruits.index("banane")) 
#on peut pas modifier sur les tuples 

#operations 
tuple1 =(1 , 2 , 3 )
tuple2 =(4 , 5 , 6 )






#conversation tuple , lists 
liste1 = [10 , 20 , 30 ]
tuple1= tuple(liste1)
print (tuple1) # 10 , 20 , 30 
#we use <list> if we want to do the opposite  
month= ("jan" , "fev" , "mars" , "aug" , "apr" )
print (month) 
print (month [2]) #index2 => 3 rd element 
for m in month :
    print (m)
#verify using if 
if "mars" in month :
    print ("mars is in the tuple")
else:
    print ("mars is not in the tuple")

