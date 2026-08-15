#integer lists 
agea= [25 , 18 , 13 ,40 ]
#text list
name = ["alise" , "imed" , "moha"]
#mixt list 
mixt = [10 ,3.4, "imed" , True ]
color = ["red" , " blue " , "green" , "yellow"]
print (color[0]) #red
print (color[1]) # blue 
color.append ("black") #adding 
color.insert (i, "grey") #modification 
color.remove ("green") #remove 
last = color.pop () # remove the last thing
notes = [12 , 15 , 8 , 19 , 14 ]
print (notes[4])
notes.append (16) 
notes.remove(8)
moyenne= sum(notes) / len (notes)
print(f"moyenne : {moyenne}") #15.2