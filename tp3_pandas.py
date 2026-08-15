import pandas as pd 
df= pd.DataFrame({
    "name" : ["imed" , "karim" , "moha" , "alise"] ,
    "age" : [19 , 25 , 18 , 13] ,
    "note" : [15.5 ,12.0 , 18.0 , 14.5]
    })
print(df["age"])
print(df["note"].mean()) # 15.0 moyenne
print(df["note"]>15) 
