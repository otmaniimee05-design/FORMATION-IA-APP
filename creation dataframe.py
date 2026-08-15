import pandas as pd
dff= pd.read_csv("iris.csv")
print(dff)
print (dff.head()) # display the first 5 rows of the dataframe
print (dff.head(10)) # display the first 10 rows of the dataframe
print (dff.tail()) # display the last 5 rows of the dataframe
print (dff.sample()) # display a random row of the dataframe
print (dff.sample(10)) # display 10 random rows of the dataframe
print (dff.shape) # display the number of rows and columns of the dataframe
print (dff.columns) # display the column names of the dataframe (index)
print (dff.info()) # display the information of the dataframe
print (dff.describe()) # display the statistical information of the dataframe
print (dff.dtypes) # display the data types of the columns of the dataframe
print (dff["species.length"]) # display the values of the "species.length" column