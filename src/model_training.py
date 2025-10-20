import numpy as np
import pandas as pd
import pickle

from sklearn.linear_model import LinearRegression

# fetch the data from data/processed
train_data = pd.read_csv('./data/raw/train.csv')

X_train = train_data.iloc[:,0:-1].values
y_train = train_data.iloc[:,-1].values


model = LinearRegression()

model.fit(X_train,y_train)

pickle.dump(model, open('model.pkl','wb'))
