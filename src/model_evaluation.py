import numpy as np

import pandas as pd
import pickle
import json

from sklearn.metrics import root_mean_squared_error, mean_absolute_error,mean_squared_error


with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
test_data = pd.read_csv('./data/raw/test.csv')

X_test = test_data.iloc[:,0:-1].values
y_test = test_data.iloc[:,-1].values

y_pred = model.predict(X_test)


## evaluating the model

rmse = root_mean_squared_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
mae = mean_absolute_error(y_test,y_pred)


metrics_dict = {
    'rmse':rmse,
    'mse':mse,
    "mae":mae
}

with open('metrics.json','w') as file:
    json.dump(metrics_dict,file,indent = 4)