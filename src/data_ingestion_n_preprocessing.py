import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(handle_unknown='ignore')

import yaml


def load_data(data_path: str) ->pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
        return df
    except Exception as e:
        print(f" error occurred")
        print(e)
        raise



def preprocess_data(df : pd.DataFrame) -> pd.DataFrame:
    try:
        df.dropna(inplace=True)
        df['Parental_Involvement'] = le.fit_transform(df['Parental_Involvement'])
        df['Access_to_Resources'] = le.fit_transform(df['Access_to_Resources'])
        df['Motivation_Level'] = le.fit_transform(df['Motivation_Level'])
        df['Family_Income'] = le.fit_transform(df['Family_Income'])
        df['Teacher_Quality'] = le.fit_transform(df['Teacher_Quality'])
        df['School_Type'] = le.fit_transform(df['School_Type'])
        df["Peer_Influence"] = le.fit_transform(df["Peer_Influence"])
        df['Parental_Education_Level'] = le.fit_transform(df['Parental_Education_Level'])
        df['Distance_from_Home'] = le.fit_transform(df['Distance_from_Home'])
        encoded_array = ohe.fit_transform(df[['Extracurricular_Activities']]).toarray()
        encoded_df = pd.DataFrame(encoded_array,columns=ohe.get_feature_names_out(),index=df.index)
        df = pd.concat([df.drop('Extracurricular_Activities', axis=1, errors='ignore'), encoded_df], axis=1)
        encoded_array = ohe.fit_transform(df[['Internet_Access']]).toarray()
        encoded_df = pd.DataFrame(encoded_array, columns=ohe.get_feature_names_out(),index=df.index)
        df = pd.concat([df.drop('Internet_Access', axis=1, errors='ignore'), encoded_df], axis=1)
        encoded_array = ohe.fit_transform(df[['Gender']]).toarray()
        encoded_df = pd.DataFrame(encoded_array, columns=ohe.get_feature_names_out(),index=df.index)
        df = pd.concat([df.drop('Gender', axis=1, errors='ignore'), encoded_df], axis=1)
        encoded_array = ohe.fit_transform(df[['Learning_Disabilities']]).toarray()
        encoded_df = pd.DataFrame(encoded_array, columns=ohe.get_feature_names_out(),index=df.index)
        df = pd.concat([df.drop('Learning_Disabilities', axis=1, errors='ignore'), encoded_df], axis=1)
        return df
    except Exception as e:
        print(f" error occured at preprocessing level")
        print(e)
        raise



def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path:str) -> None:
    try:
        data_path = os.path.join(data_path,'raw')
        os.makedirs(data_path,exist_ok = True)
        train_data.to_csv(os.path.join(data_path, 'train.csv'),index = False)
        test_data.to_csv(os.path.join(data_path, "test.csv"),index= False)
    except Exception as e:
        print(f"error occurred at saving data level")
        print(e)
        raise        



def main():
    try:
        df = load_data(data_path ="notebooks\StudentPerformanceFactors.csv")
        final_df = preprocess_data(df)
        train_data,test_data = train_test_split(final_df,test_size = 0.3,random_state = 42)
        save_data(train_data,test_data,data_path = 'data')
    except Exception as e:
        print(f" error: {e}")
        print("failed to ingest the data")


if __name__ == '__main__':
    main()
    


        
        