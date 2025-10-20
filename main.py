import os

os.system("python src\data_ingestion_n_preprocessing.py")
print('data ingestion and preprocessing done')

os.system("python src\model_training.py")

print('model training done')

os.system("python src\model_evaluation.py")

print('model evaluation done')