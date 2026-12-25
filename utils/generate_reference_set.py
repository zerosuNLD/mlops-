import pandas as pd
from pathlib import Path

dataset_path = Path('data/train.csv')
if not dataset_path.exists():
    dataset_path = Path('train.csv')
df = pd.read_csv(dataset_path)
df = df.rename(
    columns = {
        'id': 'CustomerID',
        'gender': 'Gender',
        'tenure': 'Tenure'
    }
)
reference = df.sample(1000, random_state = 42)
reference = reference.drop(
    columns = ['CustomerID', 'Churn']
)
reference.to_csv('data/reference.csv', index = False)
