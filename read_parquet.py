import pandas as pd

df = pd.read_parquet("data/processed/features.parquet")   # dosya adını değiştir
print(df.head())
print(df.info())
