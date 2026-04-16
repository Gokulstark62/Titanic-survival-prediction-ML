# 01_load_data.py
import pandas as pd

# Load Titanic data directly from web
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# See what the data looks like
print("First 5 rows:")
print(df.head())
print("\n" + "="*50 + "\n")

# Check data types and missing values
print("Data info:")
print(df.info())
print("\n" + "="*50 + "\n")

# Basic statistics
print("Statistical summary:")
print(df.describe())
print("\n" + "="*50 + "\n")

# Check missing values
print("Missing values per column:")
print(df.isnull().sum())

# Save the data locally
df.to_csv('titanic_data.csv', index=False)
print("\n✅ Data saved as 'titanic_data.csv'")
