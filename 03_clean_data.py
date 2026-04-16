# 03_clean_data.py
import pandas as pd
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('titanic_data.csv')

print("Original dataset shape:", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Make a copy to work with
df_clean = df.copy()

# 1. Drop columns that won't help
columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
df_clean.drop(columns_to_drop, axis=1, inplace=True)
print(f"\n✅ Dropped {columns_to_drop}")

# 2. Fill missing Age with median (average)
median_age = df_clean['Age'].median()
df_clean['Age'].fillna(median_age, inplace=True)
print(f"✅ Filled {df['Age'].isnull().sum()} missing Age values with median: {median_age}")

# 3. Fill missing Embarked with mode (most common)
mode_embarked = df_clean['Embarked'].mode()[0]
df_clean['Embarked'].fillna(mode_embarked, inplace=True)
print(f"✅ Filled {df['Embarked'].isnull().sum()} missing Embarked values with mode: {mode_embarked}")

# 4. Convert text to numbers
df_clean['Sex'] = df_clean['Sex'].map({'male': 0, 'female': 1})
df_clean['Embarked'] = df_clean['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# 5. Create new feature: Family size
df_clean['FamilySize'] = df_clean['SibSp'] + df_clean['Parch']

print("\n✅ After cleaning:")
print(df_clean.isnull().sum())
print("\nFirst 5 rows of cleaned data:")
print(df_clean.head())

# 6. Separate features (X) and target (y)
X = df_clean.drop('Survived', axis=1)
y = df_clean['Survived']

# 7. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📊 Data split complete:")
print(f"- Training set: {X_train.shape[0]} passengers")
print(f"- Test set: {X_test.shape[0]} passengers")

# Save cleaned data
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print("\n✅ Cleaned data saved as CSV files")
