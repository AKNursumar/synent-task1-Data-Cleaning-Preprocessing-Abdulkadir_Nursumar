import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("tested.csv")

print("Original Dataset Shape:", df.shape)
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# ----------------------------------
# Handle Missing Values
# ----------------------------------

# Age -> fill with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Embarked -> fill with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Cabin -> too many missing values, drop column
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

# ----------------------------------
# Remove Duplicates
# ----------------------------------
duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows Found: {duplicates}")

df.drop_duplicates(inplace=True)

# ----------------------------------
# Convert Data Types
# ----------------------------------
df['Survived'] = df['Survived'].astype(int)
df['Pclass'] = df['Pclass'].astype(int)

# ----------------------------------
# Rename Columns
# ----------------------------------
df.rename(columns={
    'PassengerId': 'Passenger_ID',
    'Pclass': 'Passenger_Class',
    'Sex': 'Gender',
    'SibSp': 'Siblings_Spouses',
    'Parch': 'Parents_Children',
    'Fare': 'Ticket_Fare'
}, inplace=True)

# ----------------------------------
# Final Dataset Information
# ----------------------------------
print("\nDataset Shape After Cleaning:", df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

# ----------------------------------
# Save Cleaned Dataset
# ----------------------------------
df.to_csv("Titanic_Cleaned.csv", index=False)

print("\nCleaned dataset saved as 'Titanic_Cleaned.csv'")