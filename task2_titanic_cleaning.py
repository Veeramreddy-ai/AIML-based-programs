# Task 2: Titanic Data Cleaning & Feature Engineering
import pandas as pd

# Load dataset
df = pd.read_csv("tasks.py/titanic_large.csv")
print("Before Cleaning:\n", df.head(20))

# Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
df.drop("Cabin", axis=1, inplace=True)

# Feature Engineering
df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)
df["Title"] = df["Title"].replace(["Mlle", "Ms"], "Miss").replace("Mme", "Mrs")
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Convert categorical → numeric
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title"], drop_first=True)

# Drop irrelevant columns
df.drop(["Name", "Ticket", "PassengerId"], axis=1, inplace=True)

print("After Cleaning:\n", df.head(20))
