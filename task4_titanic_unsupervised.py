# Task 4: Titanic Unsupervised (KMeans + PCA)
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("tasks.py/titanic_large.csv")

# Cleaning (similar to Task 2)
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
df.drop("Cabin", axis=1, inplace=True)
df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)
df["Title"] = df["Title"].replace(["Mlle", "Ms"], "Miss").replace("Mme", "Mrs")
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title"], drop_first=True)
df.drop(["Name", "Ticket", "PassengerId"], axis=1, inplace=True)

# Drop target (unsupervised)
if "Survived" in df.columns:
    X = df.drop("Survived", axis=1)
else:
    X = df.copy()

# KMeans
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X)
df["Cluster"] = clusters
print("Cluster counts:\n", df["Cluster"].value_counts())

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="viridis")
plt.title("Titanic Data Clusters (KMeans + PCA)")
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.show()
