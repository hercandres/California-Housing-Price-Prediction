# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 20:39:25 2026

@author: Personal
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from main import clean


def clustering():

    # Load cleaned data
    df = clean()

    # Select variables for clustering
    X = df.drop(columns=["median_house_value"])

    # Standardize variables
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply K-Means
    kmeans = KMeans(
        n_clusters=6,
        random_state=42,
        n_init=10
    )

    df["cluster"] = kmeans.fit_predict(X_scaled)

    # Print cluster distribution
    print("Cluster Distribution:")
    print(df["cluster"].value_counts().sort_index())

    # 1. Geographic Distribution
    plt.figure(figsize=(12, 8))

    plt.scatter(
        df["longitude"],
        df["latitude"],
        c=df["cluster"],
        cmap="viridis",
        alpha=0.4,
        s=10
    )

    plt.colorbar(label="Cluster")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("California Housing Clusters")
    plt.show()

    # 2. House Value by Cluster
    plt.figure(figsize=(12, 7))

    df.boxplot(
        column="median_house_value",
        by="cluster"
    )

    plt.xlabel("Cluster")
    plt.ylabel("Median House Value")
    plt.title("House Values by Cluster")
    plt.suptitle("")
    plt.show()

    # 3. PCA Visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(10, 7))

    plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=df["cluster"],
        cmap="viridis",
        alpha=0.4,
        s=10
    )

    plt.colorbar(label="Cluster")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Housing Clusters - PCA")
    plt.show()

    print("PCA Explained Variance:",
          round(pca.explained_variance_ratio_.sum(), 4))


    return df


if __name__ == "__main__":
    df = clustering()
    

    