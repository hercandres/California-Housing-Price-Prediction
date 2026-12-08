# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 20:28:41 2026

@author: Personal
"""


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from main import clean


def clustering():

    # Load cleaned data
    df = clean()

    # Select clustering variables
    X = df.drop(columns=[
        "median_house_value",
        "ocean_proximity_<1H OCEAN",
        "ocean_proximity_INLAND",
        "ocean_proximity_ISLAND",
        "ocean_proximity_NEAR BAY",
        "ocean_proximity_NEAR OCEAN"
    ])

    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Test different numbers of clusters
    inertia = []
    silhouette = []
    k_values = range(2, 11)

    for k in k_values:

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        clusters = kmeans.fit_predict(X_scaled)

        inertia.append(kmeans.inertia_)
        silhouette.append(silhouette_score(X_scaled, clusters))

    # Elbow Method
    plt.figure(figsize=(10, 5))
    plt.plot(k_values, inertia, marker="o")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.show()

    # Silhouette Score
    plt.figure(figsize=(10, 5))
    plt.plot(k_values, silhouette, marker="o")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Analysis")
    plt.show()


if __name__ == "__main__":
    clustering()
